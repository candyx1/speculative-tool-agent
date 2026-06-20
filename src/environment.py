import time
import re
import threading
import gymnasium as gym
import requests
from bs4 import BeautifulSoup

from . import constants
from .prompts import PromptTemplates
from .llm_client import LLMClient


def clean_str(p):
    return p.encode().decode("unicode-escape").encode("latin1").decode("utf-8")


_FUZZY_STOP_TOKENS = {
    "a", "an", "and", "are", "as", "at", "by", "current", "currently", "did",
    "do", "does", "for", "from", "in", "into", "is", "it", "of", "on", "or",
    "that", "the", "their", "this", "to", "was", "were", "what", "when",
    "where", "which", "who", "whose", "2023", "2024", "2025",
    "captain", "city", "county", "date", "length", "term", "year",
}


class TextSpace(gym.spaces.Space):
    def contains(self, x) -> bool:
        """Return boolean specifying if x is a valid member of this space."""
        return isinstance(x, str)


class WikiEnv(gym.Env):

    def __init__(self, guess_model_name):
        super().__init__()
        self.page = None
        self.obs = None
        self.lookup_keyword = None
        self.lookup_list = None
        self.lookup_cnt = None
        self.steps = 0
        self.answer = None
        self.observation_space = self.action_space = TextSpace()
        self.search_time = 0
        self.num_searches = 0
        self.sim_obs = None
        self.speculative_cache = {}
        self.speculative_cache_steps = None
        self.speculative_cache_epoch = None
        self.state_epoch = 0
        self.speculative_cache_lock = threading.Lock()
        self.last_speculative_promotion = False
        self.last_speculative_promotion_key = None
        self.last_speculative_promotion_match_type = None
        self.last_speculative_promotion_score = 0.0
        self.last_action = None
        self.last_action_type = None
        self.last_action_argument = None
        self.last_observation_structured = {}
        self.guess_model_name = guess_model_name
        self.guess_llm = LLMClient(
            model_name=guess_model_name,
            temperature=constants.guess_temperature,
            max_tokens=constants.max_guess_output_tokens,
            top_p=constants.guess_top_p,
        )

    def _get_obs(self):
        return self.obs

    def _get_info(self):
        return {
            "steps": self.steps,
            "answer": self.answer,
            "speculative_promotion": self.last_speculative_promotion,
            "speculative_promotion_key": self.last_speculative_promotion_key,
            "speculative_promotion_match_type": self.last_speculative_promotion_match_type,
            "speculative_promotion_score": self.last_speculative_promotion_score,
            "observation_structured": self.last_observation_structured,
        }

    def reset(self, seed=None, return_info=False, options=None):
        self.obs = ("Interact with Wikipedia using search[], lookup[], and "
                    "finish[].\n")
        self.page = None
        self.lookup_keyword = None
        self.lookup_list = None
        self.lookup_cnt = None
        self.steps = 0
        self.answer = None
        self.sim_obs = None
        self.speculative_cache = {}
        self.speculative_cache_steps = None
        self.speculative_cache_epoch = None
        self.state_epoch += 1
        self.last_speculative_promotion = False
        self.last_speculative_promotion_key = None
        self.last_speculative_promotion_match_type = None
        self.last_speculative_promotion_score = 0.0
        self.last_action = None
        self.last_action_type = None
        self.last_action_argument = None
        self.last_observation_structured = self._build_observation_structured()
        observation = self._get_obs()
        info = self._get_info()
        return (observation, info) if return_info else observation

    def _parse_action(self, action):
        if not action or "[" not in action or not action.endswith("]"):
            return None, None
        index = action.find("[")
        return action[:index].strip().capitalize(), action[index + 1:-1].strip()

    def _find_fuzzy_cache_key(self, action_key):
        best_key = None
        best_score = 0.0
        for candidate_key in self.speculative_cache:
            score = self._fuzzy_action_score(candidate_key, action_key)
            if score > best_score:
                best_key = candidate_key
                best_score = score
        if best_key is None or best_score <= 0:
            return None, 0.0
        return best_key, best_score

    @classmethod
    def _fuzzy_action_score(cls, candidate_action, authoritative_action):
        candidate_name, candidate_arg = cls._parse_action_text(candidate_action)
        authoritative_name, authoritative_arg = cls._parse_action_text(authoritative_action)
        if candidate_name is None or candidate_name != authoritative_name:
            return 0.0
        if candidate_name not in {"search", "lookup"}:
            return 0.0
        candidate_tokens = cls._core_action_tokens(candidate_arg)
        authoritative_tokens = cls._core_action_tokens(authoritative_arg)
        if (
            len(candidate_tokens) < constants.spec_fuzzy_min_core_tokens
            or len(authoritative_tokens) < constants.spec_fuzzy_min_core_tokens
        ):
            return 0.0
        intersection = candidate_tokens & authoritative_tokens
        if not intersection:
            return 0.0
        min_overlap = len(intersection) / min(len(candidate_tokens), len(authoritative_tokens))
        jaccard = len(intersection) / len(candidate_tokens | authoritative_tokens)
        if (
            min_overlap >= constants.spec_fuzzy_min_core_overlap
            and jaccard >= constants.spec_fuzzy_min_jaccard
        ):
            return (min_overlap + jaccard) / 2.0
        return 0.0

    @staticmethod
    def _parse_action_text(action):
        if not action:
            return None, None
        action = str(action).strip().lower()
        if "[" not in action or not action.endswith("]"):
            return None, None
        index = action.find("[")
        return action[:index].strip(), action[index + 1:-1].strip()

    @classmethod
    def _core_action_tokens(cls, text):
        tokens = re.findall(r"[a-z0-9]+", str(text or "").lower())
        return {
            token for token in tokens
            if token not in _FUZZY_STOP_TOKENS
        }

    def _build_observation_structured(self):
        lookup_total = len(self.lookup_list) if self.lookup_list else 0
        lookup_position = self.lookup_cnt if self.lookup_cnt is not None else 0
        page_title = None
        if self.page:
            first_line = self.page.split("\n", 1)[0].strip()
            page_title = first_line if first_line else None
        similar_titles = []
        if self.obs and self.obs.startswith("Could not find") and "Similar:" in self.obs:
            try:
                raw = self.obs.split("Similar:", 1)[1].strip().rstrip(".")
                import ast
                parsed = ast.literal_eval(raw)
                if isinstance(parsed, list):
                    similar_titles = [str(item).strip() for item in parsed]
            except Exception:
                similar_titles = []
        raw_observation = self.obs
        result_type = self._infer_observation_result_type(raw_observation)
        observation_details = self._build_observation_details(
            result_type=result_type,
            raw_observation=raw_observation,
            similar_titles=similar_titles,
            lookup_total=lookup_total,
            lookup_position=lookup_position,
        )
        return {
            "schema_version": 2,
            "action": self.last_action,
            "action_type": self.last_action_type,
            "action_argument": self.last_action_argument,
            "result_type": result_type,
            "page_loaded": self.page is not None,
            "page_title": page_title,
            "lookup_keyword": self.lookup_keyword,
            "lookup_total": lookup_total,
            "lookup_position": lookup_position,
            "answer": self.answer,
            "raw_observation": raw_observation,
            "observation_preview": self.obs,
            "similar_titles": similar_titles,
            "speculative_promotion": self.last_speculative_promotion,
            "details": observation_details,
        }

    def _infer_observation_result_type(self, raw_observation):
        action_type = (self.last_action_type or "").lower()
        text = raw_observation or ""

        if action_type == "search":
            if text.startswith("Could not find"):
                return "search_miss"
            return "search_hit"
        if action_type == "lookup":
            if text.startswith("(Result "):
                return "lookup_hit"
            if text.startswith("No more results"):
                return "lookup_exhausted"
            return "lookup_other"
        if action_type == "finish":
            return "finished"
        if action_type == "think":
            return "thought_ack"
        if text.startswith("Invalid action:"):
            return "invalid_action"
        return "info"

    def _build_observation_details(
        self,
        result_type,
        raw_observation,
        similar_titles,
        lookup_total,
        lookup_position,
    ):
        text = raw_observation or ""
        details = {}

        if result_type == "search_hit":
            details["search"] = {
                "query": self.last_action_argument,
                "hit": True,
                "snippet": text,
            }
        elif result_type == "search_miss":
            details["search"] = {
                "query": self.last_action_argument,
                "hit": False,
                "similar_titles": similar_titles,
            }
        elif result_type in {"lookup_hit", "lookup_exhausted", "lookup_other"}:
            match = re.match(r"^\(Result (\d+) / (\d+)\)\s*(.*)$", text)
            result_text = text
            result_index = None
            result_total = lookup_total
            if match is not None:
                result_index = int(match.group(1))
                result_total = int(match.group(2))
                result_text = match.group(3).strip()
            details["lookup"] = {
                "keyword": self.lookup_keyword,
                "result_index": result_index,
                "result_total": result_total,
                "next_lookup_position": lookup_position,
                "has_result": result_type == "lookup_hit",
                "result_text": result_text,
            }
        elif result_type == "finished":
            details["finish"] = {
                "answer_submitted": self.answer,
                "episode_finished": True,
            }
        elif result_type == "thought_ack":
            details["think"] = {
                "acknowledged": True,
            }
        elif result_type == "invalid_action":
            details["error"] = {
                "message": text,
            }

        return details

    def construct_lookup_list(self, keyword):
        if self.page is None:
            return []
        paragraphs = self.page.split("\n")
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        sentences = []
        for p in paragraphs:
            sentences += p.split('. ')
        sentences = [s.strip() + '.' for s in sentences if s.strip()]
        parts = [p for p in sentences if keyword.lower() in p.lower()]
        return parts

    @staticmethod
    def get_page_obs(page):
        paragraphs = page.split("\n")
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        sentences = []
        for p in paragraphs:
            sentences += p.split('. ')
        sentences = [s.strip() + '.' for s in sentences if s.strip()]
        return ' '.join(sentences[:5])

    def guess_step(self, entity, simulate=False, max_retries=3):
        prompt_wrap = PromptTemplates.GUESS_STEP_PROMPT.format(entity)
        llm_response = None
        for _ in range(max_retries):
            llm_response = self.guess_llm.call(prompt_wrap)
            if llm_response:
                break
        if not llm_response:
            llm_response = ""
        if simulate:
            self.sim_obs = self.get_page_obs(llm_response)
        self.page = llm_response
        self.obs = self.get_page_obs(self.page)

    def search_step(self, entity):
        normalized_entity = self._normalize_search_entity(entity)
        result = self._search_preview(normalized_entity, count_search=True)
        self.page = result["page"]
        self.obs = result["obs"]
        self.lookup_keyword = result["lookup_keyword"]
        self.lookup_list = result["lookup_list"]
        self.lookup_cnt = result["lookup_cnt"]

    def _search_preview(self, entity, count_search=False, visited=None, depth=0):
        entity = self._normalize_search_entity(entity)
        visited = set(visited or [])
        entity_key = self._normalize_entity_key(entity)
        if depth >= 6 or entity_key in visited:
            return self._build_search_miss(entity, [])
        visited.add(entity_key)
        entity_ = entity.replace(" ", "+")
        search_url = f"https://en.wikipedia.org/w/index.php?search={entity_}"
        old_time = time.time()
        requests_headers = {"User-Agent": "React/1.0"}
        response_text = requests.get(search_url, headers=requests_headers).text
        if count_search:
            self.search_time += time.time() - old_time
            self.num_searches += 1
        soup = BeautifulSoup(response_text, features="html.parser")
        result_divs = soup.find_all("div", {"class": "mw-search-result-heading"})
        if result_divs:
            result_titles = [clean_str(div.get_text().strip()) for div in result_divs]
            redirected_title = self._choose_redirect_title(entity, result_titles)
            if redirected_title is not None:
                if redirected_title != entity:
                    return self._search_preview(
                        redirected_title,
                        count_search=count_search,
                        visited=visited,
                        depth=depth + 1,
                    )
                direct_page = self._fetch_page_by_title(redirected_title)
                if direct_page is not None:
                    return direct_page
            return self._build_search_miss(entity, result_titles[:5])
        else:
            page = [p.get_text().strip() for p in soup.find_all("p") + soup.find_all("ul")]
            if any("may refer to:" in p for p in page):
                if entity.startswith("[") and entity.endswith("]"):
                    return self._build_search_miss(entity, [])
                return self._search_preview(
                    "[" + entity + "]",
                    count_search=count_search,
                    visited=visited,
                    depth=depth + 1,
                )
            else:
                page_text = ""
                for p in page:
                    if len(p.split(" ")) > 2:
                        page_text += clean_str(p)
                        if not p.endswith("\n"):
                            page_text += "\n"
                return {
                    "page": page_text,
                    "obs": self.get_page_obs(page_text),
                    "lookup_keyword": None,
                    "lookup_list": None,
                    "lookup_cnt": None,
                }

    @staticmethod
    def _build_search_miss(entity, result_titles):
        return {
            "page": None,
            "obs": f"Could not find {entity}. Similar: {list(result_titles)[:5]}.",
            "lookup_keyword": None,
            "lookup_list": None,
            "lookup_cnt": None,
        }

    def _normalize_search_entity(self, entity):
        text = str(entity or "").strip()
        if not text:
            return text
        if text.count("(") > text.count(")"):
            text += ")" * (text.count("(") - text.count(")"))
        if text.count("[") > text.count("]"):
            text += "]" * (text.count("[") - text.count("]"))
        return re.sub(r"\s+", " ", text).strip()

    def _choose_redirect_title(self, query, result_titles):
        normalized_query = self._normalize_entity_key(query)
        if not normalized_query:
            return None
        for title in result_titles[:5]:
            if normalized_query == self._normalize_entity_key(title):
                return title
        for title in result_titles[:5]:
            normalized_title = self._normalize_entity_key(title)
            if normalized_query in normalized_title or normalized_title in normalized_query:
                return title
        return None

    def _fetch_page_by_title(self, title):
        title_slug = str(title or "").replace(" ", "_")
        page_url = f"https://en.wikipedia.org/wiki/{title_slug}"
        requests_headers = {"User-Agent": "React/1.0"}
        response_text = requests.get(page_url, headers=requests_headers).text
        soup = BeautifulSoup(response_text, features="html.parser")
        page = [p.get_text().strip() for p in soup.find_all("p") + soup.find_all("ul")]
        page_text = ""
        for paragraph in page:
            if len(paragraph.split(" ")) > 2:
                page_text += clean_str(paragraph)
                if not paragraph.endswith("\n"):
                    page_text += "\n"
        if not page_text.strip():
            return None
        return {
            "page": page_text,
            "obs": self.get_page_obs(page_text),
            "lookup_keyword": None,
            "lookup_list": None,
            "lookup_cnt": None,
        }

    @staticmethod
    def _normalize_entity_key(text):
        lowered = str(text or "").lower()
        lowered = re.sub(r"[\[\]\(\)\{\}\"'`.,:;!?]", " ", lowered)
        lowered = re.sub(r"\s+", " ", lowered)
        return lowered.strip()

    def _lookup_preview(self, keyword):
        if self.page is None:
            return {
                "page": self.page,
                "obs": "No more results.\n",
                "lookup_keyword": keyword,
                "lookup_list": [],
                "lookup_cnt": 0,
            }

        if self.lookup_keyword != keyword:
            lookup_list = self.construct_lookup_list(keyword)
            lookup_cnt = 0
        else:
            lookup_list = list(self.lookup_list or [])
            lookup_cnt = self.lookup_cnt or 0

        if lookup_cnt >= len(lookup_list):
            obs = "No more results.\n"
            next_lookup_cnt = lookup_cnt
        else:
            obs = f"(Result {lookup_cnt + 1} / {len(lookup_list)}) " + lookup_list[lookup_cnt]
            next_lookup_cnt = lookup_cnt + 1

        return {
            "page": self.page,
            "obs": obs,
            "lookup_keyword": keyword,
            "lookup_list": lookup_list,
            "lookup_cnt": next_lookup_cnt,
        }

    def build_speculative_snapshot(self):
        with self.speculative_cache_lock:
            return {
                "steps": self.steps,
                "epoch": self.state_epoch,
                "page": self.page,
                "lookup_keyword": self.lookup_keyword,
                "lookup_list": list(self.lookup_list) if self.lookup_list is not None else None,
                "lookup_cnt": self.lookup_cnt,
            }

    def _lookup_preview_from_snapshot(self, keyword, snapshot):
        page = snapshot.get("page")
        lookup_keyword = snapshot.get("lookup_keyword")
        lookup_list_snapshot = snapshot.get("lookup_list")
        lookup_cnt_snapshot = snapshot.get("lookup_cnt")
        if page is None:
            return {
                "page": page,
                "obs": "No more results.\n",
                "lookup_keyword": keyword,
                "lookup_list": [],
                "lookup_cnt": 0,
            }

        if lookup_keyword != keyword:
            paragraphs = page.split("\n")
            lookup_list = [
                paragraph.strip()
                for paragraph in paragraphs
                if keyword.lower() in paragraph.lower()
            ]
            lookup_cnt = 0
        else:
            lookup_list = list(lookup_list_snapshot or [])
            lookup_cnt = lookup_cnt_snapshot or 0

        if lookup_cnt >= len(lookup_list):
            obs = "No more results.\n"
            next_lookup_cnt = lookup_cnt
        else:
            obs = f"(Result {lookup_cnt + 1} / {len(lookup_list)}) " + lookup_list[lookup_cnt]
            next_lookup_cnt = lookup_cnt + 1

        return {
            "page": page,
            "obs": obs,
            "lookup_keyword": keyword,
            "lookup_list": lookup_list,
            "lookup_cnt": next_lookup_cnt,
        }

    def execute_speculative_actions(self, actions, expected_steps=None, expected_epoch=None):
        target_steps = self.steps if expected_steps is None else expected_steps
        target_epoch = self.state_epoch if expected_epoch is None else expected_epoch
        with self.speculative_cache_lock:
            if target_steps != self.steps or target_epoch != self.state_epoch:
                return {}
            self.speculative_cache = {}
            self.speculative_cache_steps = target_steps
            self.speculative_cache_epoch = target_epoch
        results = {}

        for action in actions:
            normalized_action = action.strip()
            action_key = normalized_action.lower()
            start = time.perf_counter()
            state = None

            if action_key.startswith("search[") and action_key.endswith("]"):
                entity = normalized_action[normalized_action.find("[") + 1:-1]
                state = self._search_preview(entity, count_search=False)
            elif action_key.startswith("lookup[") and action_key.endswith("]"):
                keyword = normalized_action[normalized_action.find("[") + 1:-1]
                state = self._lookup_preview(keyword)

            if state is None:
                continue

            ready_perf = time.perf_counter()
            elapsed = ready_perf - start
            with self.speculative_cache_lock:
                if target_steps != self.steps or target_epoch != self.state_epoch:
                    return results
                self.speculative_cache[action_key] = state
            results[action_key] = {
                "action": normalized_action,
                "obs": state["obs"],
                "time": elapsed,
                "submitted_perf": None,
                "started_perf": start,
                "ready_perf": ready_perf,
                "cache_steps": self.speculative_cache_steps,
                "cache_epoch": self.speculative_cache_epoch,
            }

        return results

    def execute_speculative_actions_from_snapshot(self, actions, snapshot):
        target_steps = snapshot.get("steps")
        target_epoch = snapshot.get("epoch")
        submitted_perf = snapshot.get("submitted_perf")
        results = {}

        for action in actions:
            normalized_action = action.strip()
            action_key = normalized_action.lower()
            start = time.perf_counter()
            state = None

            if action_key.startswith("search[") and action_key.endswith("]"):
                entity = normalized_action[normalized_action.find("[") + 1:-1]
                state = self._search_preview(entity, count_search=False)
            elif action_key.startswith("lookup[") and action_key.endswith("]"):
                keyword = normalized_action[normalized_action.find("[") + 1:-1]
                state = self._lookup_preview_from_snapshot(keyword, snapshot)

            if state is None:
                continue

            ready_perf = time.perf_counter()
            elapsed = ready_perf - start
            with self.speculative_cache_lock:
                if target_steps != self.steps or target_epoch != self.state_epoch:
                    return results
                self.speculative_cache_steps = target_steps
                self.speculative_cache_epoch = target_epoch
                self.speculative_cache[action_key] = state
            results[action_key] = {
                "action": normalized_action,
                "obs": state["obs"],
                "time": elapsed,
                "submitted_perf": submitted_perf,
                "started_perf": start,
                "ready_perf": ready_perf,
                "cache_steps": target_steps,
                "cache_epoch": target_epoch,
            }

        return results

    def step(self, action, step_type="wiki"):
        reward = 0
        done = False
        action = action.strip()
        action_key = action.lower()
        self.last_action = action
        self.last_action_type, self.last_action_argument = self._parse_action(action)
        self.last_speculative_promotion = False
        self.last_speculative_promotion_key = None
        self.last_speculative_promotion_match_type = None
        self.last_speculative_promotion_score = 0.0
        if self.answer is not None:
            done = True
            self.last_observation_structured = self._build_observation_structured()
            return self.obs, reward, done, self._get_info()

        with self.speculative_cache_lock:
            cache_is_current = (
                step_type == "wiki"
                and self.speculative_cache_steps == self.steps
                and self.speculative_cache_epoch == self.state_epoch
            )
            matched_cache_key = None
            match_type = None
            match_score = 0.0
            if cache_is_current:
                if action_key in self.speculative_cache:
                    matched_cache_key = action_key
                    match_type = "exact"
                    match_score = 1.0
                elif constants.spec_fuzzy_promotion_enabled:
                    matched_cache_key, match_score = self._find_fuzzy_cache_key(action_key)
                    if matched_cache_key is not None:
                        match_type = "fuzzy"
            cached_state = (
                self.speculative_cache.get(matched_cache_key)
                if cache_is_current and matched_cache_key is not None
                else None
            )
        if cache_is_current and cached_state is not None:
            self.page = cached_state["page"]
            self.obs = cached_state["obs"]
            self.lookup_keyword = cached_state["lookup_keyword"]
            self.lookup_list = cached_state["lookup_list"]
            self.lookup_cnt = cached_state["lookup_cnt"]
            self.last_speculative_promotion = True
            self.last_speculative_promotion_key = matched_cache_key
            self.last_speculative_promotion_match_type = match_type
            self.last_speculative_promotion_score = match_score
        elif action.startswith("search[") and action.endswith("]"):
            entity = action[len("search["):-1]
            if step_type == "wiki":
                self.search_step(entity)
            elif step_type == "guess":
                self.guess_step(entity)
            elif step_type == "simulate":
                self.guess_step(entity, simulate=True)
            else:
                raise ValueError("Run is not valid. Step type needs to be wiki or guess")
        elif action.startswith("lookup[") and action.endswith("]"):
            keyword = action[len("lookup["):-1]
            if self.lookup_keyword != keyword:
                self.lookup_keyword = keyword
                self.lookup_list = self.construct_lookup_list(keyword)
                self.lookup_cnt = 0
            if self.lookup_cnt >= len(self.lookup_list):
                self.obs = "No more results.\n"
            else:
                self.obs = f"(Result {self.lookup_cnt + 1} / {len(self.lookup_list)}) " + self.lookup_list[self.lookup_cnt]
                self.lookup_cnt += 1
        elif action.startswith("finish[") and action.endswith("]"):
            answer = action[len("finish["):-1]
            self.answer = answer
            done = True
            self.obs = f"Episode finished, reward = {reward}\n"
        elif action.startswith("think[") and action.endswith("]"):
            self.obs = "Nice thought."
        else:
            self.obs = "Invalid action: {}".format(action)

        self.steps += 1
        if step_type == "wiki":
            with self.speculative_cache_lock:
                self.speculative_cache = {}
                self.speculative_cache_steps = None
                self.speculative_cache_epoch = None
        self.last_observation_structured = self._build_observation_structured()
        return self.obs, reward, done, self._get_info()

    def get_time_info(self):
        speed = self.search_time / self.num_searches if self.num_searches else 0
        return {
            "call_speed": speed,
            "call_time": self.search_time,
            "num_calls": self.num_searches,
        }
