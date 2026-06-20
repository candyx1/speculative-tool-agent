import openai

from . import constants


class LLMClient:
    """Unified LLM client supporting Gemini, OpenAI, OpenRouter, and DeepSeek APIs."""

    def __init__(self, model_name, temperature, max_tokens, top_p):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.provider, self.resolved_model_name = self._resolve_model(model_name)

        self.gemini_client = None
        self.gemini_types = None
        if self.provider == "gemini":
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise ImportError(
                    "Gemini models require the google-genai package. "
                    "Install it with `pip install google-genai`."
                ) from exc
            self.gemini_client = genai.Client(api_key=constants.gemini_api_key)
            self.gemini_types = types

        self.openai_client = openai.OpenAI(api_key=constants.openai_api_key)
        self.openrouter_client = openai.OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=constants.openrouter_api_key,
        )
        self.deepseek_client = openai.OpenAI(
            base_url=constants.deepseek_base_url,
            api_key=constants.deepseek_api_key,
        )

    def call(self, prompt, stop=None):
        if self.provider == "gemini":
            return self._gemini_call(prompt, stop)
        elif self.provider == "openai":
            return self._openai_call(prompt, stop)
        elif self.provider == "deepseek":
            return self._deepseek_call(prompt, stop)
        else:
            return self._openrouter_call(prompt, stop)

    @staticmethod
    def _resolve_model(model_name):
        if "/" in model_name:
            provider, resolved = model_name.split("/", 1)
        else:
            provider, resolved = None, model_name

        if provider == "google" or resolved.startswith("gemini"):
            return "gemini", resolved
        if provider == "openai" or resolved.startswith("gpt"):
            return "openai", resolved
        if provider == "deepseek" or resolved.startswith("deepseek"):
            return "deepseek", resolved
        return "openrouter", model_name

    def _gemini_call(self, prompt, stop):
        if stop is not None:
            config = self.gemini_types.GenerateContentConfig(stop_sequences=stop)
        else:
            config = self.gemini_types.GenerateContentConfig()
        response = self.gemini_client.models.generate_content(
            model=self.resolved_model_name, contents=prompt, config=config
        )
        return str(response.text)

    def _openai_call(self, prompt, stop):
        response = self.openai_client.chat.completions.create(
            model=self.resolved_model_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            stop=stop,
        )
        return response.choices[0].message.content

    def _deepseek_call(self, prompt, stop):
        response = self.deepseek_client.chat.completions.create(
            model=self.resolved_model_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            stop=stop,
        )
        return response.choices[0].message.content

    def _openrouter_call(self, prompt, stop):
        response = self.openrouter_client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            stop=stop,
        )
        return response.choices[0].message.content

    @staticmethod
    def classify_error(exc):
        client_error_types = []
        server_error_types = []

        try:
            from google.genai.errors import ClientError, ServerError

            client_error_types.append(ClientError)
            server_error_types.append(ServerError)
        except ImportError:
            pass

        openai_status_error = getattr(openai, "APIStatusError", None)
        openai_connection_error = getattr(openai, "APIConnectionError", None)
        openai_timeout_error = getattr(openai, "APITimeoutError", None)
        openai_rate_limit_error = getattr(openai, "RateLimitError", None)

        if openai_connection_error and isinstance(exc, openai_connection_error):
            return "server"
        if openai_timeout_error and isinstance(exc, openai_timeout_error):
            return "server"
        if openai_rate_limit_error and isinstance(exc, openai_rate_limit_error):
            return "server"
        if openai_status_error and isinstance(exc, openai_status_error):
            status_code = getattr(exc, "status_code", None)
            if status_code is not None and 500 <= status_code:
                return "server"
            if status_code is not None and 400 <= status_code < 500:
                return "client"
            return "server"

        if client_error_types and isinstance(exc, tuple(client_error_types)):
            return "client"
        if server_error_types and isinstance(exc, tuple(server_error_types)):
            return "server"

        return None
