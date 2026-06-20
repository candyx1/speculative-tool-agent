import os


openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "your-openrouter-api-key")
openai_api_key = os.getenv("OPENAI_API_KEY", "your-openai-api-key")
gemini_api_key = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", "your-gemini-api-key"))
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY", "your-deepseek-api-key")
deepseek_base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

openrouter_model_name = "openai/gpt-4"
openrouter_guess_model_name = "openai/gpt-5-nano"

prompts_folder = "./prompts/"
prompt_file = "prompts_naive.json"
agent_role = "Question Answering Agent"

random_seed = 248
num = 7405
n_steps_to_run = 8
n_samples_to_run = 20
hotpot_split = "dev"
output_tag = ""
index_split_mode = "holdout"
index_split_role = "all"
index_split_train_ratio = 0.5
index_split_seed = 248
client_error_sleep_time = 60
server_error_sleep_time = 60
trajectory_filenames = ["log.txt", "normalobs.json", "simobs.json", "metrics.json"]
guess_num_actions = 3
max_agent_retries = 1
max_guess_retries = 3

# Agent LLM settings
max_output_tokens = 1000
top_p = 1
temperature = 1
normal_policy_mode = "single"
max_action_type_retries = 1
normal_use_selector = False
normal_candidate_set_size = 3
normal_llm_candidate_prior = 0.05
structured_observation_mode = "json_only"

# Guess LLM settings
max_guess_output_tokens = 100
guess_top_p = 0.9
guess_temperature = 0.1

# PASTE-lite pattern mining / scheduling
pattern_store_path = "./run_metrics/paste_patterns.json"
pattern_max_context = 2
pattern_min_support = 2
pattern_min_confidence = 0.2
pattern_scheduler_min_confidence = 0.2
pattern_runtime_high_confidence = 0.5
pattern_hint_top_k = 2
pattern_pre_spec_gate = True
pattern_pre_spec_top_k = 2
pattern_pre_spec_min_confidence = 0.6
pattern_pre_spec_allowed_actions = ("search", "lookup")
pattern_pre_spec_confidence_gate = False
pattern_pre_spec_action_gate = False
pattern_pre_spec_arg_gate = False
pattern_pre_spec_relevance_gate = True
pattern_pre_spec_include_normal_hints = True
pattern_pre_spec_max_normal_hints = 1
pattern_pre_spec_max_arg_tokens = 6
pattern_pre_spec_max_literal_arg_tokens = 4
pattern_selection_mode = "sample"
pattern_selection_temperature = 1.0
pattern_relevance_gate = True
pattern_speculative_allowed_actions = ("search", "lookup")
pattern_selector_path = "./run_metrics/pattern_selector.json"
pattern_selector_algorithm = "supervised"
pattern_selector_epochs = 20
pattern_selector_learning_rate = 0.1
pattern_selector_clip_epsilon = 0.2
spec_execution_mode = "promotion_hits"
spec_stage_max_exec = 1
spec_stage_min_score = 0.2
spec_promotion_wait_timeout = 0.0
spec_pre_tool_wait_timeout = 0.05
spec_tool_workers = 4
spec_llm_guess_enabled = False
spec_llm_workers = 2
spec_cost_aware_scheduler = True
spec_online_learning_enabled = True
spec_cost_aware_filter_candidates = True
spec_online_update_affects_scoring = False
spec_min_expected_gain = 0.0
spec_generate_lookup_search_siblings = True
spec_lookup_search_sibling_confidence_scale = 0.9
spec_block_low_information_literals = True
spec_strict_literal_search_relevance = True
spec_literal_search_min_overlap_tokens = 2
spec_literal_search_min_overlap_ratio = 0.5
spec_literal_search_min_non_numeric_overlap = 1
spec_fuzzy_promotion_enabled = True
spec_fuzzy_min_core_overlap = 0.75
spec_fuzzy_min_jaccard = 0.5
spec_fuzzy_min_core_tokens = 2
spec_online_prior_hits = 1.0
spec_online_prior_misses = 3.0
spec_selector_weight = 0.45
spec_confidence_weight = 0.25
spec_rule_hit_weight = 0.15
spec_mapper_hit_weight = 0.10
spec_action_hit_weight = 0.05
spec_literal_lookup_selector_weight = 0.18
spec_literal_lookup_confidence_weight = 0.42
spec_literal_lookup_max_p_hit = 0.42
spec_search_saved_latency = 1.0
spec_lookup_saved_latency = 0.4
spec_search_cost = 0.12
spec_lookup_cost = 0.04
spec_search_candidate_bonus = 0.08
spec_literal_mapper_penalty = 0.05
spec_literal_lookup_penalty = 0.14
spec_generic_literal_penalty = 0.12
spec_low_overlap_penalty = 0.08
spec_lookup_finish_risk_penalty = 0.12
spec_lookup_without_page_penalty = 0.2
spec_low_support_penalty = 0.05
spec_low_support_threshold = 2
spec_disable_rule_below_hit_rate = 0.05
spec_disable_rule_min_executions = 10

# B-PASTE-compatible speculative scheduler. This keeps the current lightweight
# execution path, but scores candidates as shallow future branches.
spec_bpaste_scheduler_enabled = True
spec_bpaste_filter_on_score = False
spec_bpaste_min_score = 0.0
spec_bpaste_normal_commit_window = 1.0
spec_bpaste_critical_path_weight = 0.75
spec_bpaste_unlock_value_weight = 0.35
spec_bpaste_interference_weight = 0.40
spec_bpaste_safety_penalty_weight = 0.65
spec_bpaste_light_tool_bonus = 0.04
spec_bpaste_cacheable_bonus = 0.04
spec_bpaste_heavy_tool_penalty = 0.20
spec_bpaste_stateful_tool_penalty = 0.15
spec_bpaste_branch_depth_limit = 2
spec_tool_light_actions = ("lookup",)
spec_tool_medium_actions = ("search",)
spec_tool_heavy_actions = ("finish",)
spec_tool_cacheable_actions = ("search", "lookup")
spec_tool_side_effect_actions = ()
spec_tool_stateful_actions = ("lookup", "finish")

# Adaptive speculative controller
spec_adaptive_candidate_learner_enabled = True
spec_adaptive_step_controller_enabled = True
spec_adaptive_experiment_tuner_enabled = True
spec_adaptive_prior_hits = 1.0
spec_adaptive_prior_misses = 4.0
spec_adaptive_candidate_blend = 0.35
spec_adaptive_observed_net_weight = 0.25
spec_adaptive_step_window = 64
spec_adaptive_min_records_for_control = 8
spec_adaptive_min_top_k = 1
spec_adaptive_max_top_k = 4
spec_adaptive_low_hit_rate = 0.12
spec_adaptive_high_hit_rate = 0.28
spec_adaptive_low_ready_rate = 0.55
spec_adaptive_search_disable_hit_rate = 0.08
spec_adaptive_lookup_disable_hit_rate = 0.05
spec_adaptive_gain_floor_step = 0.05
spec_adaptive_wait_timeout_step = 0.03
spec_adaptive_max_wait_timeout = 0.20
spec_adaptive_keep_exploring_on_zero_hits = True
spec_adaptive_decision_log_limit = 200
spec_adaptive_autotune_min_candidates = 30
spec_adaptive_calibration_gap_threshold = 0.15
spec_adaptive_autotune_objective_latency_weight = 1.0
spec_adaptive_autotune_objective_hit_weight = 0.8
spec_adaptive_autotune_objective_ready_weight = 0.25
spec_adaptive_autotune_objective_explore_weight = 0.05
spec_adaptive_autotune_uncertainty_weight = 0.35
spec_adaptive_autotune_max_candidates = 12
spec_adaptive_autotune_min_action_probability = 0.05

# Draft-model workflow
draft_trace_enabled = False
draft_workflow = False
draft_base_model = ""
draft_vllm_repo = ""
draft_dataset_dir = "./draft_dataset"
draft_train_output_dir = "./draft_model_ckpt"
draft_trust_remote_code = False
