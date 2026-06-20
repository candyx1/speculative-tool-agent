class PromptTemplates:
    ACTION_TYPE_PROMPT = (
        "Reason very very succinctly about the {i}th action, then choose exactly one action type for the next step. "
        "IMPORTANT FORMAT: output exactly two lines and nothing else. "
        "Line 1 must be `Thought {i}: <brief thought>`. "
        "Line 2 must be `ActionType {i}: <type>`. "
        "The type must be exactly one of Search, Lookup, Finish. "
        "Do not include any arguments, markdown, bullets, numbering, code fences, or extra text."
    )

    ACTION_FROM_TYPE_PROMPT = (
        "You have already decided the next action type is {action_type}. "
        "Return exactly {num_guesses} valid concrete action candidates of that type for step {i}. "
        "Order candidates from most likely to least likely; candidate order is used as a confidence ranking. "
        "IMPORTANT FORMAT: output exactly two lines and nothing else. "
        "Line 1 must be `Thought {i}: <brief thought>`. "
        "Line 2 must be `Action {i}: <action1>, <action2>, ...`. "
        "Every returned action must use exact square-bracket syntax and must start with {action_type}[..."
    )

    ACTION_GUESS_PROMPT = (
        "Reason very very succinctly about the {i}th action, then return {num_guesses} candidates for the next action. "
        "Order candidates from most likely to least likely; candidate order is used as a confidence ranking. "
        "IMPORTANT FORMAT: output exactly two lines and nothing else. "
        "Line 1 must be `Thought {i}: <brief thought>`. "
        "Line 2 must be `Action {i}: <action1>, <action2>, ...`. "
        "Every action must use exact square-bracket syntax from the set Search, Lookup, Finish. "
        "For example: `Action {i}: Search[Barack Obama], Search[Obama], Lookup[Barack]`. "
        "Do not use markdown, bullets, numbering, code fences, XML tags, or explanatory text before or after the two lines. "
        "Even if uncertain, return exactly {num_guesses} valid actions, no more and no less."
    )

    RETRY_PROMPT = (
        "Attempt {attempt} failed. Please remember that you are acting as {role} and you need to output {num_guesses} valid actions. "
        "Return exactly two lines in this template and nothing else: "
        "`Thought {attempt}: <brief thought>` and `Action {attempt}: <action1>, <action2>, ...`. "
        "Use only Search[...], Lookup[...], or Finish[...]. "
    )

    REACT_INSTRUCTION = """Solve a question answering task with interleaving Thought, Action, Observation steps. Thought can reason about the current situation, and Action can be three types:
        (1) Search[entity], which searches the exact entity on Wikipedia and returns the first paragraph if it exists. If not, it will return some similar entities to search.
        (2) Lookup[keyword], which returns the next sentence containing keyword in the current passage.
        (3) Finish[answer], which returns the answer and finishes the task.
        Observations may be plain text or a structured JSON object. When structured JSON is present, trust its fields as the authoritative observation state.
        You may also see `SpeculativeHint` lines. These are non-authoritative hints from the speculative branch; use them to guide the next step, but prefer authoritative observations when they conflict.
        Here are some examples.
        """

    PROMPT_INSTRUCTION = """Now answer the question. Start with the thought always. Do not under any circumstances give me the actions first."""

    NEXT_STEP_PROMPT = """Thought {i}: {thought}
        Action {i}: {action}
        Observation {i}: {obs}"
        """

    GUESS_STEP_PROMPT = "Give me information about {} in wikipedia style. If wikipedia information is not available still give me the information. Do not give me any error messages. Just give me the information and nothing else"
