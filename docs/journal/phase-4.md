# Phase 4: The agents

**Concepts:** agents vs plain code, tool calling, shared state, grounding, hallucination,
prompt injection, human in the loop, LLM evaluation, fresh test cases after a fix.

**My guesses:** not given.

**What happened:** seven agents investigate a moment and write a report that waits for
approval. Gemini and the no-LLM baseline tied at 50 of 60. Gemini found more incidents; the
baseline raised fewer false alarms.

**What surprised me:** Gemini invented nothing, yet was still wrong 10 times: correct facts,
wrong conclusion. And it was "highly confident" every single time.

**What I would do differently:** write down what does *not* count as an incident before
building the prompts.
