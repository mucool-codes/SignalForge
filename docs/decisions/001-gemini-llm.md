# 001: Use Gemini as the LLM for the agents

**Date:** 2026-12-18

**Decision:** the agents use Google's Gemini through LangChain Google GenAI, instead of
Claude through LangChain Anthropic as first planned.

**How:** the provider and model name live in `configs/agents.yaml`. Agents get their chat
model from one factory function, so switching provider later is a config change, not a
code change.

**Why:** Mukul's choice of LLM provider (2026-12-18).

**Effect:** only Phase 4 changes. Phases 0 to 3 use no LLM.
