# Part C pilot — recovered from logs, not a first-class artifact

**Read this before citing the numbers below.**

The one Part C episode that completed produced its structured `runs.json` and
then lost it: the next attempt, which failed on its first API call to a quota
error, overwrote the file. The runner now writes timestamped sweeps and treats
`runs.json` as a pointer (`scripts/exp_agent_discovery.py`), so this cannot
recur — but the fix came after the loss.

What survives is the runner's printed summary in `outputs/agent_run2.log`:

```
==============================================================================
PART C — does forcing the agent to measure change what it claims?
==============================================================================

ioi:
  grounded  n=1  suff=+nan  nec=+nan  F1=0.00  grounding=nan  passes=263
  blind     n=1  suff=+0.056  nec=+0.966  F1=0.88  grounding=0.00  passes=5
  -> measurement is worth +nan sufficiency on this task
==============================================================================
```

Agent: `google/gemini-3.6-flash`. Model under study: `gpt2-small` on CPU.
Config: 1 seed, IOI only, max-steps 20, budget 2500 forward passes.

## What it shows, and what it does not

**Blind condition (measurement tools removed).** The agent submitted a
24-component circuit having measured **none** of it — grounding rate 0.00 — and
that circuit scored 0.056 sufficiency against 0.966 necessity. High F1 (0.88)
against the published circuit with zero grounding is the signature the
experiment was designed to detect: the agent is reciting a circuit it knows
from the literature, not finding one. This is the predicted phenomenon.

**Grounded condition.** `nan` throughout, because the agent hit the 20-step cap
without submitting after spending 263 forward passes. That is a fact about the
budget that was set, not about the agent, and it is why the grounded/blind
comparison cannot be made from this run.

## Status

**n = 1, one task, one condition scored.** This is a pilot and is described as
one everywhere it appears: the paper names it in Limitations rather than giving
it a section, and both documentation PDFs mark it pilot-stage.

The blocker is quota, not code. Google AI Studio's free tier allows 20 requests
per model per day; one episode needs roughly 15. The design calls for
≥5 seeds × 2 conditions × 3 tasks ≈ 450 requests. Groq's free tier is large
enough, and `glassbox/agent/llm.py` already supports it — set `GROQ_API_KEY`
and re-run with no other change.
