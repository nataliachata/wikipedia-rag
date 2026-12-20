# Wikipedia RAG

Build a dependable standalone Python application for answering questions from local Wikipedia HTML. The goal is to make it possible to tell whether a follow-up search improved an answer, what evidence supports it, how long it took and what it cost.

The design grew out of MIT xPRO Checkpoint 5.1. Course feedback supplies useful failure cases. Keep the product independent of course folders, grading requirements and external checkpoint scripts. This repository should work on its own with locally supplied Wikipedia HTML and a matching index.

## Working with Natalia

- Read the relevant implementation and tests first. Check the working tree and preserve unrelated edits. Work directly in this repo. Do not commit or push without explicit approval.
- Explain design decisions with a concrete question and trace its data through the functions. Discuss architectural changes, new dependencies and changes to evaluation criteria before implementing them. Make routine fixes and test them directly.
- Keep changes focused. Report the files changed, tests run, observed results and remaining uncertainty. Distinguish simulated behavior from live measurements.
- These priorities give context for future tasks. Opening the project does not authorize a paid run or a rewrite.

## Where to start

| Area        | Files and responsibilities                                                                                                                                                                     |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Application | `rag_app/__main__.py` exposes the index and ask commands. Check this path when verifying user-visible behavior.                                                                                |
| Data        | `rag_app/indexing.py` extracts passages. `rag_app/retrieval.py` combines vector and BM25 retrieval and supports focused searches.                                                              |
| Decisions   | `rag_app/agent.py` plans retrieval, checks evidence, runs follow-ups through LangGraph and writes cited answers.                                                                               |
| Experiments | `evaluations/runner.py` shares initial retrieval between a baseline writer and an evidence-guided agent. `evaluations/trace.py` records timing and usage.                                      |
| Review      | `evaluations/report.py` summarizes runs and prepares fact reviews. `evaluations/grading.py` grades frozen answers. Read `docs/audit.md` for known issues and verify them against current code. |
| Local data | Use `data/Wikipedia/` with `.chroma/wikipedia/` and matching cases. |

## Local verification

Run from the repository root. Reuse an existing virtual environment or create one with `python -m venv .venv` and activate it. Install missing dependencies with `python -m pip install -r requirements.txt`.

These checks require no API key.

```sh
python -m rag_app ask --help
python -m evaluations run --help
```

Add deterministic tests for changed behavior. Use scripted replies, small fixtures and controlled clocks for accounting tests. Avoid network calls, sleeps and machine-specific latency thresholds in unit tests. Compare the real CLI workflow with the evaluation path when changing routing or retrieval.

Indexing, asking, live evaluations and model grading can incur charges. For an authorized live run, verify that OPENROUTER_API_KEY is configured without displaying it. Use matching corpus, index and cases. Reuse a compatible index and choose a fresh output directory. See README.md for commands. Preserve existing results and keep secrets, local indexes, private traces and virtual environments out of version control.

## Next engineering priority — performance and cost

Extend the existing evaluation path. Start by validating a single saved case end to end before benchmarking a suite. The following are targets to implement and verify, not claims about current coverage.

### Performance

- Preserve raw per-case events. Record model IDs, corpus and case versions, retrieval settings, repetition number and errors. Separate cold setup, index loading and warm query time. State whether graph compilation is included.
- Compare baseline and agent on identical questions and initial hits. Repeat trials, account for order effects and report sample size, failures, median and p95 when enough measurements exist. Use wall time for elapsed latency because parallel searches overlap.
- Report answer completeness, citation support and retrieval quality alongside speed. An empty answer or failed request must not appear as a successful fast response.

### Cost

- Preserve usage per stage and model. Distinguish chat input, cached input when available, chat output and embedding tokens. An embedding call count alone cannot determine token cost.
- Use configurable rates with model ID, units, currency, source and effective date. Keep provider-reported charges separate from estimates. Mark missing usage or prices as unknown and identify partial totals. Track indexing and judging separately from answering.
- Include shared lookup once in each standalone path estimate. For actual paired experiment usage, add shared lookup once plus both branches. For example, if lookup costs 2 cents, baseline 3 and agent 5, standalone totals are 5 and 7 cents. The paired run costs 10 cents.
- Test that example, partial failures, missing metadata, zero usage, different model prices and overlapping calls. Logical model calls may omit provider retries. Document any gap between measured usage and billing.

### Evidence and robustness

- Retain raw planner output, validation outcome, fallback action and executed searches as separate observations. Test malformed plans, missing evidence, unsupported questions and untrusted instructions in retrieved text.
- Check each requested fact against its cited passage. A matching passage ID alone does not prove support. Compare grading rules on the same saved answer.
- Use the Shrek routing mismatch as a regression idea. Verify this repo's prompt and validator first. Use scripted fixtures or a matching corpus for Shrek.
- Keep machine-readable results useful for a future React and TypeScript visualization. Preserve stable case identifiers and document schema changes. Keep provider credentials server-side.

## Collaborative debugging

- Work at a human pace, one logical step at a time.
- Explain what we are investigating and why.
- Let me form a hypothesis before revealing the solution.
- Walk through execution using actual inputs and outputs.
- Suggest breakpoints and variables to inspect.
- Explain unexpected behavior before proposing fixes.
- Wait for my confirmation before implementing a fix
  during collaborative debugging.
- Avoid unrelated refactoring.
- Verify each change together before moving on.
