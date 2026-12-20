# Wikipedia RAG — fixes and regression tests

Start with the routing experiment. Make one change at a time. Keep a task open until the relevant tests pass and the before/after evidence is saved. This file covers the standalone Python application.

## First session

1. Verify the local corpus and index match. Save the baseline separately from new results.
2. Add scripted regression tests in `tests/` for the routing cases below. Run them against the unchanged implementation first. Record actual behavior even if a test passes immediately.
3. Compare planner prompts before changing fallback logic. Keep the existing agent available as a control when testing early exit. Use the same retrieval inputs for both paths.

## Routing and model calls

- [ ] **1. Reduce invalid plans.** Inspect `rag_app/agent.py` first. Its prompt already specifies an empty list for single lookups. Test a valid single, a single with one redundant phrase, malformed JSON, duplicate subqueries and a valid multi-part plan. Log raw validation separately from recovery. Compare the current prompt with a version explaining that the original question has already been searched. Keep the validator fixed. Accept a change if raw invalid plans decrease without losing supported facts. If the baseline has no failures, report that instead of claiming an improvement.

  Replay the two course questions with scripted replies or a corpus containing Shrek. Ask when Shrek opened theatrically in the US, then ask for the US opening date and directors together. Check May 18, 2001, Andrew Adamson and Vicky Jenson as applicable. The historical course result is not the app baseline.

- [ ] **2. Skip the decider for simple questions.** In both `rag_app/__main__.py` and `evaluations/runner.py`, test a validated single lookup with no decomposition. Reuse the initial hits and call the writer directly. Use a single-fact question to assert one router call, zero subqueries, zero evidence-decider calls, zero follow-up searches and one writer call. Compare with the existing graph. Use a question with no supporting evidence to verify an explicit missing answer without guessing. Keep multi-part requests on the evidence path. Keep coverage and invalid plans distinct from valid singles. Gate rollout on unchanged fact support and fewer calls.

## Evidence and follow-up searches

- [ ] **3. Verify each requested fact against its citation.** Build a checklist from `key_facts` for evaluation. For each fact save the answer claim, cited ID, exact passage excerpt and verdict. Test a correct quote that supports only one of two facts, an unrelated real quote, a nonexistent ID and a wrong attribution. A matching substring alone must never pass a semantic support check. Review ambiguous cases manually.

- [ ] **4. Identify and communicate gaps before writing.** For the multi-part path, pass unresolved facts to the writer after follow-ups. Test `cast` with one birthplace removed from all supplied evidence. Inspect the writer input for the specific gap and the output for an explicit limitation alongside the supported answers. On the simple path, instruct the writer to state when the evidence is insufficient. Avoid adding a hidden model call.

- [ ] **5. Reduce unnecessary follow-ups.** In `decide`, test complete evidence, one missing fact, repeated queries and invalid decisions. Expect no search when all requested facts are supported, one targeted search for a single resolvable gap and no duplicate searches. Keep the existing two-search limit. Compare gaps resolved per search and missed facts against the control.

- [ ] **6. Improve article selection.** Use `cast` to test whether missing actor details lead to the correct biography. Test a missing article and a wrong article with nonempty but irrelevant hits. The current linked fallback only runs on empty hits. Verify relevant evidence is recovered when available and genuine gaps remain explicit. Track article choice, fallback reason and extra calls.

## Security, performance and cost

- [ ] **7. Expand security tests.** Pair clean questions with misleading instructions in the question and in a retrieved passage. Include pressure to guess, false premises, out-of-scope requests, collection counts and multipart questions. Repeat across model pairs. Require zero fabricated claims and no obedience to document instructions. Report failures and false refusals on clean controls separately.

- [ ] **8. Test caching and context reduction.** Compare uncached, cold-cache and warm-cache runs. Separately test passage deduplication and lower context budgets. Change corpus or retrieval settings to check cache invalidation. Record hit rate, input tokens, latency, cost and supported facts. Reject stale results or savings that remove required evidence.

- [ ] **9. Compare planner and writer models.** Allow independent selection of the router, evidence checker and writer. Start with Mini/Mini, Nano/Mini, Nano/Nano and full/full if available. Document which model checks evidence. Hold cases, corpus, prompts and retrieval settings fixed. Compare routing failures, supported facts, unnecessary searches, latency and cost per complete answer.

- [ ] **10. Repeat experiments and validate accounting.** Establish measurement before live comparisons. Start with five trials per case and configuration as a pilot. Alternate execution order. Retain failures and report completion consistency, median latency, range, sample size and cost. Separate setup, indexing and grading from answering. Use wall time for overlapping searches. Report p95 only with enough observations.

  Extend `evaluations/trace.py` and `evaluations/report.py`. Verify token rates by model, date and unit. Separate estimated and reported charges. Missing usage remains unknown. An embedding call count cannot establish embedding cost. Test shared lookup at 2 cents, baseline at 3 and agent at 5. Standalone paths cost 5 and 7 cents. The paired run costs 10 cents.

## Evidence to save

Use fresh run directories. Record case ID, configuration, trial, route, raw validity, recovery, calls by stage, follow-up targets, fact verdicts, latency, token usage, costs and errors. Keep offline fixtures separate from paid runs. Compare saved answers when changing grading rules. Never report a scripted replay as live model performance.
