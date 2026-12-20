# Wikipedia RAG with Evidence-Guided Follow-Up

A Python command-line app that answers questions about a local collection of HTML articles. It cites the passages it used and can run targeted follow-up searches when the initial evidence leaves gaps. This is a standalone adaptation of my MIT xPRO RAG and Context Engineering Capstone Checkpoint 5.1.

## Checkpoint 6.1 audit

With a case file matching your local Wikipedia index, run the following **paid** steps independently. Choose a new output directory for each run. The second command only grades saved answers.

~~~sh
python -m evaluations run --cases path/to/cases.json --out results/run-01
python -m evaluations grade results/run-01 --out results/run-01/grades.jsonl
~~~

| Module | Responsibility |
|---|---|
| evaluations/runner.py | Shared lookup and paired answer generation |
| evaluations/trace.py | Stage timing, logical chat and embedding calls, reported chat tokens |
| evaluations/report.py | Offline source recall, citation matching and review forms |
| evaluations/grading.py | Reuse the existing judge on frozen answers |

Read report.md first. Each runs.jsonl line holds one case, shared lookup, per-path events, answers and the passages presented to the writers. Event offsets are relative to their phase. The timer excludes index loading and tool setup, includes graph compilation for the agent, and counts logical calls rather than SDK retries. summary.json is the flat comparison. config.json captures key run settings. Edit review.json to document human judgments. A matching bracketed ID is only a pointer. Semantic support requires checking the passage. Strict and lenient grades use the same saved text, identified by its SHA-256 hash. A nonempty `accepted_values` or `optional_facts` enables per-fact grading. Use `{}` and `[]` respectively when unused. Only `key_facts` count toward the denominator. Both rubrics report `dimensions` with counts for completeness, accuracy and citation support out of all required facts. Strict passing requires all three. The judge receives only cited passages from that answer’s retrieved evidence. Python verifies quote presence and the judge assesses meaning. Legacy cases retain the original pass/fail format.

To apply updated grading criteria to saved answers, add `--cases testInputs.json` to the grade command with a fresh output path. IDs and questions must match. Without this option, grading uses the original saved cases.

Both evaluators require an explicit `--cases` file. Supply a JSON array with a unique `id`, `question`, `sources`, `key_facts` and `grading_notes` for each case.

## Run locally

Use Python 3.11 or newer and an OpenRouter API key.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `OPENROUTER_API_KEY` in `.env`. On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` and use `Copy-Item .env.example .env`.

```sh
python -m rag_app ask "When did Shrek open theatrically in the United States?" --evidence --trace
```

The defaults are `data/Wikipedia` for local HTML and `.chroma/wikipedia` for the matching Chroma index. Both are ignored by Git. On a fresh checkout supply your own HTML and compatible index, or build one with `python -m rag_app index` only if needed. Indexing and asking make API calls that may incur charges. Indexing sends chunks for embedding. Asking sends queries for embedding and selected passages to the chat model. Keep your API key in `.env` or an environment variable. Set `RAG_CHAT_MODEL` to use another compatible OpenRouter chat model.

## Adaptive retrieval experiment

Add `--adaptive` to `python -m rag_app ask "Your question" --trace` or `python -m evaluations run --cases testInputs.json --out results/adaptive-01`. Both use paid model calls.

The default agent checks five passages once. Adaptive mode keeps the remaining ranked candidates locally. For multipart queries it interleaves unique subquery results in rank order. If the first check would trigger a search, the agent adds up to five cached passages and checks once more before deciding whether to search. This can cost one extra chat call and increases writer context. The baseline always sees the original five.

In adaptive evaluation records, `reserve` lists unused initial candidates in rank order, `paths.agent.expanded_hits` lists the ones added, and `paths.agent.checks` records both decisions when expansion occurs. `decision` remains the final check. Search events list the full initial candidate pools.

## How it works

```mermaid
flowchart TD
    Q["User question"] --> H["Hybrid search"]
    H --> R{"Planner route?"}
    R -->|Corpus-wide| X["Explain scan requirement and stop"]
    R -->|Multipart| D["Search 2–4 subqueries and merge hits"]
    R -->|Single or invalid plan| E["Keep original search hits"]
    D --> M{"Baseline mode?"}
    E --> M
    M -->|Yes| A["Write answer with passage citations"]
    M -->|No| C["Check evidence and verify quotes"]
    C --> F{"Targeted follow-up available?"}
    F -->|Yes| S["Run up to two article-scoped searches"]
    S --> U["Merge unique passages"]
    U --> A
    F -->|No| A
```

1. **Index** HTML as overlapping passages with stable article-and-chunk IDs. Store embeddings and passage text in Chroma. New indexes store visible article categories as a `categories` list on each passage when present. Category lists and hidden tags are excluded from embedding text. Inspect both with `python -m rag_app preview data/Wikipedia/Shrek.html --limit 1`.
2. **Retrieve** using 70% normalized vector similarity and 30% normalized BM25. For multipart questions, search two to four focused subqueries and interleave their results into up to five unique passages.
3. **Check evidence** in LangGraph. Each subquery becomes a numbered target, or the original question is the sole target. Python checks each target’s quotes against the combined evidence after normalizing whitespace.
4. **Follow up** with at most two targeted searches in one batch. Missing targets or invalid quotes trigger linked searches when the checker supplies no usable proposal. Search a named indexed article first if specified, with a one-hop link lookup when title resolution yields no hits.
5. **Answer** with passage citations and identify unresolved details using the combined evidence.

Use `--baseline` on the same question to compare initial retrieval with the agent workflow. `--evidence` shows the text supplied to the answer model. Quote validation checks text presence across passages, without verifying individual citations. Relevance and completeness still depend on the model's judgment.

## Use your own corpus

```sh
python -m rag_app index --corpus data/custom --index .chroma/custom
python -m rag_app ask --corpus data/custom --index .chroma/custom "Your question"
```

The corpus directory is scanned recursively for `.html` files. Keep the same corpus path for indexed questions so follow-up can resolve local links. Use a fresh index path to rebuild after changing the corpus. The app handles questions answerable from passages. Every question starts with hybrid retrieval and a planner call. When the planner identifies a corpus-wide question, the CLI explains that a full scan is required. Evaluations mark it for manual review. This skips evidence checking, answer generation and grading.

## Legacy 5.1 smoke test

Run `python -m rag_app.evaluation --cases path/to/cases.json` with matching cases. This paid comparison grades both answers from the same initial retrieval.

## Project layout

| File | Responsibility |
| --- | --- |
| `rag_app/__main__.py` | CLI and baseline comparison |
| `rag_app/indexing.py` | HTML extraction, chunking, and Chroma index creation |
| `rag_app/retrieval.py` | Hybrid ranking and article-scoped lookup |
| `rag_app/agent.py` | Query routing, evidence verification, and LangGraph workflow |
| `rag_app/evaluation.py` | Baseline comparison, source recall, and answer grading |

