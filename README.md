# Wikipedia RAG with Evidence-Guided Follow-Up

A Python command-line app that answers questions about a local collection of HTML articles. It cites the passages it used and can run targeted follow-up searches when the initial evidence leaves gaps. This is a standalone adaptation of my MIT xPRO RAG and Context Engineering Capstone Checkpoint 5.1.

## Checkpoint 6.1 audit

Follow the installation instructions below first. No API key is needed for these checks.

~~~sh
python -m unittest discover -s tests -v
python -m evaluations.probes
~~~

After indexing the sample corpus, run the following **paid** steps independently. Choose a new output directory for each run. The second command only grades saved answers.

~~~sh
python -m evaluations run --out results/sample-01
python -m evaluations grade results/sample-01 --out results/sample-01/grades.jsonl
~~~

| Module | Responsibility |
|---|---|
| evaluations/cases/audit.json | Seven sample-specific cases with expectations |
| evaluations/runner.py | Shared lookup and paired answer generation |
| evaluations/trace.py | Stage timing, logical chat and embedding calls, reported chat tokens |
| evaluations/report.py | Offline source recall, citation matching and review forms |
| evaluations/grading.py | Reuse the existing judge on frozen answers |
| evaluations/probes.py | Reproduce controlled workflow failures |

Read report.md first. Each runs.jsonl line holds one case, shared lookup, per-path events, answers and the passages presented to the writers. Event offsets are relative to their phase. The timer excludes index loading and tool setup, includes graph compilation for the agent, and counts logical calls rather than SDK retries. summary.json is the flat comparison. config.json captures key run settings. Edit review.json to document human judgments. A matching bracketed ID is only a pointer. Semantic support requires checking the passage. Strict and lenient grades use the same saved text, identified by its SHA-256 hash. The judge sees reference facts and the answer only.

For the original Wikipedia index, supply matching --corpus, --index and --cases paths to run. The bundled budget expectation applies only to the sample. The original Poland and Shrek runs are absent from this archive. Do not apply the sample rubric to a larger corpus. To compare rubrics on Poland, include that case with the original expected facts and freeze one answer before grading. A fresh run cannot reproduce an earlier answer exactly.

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
python -m rag_app index
python -m rag_app ask "Who played Barbie and Ken in the 2023 film, and where were those actors born?" --evidence --trace
```

The sample corpus contains three short, locally authored HTML articles. Indexing and asking make API calls that may incur charges. Indexing sends chunks for embedding. Asking sends queries for embedding and selected passages to the chat model. Keep your API key in `.env` or an environment variable. Set `RAG_CHAT_MODEL` to use another compatible OpenRouter chat model.

## How it works

```mermaid
flowchart TD
    Q["User question"] --> H["Hybrid search"]
    H --> R{"Multipart question?"}
    R -->|Yes| D["Search 2–4 subqueries and merge hits"]
    R -->|No| E["Keep original search hits"]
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

1. **Index** HTML as overlapping passages with stable article-and-chunk IDs. Store embeddings and passage text in Chroma.
2. **Retrieve** using 70% normalized vector similarity and 30% normalized BM25. For multipart questions, search two to four focused subqueries and interleave their results into up to five unique passages.
3. **Check evidence** in LangGraph. Each subquery becomes a numbered target, or the original question is the sole target. Python checks each target’s quotes against the combined evidence after normalizing whitespace.
4. **Follow up** with at most two targeted searches in one batch. Missing targets or invalid quotes trigger linked searches when the checker supplies no usable proposal. Search a named indexed article first if specified, with a one-hop link lookup when title resolution yields no hits.
5. **Answer** with passage citations and identify unresolved details using the combined evidence.

Use `--baseline` on the same question to compare initial retrieval with the agent workflow. `--evidence` shows the text supplied to the answer model. Quote validation checks text presence across passages, without verifying individual citations. Relevance and completeness still depend on the model's judgment.

## Use your own corpus

```sh
python -m rag_app index --corpus data/Wikipedia --index .chroma/wikipedia
python -m rag_app ask --corpus data/Wikipedia --index .chroma/wikipedia "Your question"
```

The corpus directory is scanned recursively for `.html` files. Keep the same corpus path for indexed questions so follow-up can resolve local links. Use a fresh index path to rebuild after changing the corpus. The app handles questions answerable from passages. Explicit inventory requests such as “How many articles are in this collection?” receive a fixed reply before API key or index setup in the CLI. Evaluation suites still initialize shared resources, but skip model and retrieval calls for matching cases. Other phrasings can reach the model router.

## Legacy 5.1 smoke test

After running `python -m rag_app index`, run:

```sh
python -m rag_app.evaluation
```

The evaluator uses `testInputs.json` to compare baseline retrieval and evidence-guided follow-up on the same initial passages. The three sample questions cover multipart retrieval, a direct factual lookup, and abstention when the corpus lacks an answer. The report includes both answers, retrieved passage IDs, source recall, and strict and lenient judge verdicts. Source recall measures whether the expected articles appeared among the retrieved passages. It is reported as null for cases with no expected source.

Pass `--cases`, `--corpus`, and `--index` to evaluate a different question set and index. Evaluation makes additional model calls for grading. The sample scores are a smoke check for this small corpus.

## Project layout

| File | Responsibility |
| --- | --- |
| `rag_app/__main__.py` | CLI and baseline comparison |
| `rag_app/indexing.py` | HTML extraction, chunking, and Chroma index creation |
| `rag_app/retrieval.py` | Hybrid ranking and article-scoped lookup |
| `rag_app/agent.py` | Query routing, evidence verification, and LangGraph workflow |
| `rag_app/evaluation.py` | Baseline comparison, source recall, and answer grading |
| `testInputs.json` | Sample questions with expected sources and grading notes |

