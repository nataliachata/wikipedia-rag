# Wikipedia RAG

Ask questions about a local collection of Wikipedia HTML files. The app retrieves passages, checks for missing facts, and writes an answer with passage citations.

## Setup

Use Python 3.12 and run commands from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create a local `.env` file with `OPENROUTER_API_KEY=your-key`.
Put the Wikipedia HTML files in `data/Wikipedia/`.

Run this command once to build the Chroma database from your Wikipedia files. Skip this step if you already have a matching database.

```sh
python -m rag_app.indexing
```

- **First run** — Creates the database in `.chroma/wikipedia/`. Asking questions and running evaluations reuse it.
- **Running the command again** — If that folder exists, the command stops with an error before generating any embeddings. The database stays unchanged.
- **To rebuild from scratch** — Rename or move the `.chroma/wikipedia/` folder, then run the same command again. This generates new embeddings for all articles and incurs API costs.

### What indexing does to each HTML article

- **Removes page clutter** such as navigation and language menus, edit controls, footers, scripts, and styles.
- **Removes inline citation markers** like `[1]` and `[a]`, while keeping reference lists and explanatory footnotes.
- **Keeps text from** headings, tables, infoboxes, captions, and related-topic boxes.
- **Saves visible categories** as passage metadata and excludes all categories from the embedded text. Removes maintenance categories.
- **Splits the text** into passages of up to 230 words, with a 40-word overlap between consecutive passages.
- **Embeds each passage** and stores its vector, text, ID, and metadata in Chroma.

## Available commands

### Ask one question

```sh
python -m rag_app ask "When did Shrek open theatrically in the United States?"
```

Prints the answer without creating an evaluation log. Citations such as `[Shrek.html#3]` identify the article and passage. The default chat model is GPT-5.4 Mini. Set `RAG_CHAT_MODEL` to override it for this command.

### Evaluate follow-ups

```sh
python -m rag_app evaluate
```

Runs the four questions in [testInputs.json](testInputs.json) using GPT-5.4 Mini. Each question gets one shared initial lookup and two answers.

- **Baseline** writes from the initial five passages.
- **Agent** checks those passages and can run up to two focused searches before writing.

A fixed GPT-5.4 Mini judge grades each answer under strict and lenient rubrics. The log includes source matches (how many retrieved passages come from expected articles), elapsed time, chat calls, and follow-up counts. A source match alone does not verify a claim. Cases with accepted values or optional facts also get per-fact checks for completeness, accuracy, and citation support. An invalid grade is recorded as an error.

### Compare models

```sh
python -m rag_app compare
```

Runs the agent once per question for each configuration. Four cases produce 16 agent runs. Each configuration plans its own searches. The judge stays fixed at GPT-5.4 Mini.

| Router and Decide | Answer |
|---|---|
| GPT-5.4 Mini | GPT-5.4 Mini |
| GPT-5.4 | GPT-5.4 |
| GPT-5.4 Nano | GPT-5.4 Mini |
| GPT-5.4 Nano | GPT-5.4 Nano |

Compare grades alongside time, chat tokens, and cost. One run per case is a snapshot. Model replies and rankings can vary.

## Reading evaluation logs

### Where to find your logs

Run the commands from the project root. The first time you run `evaluate` or `compare`, the app creates a **`logs/` folder next to `testInputs.json`**. Look for the line starting with `Log:` in your terminal to find the exact file.

```text
wikipedia-rag/
├── testInputs.json
└── logs/
    ├── evaluation_2026-12-20_143000_000000Z.log
    └── comparison_2026-12-20_150000_000000Z.log
```

- `evaluate` creates an `evaluation_…log` file.
- `compare` creates a `comparison_…log` file.
- `ask` prints the answer without creating a log.

Each new log has a UTC timestamp. Previous runs stay in the folder, which Git ignores.

### What to look for

Open the log in a text editor and search for `SUMMARY` to compare configurations.

- **Timing** includes retrieval and answer generation. It excludes index loading and grading.
- **Evaluation logs** group each question by route, baseline, and agent. Compare `routed_k5` (baseline) with `agentic_k5` (follow-ups). Each answer has its own grades, source matches, latency, call counts, and evidence passages. Raw Router and Decide replies, accepted searches, and scored hits show how the evidence changed. The summary counts passes and graded cases for each path.
- **Comparison logs** include per-case timing and embedding counts, plus chat tokens and costs by role and model. Both tables describe the same calls. Judge usage is separate. Chat totals exclude embeddings.
- **Reported** charges come from the provider. **Estimated** charges use [reference rates](evaluations/suite.py). Missing amounts appear as `unknown`.
- **Privacy** — Evaluation sends questions, evidence, and answers to OpenRouter. Git ignores local logs, which include full passages. Review them before sharing.

## LLM roles

Each role uses a different prompt. The same model can play several roles.

- **Router — search planner.** Decides whether to keep the initial search, split the question into smaller searches, or stop for a corpus-wide request.
- **Decide — evidence checker.** Identifies missing facts and proposes up to two follow-up searches.
- **Answer — writer.** Uses the retrieved passages to answer the question, cite sources, and flag unresolved details.
- **Judge — evaluator.** Runs only during evaluation and model comparison. It grades each answer twice, once strictly and once leniently.

Judge uses one of two prompts per case. `JUDGE_SYSTEM` returns a pass or fail. `FACT_JUDGE` also checks each required fact for completeness, accuracy, and citation support.

## How a question becomes an answer

**Dashed arrows** carry questions to Hybrid Search and return passages to the next step. Follow the same color through both arrows. **Solid arrows** show how the app uses the results. Only the first search leads to Router.

```mermaid
flowchart TD
    Q["User question"] --> S["Hybrid Search<br/>Search local Wikipedia"]
    S --> R{"Router<br/>What does the question need?"}
    R -->|Single or invalid plan| E["Keep up to 5 original passages"]
    E --> C{"Decide<br/>Is evidence missing?"}
    C -->|No| A["Answer with citations<br/>Flag any unresolved details"]

    R -->|Multipart| D["Split the original question by fact<br/>2–4 search queries"]
    D -. Search each question in parallel .-> S
    S -. Return ranked passages .-> M["Replace the original results<br/>Keep up to 5 unique passages"]
    M --> C

    C -->|Yes| F["Follow up on missing facts<br/>Up to 2 follow-ups"]
    F -. Search specific or linked articles .-> S
    S -. Return matching passages .-> U["Keep the original evidence<br/>Add any new passages"]
    U --> A

    R -->|Corpus-wide| X["Explain why a full scan is needed<br/>Stop here"]

    classDef endpoint fill:#FFE4CC,stroke:#C45113,stroke-width:2px,stroke-dasharray:6 4,color:#7C2D12
    classDef search fill:#DBEAFE,stroke:#2563EB,stroke-width:2px,color:#172554
    classDef router fill:#E9D5FF,stroke:#7E22CE,stroke-width:2px,color:#3B0764
    classDef decide fill:#FBCFE8,stroke:#BE185D,stroke-width:2px,color:#831843
    classDef split fill:#FAF5FF,stroke:#A855F7,color:#3B0764
    classDef follow fill:#FFF1F7,stroke:#EC4899,color:#831843
    classDef action fill:#FAFAFC,stroke:#94A3B8,color:#1E293B
    class Q,A endpoint
    class S search
    class R router
    class C decide
    class D,M split
    class F,U follow
    class E,X action
    linkStyle 0,1,2,3,4 stroke:#2563EB,stroke-width:4px
    linkStyle 5,8 stroke:#9333EA,stroke-width:2px
    linkStyle 9,12 stroke:#DB2777,stroke-width:2px
    linkStyle 6,7 stroke:#9333EA,stroke-width:2px,stroke-dasharray:6 4
    linkStyle 10,11 stroke:#DB2777,stroke-width:2px,stroke-dasharray:6 4
```

### Why search again?

Imagine asking **“Who played Barbie and Ken, and where was each actor born?”**

- **Router sees the question.** It can split the search by character. The app merges the two sets of results and replaces the first set. If Router returns an invalid plan, the app keeps the original passages and continues to Decide.
- **Decide sees the passages.** They might name Margot Robbie and Ryan Gosling but omit their birthplaces. Decide can use those names to search the actors’ biographies while keeping the film evidence.
- **Answer sees the combined evidence.** Follow-up results go straight to Answer, even if the search finds nothing new. None of the three commands runs Decide a second time.

**Evaluation paths.** `ask` prints the agent answer. `evaluate` also writes a baseline answer directly from the initial passages, skipping Decide. `compare` runs the agent for each model configuration. Both evaluation commands grade completed answers and flag corpus-wide requests for manual review.

Search combines BM25 keyword scores (30%) with embedding similarity (70%). Follow-up suggestions include current articles and up to five linked titles matched against the question and retrieved text.

For offline command help, run `python -m rag_app --help`.
