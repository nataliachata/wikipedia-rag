# Wikipedia RAG

Ask questions about a local collection of Wikipedia HTML files. The app retrieves passages, checks for missing facts, and writes an answer with passage citations.

[Question flow](#how-a-question-becomes-an-answer) · [Commands](#available-commands) · [Evaluation logs](#reading-evaluation-logs)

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

- **Baseline** writes directly from up to five passages selected after routing.
- **Agent** checks the same passages, revisits unused results for missing facts when available, and can run up to two follow-up searches.

### Compare models

```sh
python -m rag_app compare
```

Runs the agent once per question for each configuration. Four cases produce 16 agent runs. Each configuration plans its own searches. The Judge stays fixed at GPT-5.4 Mini.

| Router and Decide | Answer       |
| ----------------- | ------------ |
| GPT-5.4 Mini      | GPT-5.4 Mini |
| GPT-5.4           | GPT-5.4      |
| GPT-5.4 Nano      | GPT-5.4 Mini |
| GPT-5.4 Nano      | GPT-5.4 Nano |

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

### How grading works

GPT-5.4 Mini reviews each answer once. Both grades use that review.

- **Lenient** allows minor omissions. The Judge must accept the answer, and every covered fact must be accurate and supported.
- **Strict** requires a lenient pass and coverage of every required fact.

Each required fact gets a numbered `fact_id`. Python matches the Judge’s assessments by ID, even if they arrive out of order. Missing, duplicate or unexpected IDs produce a grading error.

The Judge can use several cited passages together. Python verifies that the answer cited those IDs and that they were retrieved. The Judge assesses whether the text supports the claim.

### What to look for

Open the log in a text editor and search for `SUMMARY` to compare configurations.

- **Timing** includes retrieval and answer generation. It excludes index loading and grading.
- **Evaluation logs** compare `routed_k5` (baseline) with `agentic_k5` (agent). Check the answers, evidence, generation time and chat calls side by side.
- **Search history** shows Router’s queries, ranked passages and Decide’s replies. Look for `Rechecked unused passages` to see which results the agent reused. `FOLLOW-UP HITS` lists fresh searches.
- **Source matches** count passages from expected articles. A matching article can still be missing the fact you need.
- **Shared fact checks** show coverage, accuracy and citation support for the answer. Review the Judge’s explanation and passage IDs for each fact, especially when the overall verdict and fact counts disagree.
- **Comparison logs** include per-case timing and embedding counts, plus chat tokens and costs by role and model. Both tables describe the same calls. Judge usage is separate. Chat totals exclude embeddings.
- **Reported** charges come from the provider. **Estimated** charges use [reference rates](evaluations/suite.py). Missing amounts appear as `unknown`.
- **Privacy** — Evaluation sends questions, evidence, and answers to OpenRouter. Git ignores local logs, which include full passages. Review them before sharing.

## LLM roles

Each role uses a different prompt. The same model can play several roles.

- **Router — search planner.** Decides whether to keep the initial search, split the question into smaller searches, or stop for a corpus-wide request.
- **Decide — evidence checker.** Checks facts individually. It can group related gaps into one search or split them across two searches.
- **Answer — writer.** Uses the retrieved passages to answer the question, cite sources, and flag unresolved details.
- **Judge — evaluator.** Runs only during evaluation and model comparison. It checks each answer once. Python uses the same findings for both grades.

## How a question becomes an answer

Follow the **blue path** for a simple lookup. **Purple** shows how Router splits a question. **Pink** shows how Decide fills gaps, including its only rerun. If a fact is missing and its search has unused passages, Decide reviews them alongside the initial results. This takes one extra model call and runs no new search. Router reads only the original question, not the search results.

```mermaid
flowchart TD
    Q(["USER question"]) --> S["SEARCH<br/>Local Wikipedia"]
    S --> R{"ROUTER<br/>Which lookup?"}
    R -->|Single / Invalid Plan| E["Keep up to 5 original passages"]
    E --> C{"DECIDE<br/>Evidence sufficient?"}
    C -->|Yes| A(["ANSWER<br/>with citations<br/>Flag unresolved details"])

    R -->|Multi-part| D["Split into 2–4 questions<br/>Keep the shared subject"]
    D -. Search in parallel .-> S
    S -. Subquery results .-> M["Merge rankings<br/>Keep up to 5 and set extras aside"]
    M --> C

    C -.->|No| F["MISSING FACTS<br/>• Check remaining passages<br/>• Search local index<br/>• Search specific / linked articles"]
    F -->|Successful check| A
    F -. Search for relevant passages .-> S
    S -->|Follow-up results| U["Add new passages to existing evidence"]
    U --> A
    R -->|Corpus-wide| X["Explain the need for a full scan<br/>STOP"]

    classDef endpoint fill:#FFE4CC,stroke:#C45113,stroke-width:2px,color:#7C2D12,font-size:16px
    classDef search fill:#DBEAFE,stroke:#2563EB,stroke-width:2px,color:#172554,font-size:16px
    classDef router fill:#E9D5FF,stroke:#7E22CE,stroke-width:2px,color:#3B0764,font-size:16px
    classDef decide fill:#FBCFE8,stroke:#BE185D,stroke-width:2px,color:#831843,font-size:16px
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
    linkStyle 5,8,14 stroke:#9333EA,stroke-width:2px
    linkStyle 6,7 stroke:#9333EA,stroke-width:2px,stroke-dasharray:6 4
    linkStyle 10,12,13 stroke:#DB2777,stroke-width:2px
    linkStyle 9,11 stroke:#DB2777,stroke-width:2px,stroke-dasharray:6 4
```

### What happens to unused passages?

Take a question about Shrek’s U.S. release, Oscar ceremony date and award recipient.

1. **Search by fact.** Router can create a separate query for each detail. Python adds the shared subject to queries Router marks as dependent on it when the name is missing. Each search combines BM25 keyword scores (30%) and embedding similarity (70%).
2. **Merge the results.** The app takes turns across the ranked lists, skipping duplicate passage IDs. The first five unique passages replace the original results. A winners table ranked fifth in the award search can miss that cutoff.
3. **Recheck once.** If the recipient is missing, Python adds unused passages from the recipient search. Decide reviews them alongside the initial five. This costs one extra model call and reuses results already in memory.
4. **Search again only if needed.** If the recheck leaves a gap, the app searches the local index. If there were no relevant extras to recheck, it searches the selected article. If no article was selected or the search finds no hits, it searches matching linked articles. Decide can see up to five suggested linked titles.
5. **Write the answer.** Answer sees each passage once, with a map showing which subqueries and follow-ups found it. Fresh results go directly to Answer. The map helps locate evidence, but only the passage text can support a claim.

For offline command help, run `python -m rag_app --help`.
