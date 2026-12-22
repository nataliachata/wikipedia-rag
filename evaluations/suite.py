"""Compare follow-up searches and model configurations."""
import json
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from rag_app import agent, retrieval
from .grading import grade
from .logs import comparison_summary, evaluation_summary, log_case, section, summary_text
from .runner import capture

MINI = "openai/gpt-5.4-mini"
NANO = "openai/gpt-5.4-nano"
FULL = "openai/gpt-5.4"
CONFIGS = [(MINI, MINI), (FULL, FULL), (NANO, MINI), (NANO, NANO)]
# Reference rates, USD per million input and output tokens.
RATES = {MINI: (0.75, 4.50), FULL: (2.50, 15.00), NANO: (0.20, 1.25)}


def total(values):
    values = list(values)
    return sum(values) if all(v is not None for v in values) else None


def measure(planner, writer, *phases):
    chats = [event for phase in phases for event in phase["events"] if event["kind"] == "chat"]
    for event in chats:
        model = writer if event["stage"] == "answer" else planner
        event["model"] = model
        inputs, outputs = event.get("input_tokens"), event.get("output_tokens")
        if inputs is not None and outputs is not None and model in RATES:
            a, b = RATES[model]
            event["estimated_usd"] = (a * inputs + b * outputs) / 1_000_000
    return dict(calls=chats, seconds=round(sum(p["wall_ms"] for p in phases) / 1000, 3),
                chat_calls=len(chats), embedding_calls=sum(p["embedding_calls"] for p in phases),
                **{k: total(e.get(k) for e in chats) for k in
                   ("input_tokens", "output_tokens", "reported_usd", "estimated_usd")})


def summarize(rows):
    completed = [row for row in rows if "seconds" in row]
    return dict(cases=len(rows), completed=len(completed),
                **{rubric: {status: sum(r[rubric] == status for r in rows)
                             for status in ("pass", "fail", "error", "skipped")}
                   for rubric in ("strict", "lenient")},
                mean_seconds=round(sum(r["seconds"] for r in completed)/len(completed), 3)
                if completed else None)


def run(command, key, corpus, index_dir):
    cases = json.loads(Path("testInputs.json").read_text(encoding="utf8"))
    if not isinstance(cases, list) or not cases or any(
        not isinstance(c, dict) or not {"id", "question", "sources", "key_facts", "grading_notes"} <= c.keys()
        for c in cases
    ) or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Expected complete test cases with unique IDs.")
    passages, *index = retrieval.load_index(index_dir, key)
    paired = command == "evaluate"
    configs = CONFIGS[:1] if paired else CONFIGS
    judge = agent.make_llm(key, 0, model=MINI)
    folder = Path("logs")
    folder.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S_%fZ")
    output = folder / f"{'evaluation' if paired else 'comparison'}_{stamp}.log"
    print(f"Log: {output}")
    with output.open("x", encoding="utf8") as stream:
        section(stream, "RUN" if paired else "EXPERIMENT",
                f"Cases  {len(cases)}   |   Judge  {MINI}   |   Initial passages  {retrieval.TOP_K}\n"
                f"Corpus  {corpus}   |   Index  {index_dir}")
        for planner, writer in configs:
            router = agent.make_llm(key, 0, model=planner)
            model = agent.make_llm(key, model=writer)
            checker = model if planner == writer else agent.make_llm(key, model=planner)
            rows = {mode: [] for mode in (("baseline", "agent") if paired else ("agent",))}
            print(f"Planner {planner} | Writer {writer}")
            section(stream, "MODELS", f"Router and Decide  {planner}   |   Answer  {writer}")
            for case in cases:
                record = capture(case, passages, index, corpus, router, model,
                                 checker=checker, paired=paired)
                grades = {g["mode"]: g for g in grade([record], judge)}
                expected = {PurePosixPath(s).stem for s in case["sources"]}
                for mode, samples in rows.items():
                    path = record["paths"].get(mode, {})
                    review = grades.get(mode, {})
                    row = {k: review[k] if isinstance(review.get(k), str) else "error"
                           for k in ("strict", "lenient")}
                    if record["status"] == "manual_review" or case.get("manual_review"):
                        row = dict(strict="skipped", lenient="skipped")
                    row["id"] = case["id"]
                    if "answer" in path:
                        phases = (record["shared"], path["metrics"])
                        if paired:
                            row["seconds"] = sum(p["wall_ms"] for p in phases) / 1000
                            row["chat_calls"] = sum(p["chat_calls"] for p in phases)
                        else:
                            row.update(measure(planner, writer, *phases))
                        hits = path["hits"]
                        matches = sum(PurePosixPath(k.split("#")[0]).stem in expected for k, _ in hits)
                        row.update(source_matches=matches, passages=len(hits),
                                   follow_up_searches=len(path.get("follow_up", [])))
                    if review and not paired:
                        review["judge_usage"] = measure(MINI, MINI, review["metrics"])
                    samples.append(row)
                record["grades"] = grades
                record["scores"] = {mode: samples[-1] for mode, samples in rows.items()}
                log_case(stream, record, comparison=not paired)
            if paired:
                summary = evaluation_summary(rows)
            else:
                samples = rows["agent"]
                summary = summary_text("agent", summarize(samples)) + "\n" + comparison_summary(samples)
            section(stream, "SUMMARY", summary)
            print(summary)
    print(f"Full results: {output}")
