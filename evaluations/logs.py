"""Readable evaluation logs shared by evaluate and compare."""
from datetime import datetime, timezone
from textwrap import fill


def section(stream, heading, text):
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{timestamp}] {heading}\n{text}\n{'-' * 76}\n", file=stream, flush=True)


def money(value):
    return "unknown" if value is None else f"${value:.6f}"


def usage(metrics):
    inputs, outputs = metrics["input_tokens"], metrics["output_tokens"]
    return (f"Tokens in/out  {inputs if inputs is not None else 'unknown'} / "
            f"{outputs if outputs is not None else 'unknown'}   |   "
            f"Reported  {money(metrics['reported_usd'])}   |   "
            f"Estimated  {money(metrics['estimated_usd'])}")


def case_text(record):
    case = record["case"]
    lines = [case["question"], "", f"Router   {record.get('route', 'unavailable')}"]
    for query in record.get("queries", [])[1:]:
        lines.append(f"  - {query}")
    initial = [label for label, _ in record.get("initial_hits", [])]
    lines.append("Initial passages   " + ", ".join(initial))
    if record.get("error"):
        lines.append(f"Lookup failed   {record['error']}")
    if record.get("answer"):
        lines.append(record["answer"])

    for mode, score in record["scores"].items():
        path = record["paths"].get(mode, {})
        review = record["grades"].get(mode, {})
        lines.extend(["", f"{mode.upper()}   |   Strict {score['strict'].upper()}   |   "
                          f"Lenient {score['lenient'].upper()}"])
        if "answer" not in path:
            lines.append(path.get("error", record["status"]))
            continue
        lines.extend(["", path["answer"], "",
                      f"{score['seconds']:.2f} s   |   Source matches {score['source_matches']}/{score['passages']}"
                      f"   |   Chat calls {score['chat_calls']}   |   Follow-ups {score['follow_up_searches']}",
                      usage(score)])
        decision = path.get("decision", {})
        for gap in decision.get("missing_facts", []):
            lines.append(f"  Missing initially   {gap}")
        for event in path["metrics"]["events"]:
            if event["kind"] == "search":
                lines.append(f"  Search in {event.get('article', 'linked articles')}   {event['query']}")
                lines.append("    Found   " + (", ".join(event["hits"]) or "No passages"))
        for rubric in ("strict", "lenient"):
            verdict = review.get(rubric)
            if isinstance(verdict, dict):
                lines.append(f"  {rubric.title()} grading error   {verdict['error']}")
            details = review.get("dimensions", {}).get(rubric)
            if details:
                n = details["required"]
                lines.append(f"  {rubric.title()}   Covered {details['completeness']}/{n}"
                             f"   Accurate {details['accuracy']}/{n}   Supported {details['citation_support']}/{n}")
                for fact in details["facts"]:
                    issues = [key for key in ("covered", "accurate", "supported") if not fact[key]]
                    if issues:
                        lines.append(f"    Missing checks ({', '.join(issues)})   {fact['target']}")
        if review:
            lines.append("Judge only   " + usage(review["judge_usage"]))

    lines.extend(["", "Generation total (shared lookup counted once)", usage(record["generation_usage"])])
    if record["passages"]:
        lines.extend(["", "EVIDENCE"])
        for label, text in record["passages"].items():
            lines.extend(["", f"[{label}]", fill(text, width=96)])
    return "\n".join(lines)


def summary_text(mode, summary):
    seconds = summary["mean_seconds"]
    average = "unknown" if seconds is None else f"{seconds:.2f} s"
    lines = [f"{mode.upper()}   {summary['completed']}/{summary['cases']} answers   |   Mean time {average}"]
    for rubric in ("strict", "lenient"):
        counts = summary[rubric]
        lines.append(f"  {rubric.title():<8} {counts['pass']} passed   {counts['fail']} failed   "
                     f"{counts['error']} errors   {counts['skipped']} skipped")
    return "\n".join([*lines, usage(summary)])
