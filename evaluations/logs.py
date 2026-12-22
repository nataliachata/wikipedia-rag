"""Readable evaluation logs shared by evaluate and compare."""
import json
from datetime import datetime, timezone
from rag_app.retrieval import TOP_K, build_evidence

MODE_NAMES = {"baseline": f"routed_k{TOP_K}", "agent": f"agentic_k{TOP_K}"}


def section(stream, heading, text):
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{timestamp}] {heading}\n{text}\n{'-' * 76}\n", file=stream, flush=True)


def money(value):
    return "unknown" if value is None else f"${value:.6f}"


def usage_table(calls):
    """Group the same chat calls by role and by model."""
    lines = ["Role or model              Calls    Input   Output   Cached     Reported    Estimated"]
    for key in ("stage", "model"):
        for name in dict.fromkeys(call[key] for call in calls):
            group = [call for call in calls if call[key] == name]
            fields = []
            for field in ("input_tokens", "output_tokens", "cached_tokens", "reported_usd", "estimated_usd"):
                values = [call.get(field) for call in group]
                value = None if None in values else sum(values)
                fields.append(money(value) if field.endswith("usd") else str(value if value is not None else "unknown"))
            lines.append(f"{name:<26} {len(group):>5} {fields[0]:>8} {fields[1]:>8} {fields[2]:>8} "
                         f"{fields[3]:>12} {fields[4]:>12}")
    lines.append("Role and model rows describe the same calls. Cached tokens are part of input.")
    return "\n".join(lines)


def log_events(stream, trace, stage, heading):
    for event in trace.get("events", []):
        if event["stage"] == stage:
            section(stream, heading, event.get("reply", event.get("error", "No reply")))


def log_hits(stream, events, heading):
    lines = []
    for event in events:
        if event["kind"] != "search":
            continue
        scope = event.get("article", event["stage"])
        lines.append(f"{scope} | {event.get('query', 'Search failed')}")
        if event.get("hits"):
            for label, score in zip(event["hits"], event["scores"]):
                lines.append(f"  [{label}] score={score:.4f}")
        else:
            lines.append("  " + event.get("error", "No hits"))
    if lines:
        section(stream, heading, "\n".join(lines))


def log_decision(stream, path):
    trace = path.get("metrics", {})
    log_events(stream, trace, "check", "EVIDENCE CHECK RAW RESPONSE")
    decision = path.get("decision", {})
    lines = [f"Reason: {decision.get('reason', 'unavailable')}"]
    for gap in decision.get("missing_facts", []):
        lines.append(f"Missing: {gap}")
    if path.get("expanded_hits"):
        lines.append("Rechecked unused passages  " + ", ".join(k for k, _ in path["expanded_hits"]))
    for query, title in path.get("follow_up", []):
        if path.get("expanded_hits"):
            title = "local corpus"
        lines.append(f"Search: {title or 'linked articles'} | {query}")
    section(stream, "AGENT DECISION", "\n".join(lines))
    log_hits(stream, trace.get("events", []), "FOLLOW-UP HITS")


def log_case(stream, record, comparison):
    label = f"Q{record['case']['id']}"
    section(stream, label, record["case"]["question"])
    if not comparison:
        shared = record["shared"]
        searches = [e for e in shared["events"] if e["kind"] == "search"]
        log_hits(stream, searches[:1], "INITIAL HITS")
        log_events(stream, shared, "route", "ROUTER RAW RESPONSE")
        log_hits(stream, searches[1:], "SUBQUERY HITS")
    queries = record.get("queries", [])
    section(stream, f"{label} ROUTE", "Type: " + record.get("route", "unavailable") + "\nQueries:\n" +
            "\n".join(f"  - {query}" for query in queries))
    for mode, score in record["scores"].items():
        path = record["paths"].get(mode, {})
        review = record["grades"].get(mode, {})
        heading = f"{label} {mode.upper()}"
        if not comparison:
            heading = f"{label} {MODE_NAMES[mode]}"
            if mode == "agent" and path:
                log_decision(stream, path)
        if "answer" not in path:
            message = path.get("error") or record.get("error") or record.get("answer") or record["status"]
            section(stream, heading, message)
            print(heading, message, flush=True)
            continue
        result = (f"Strict {score['strict'].upper()} | Lenient {score['lenient'].upper()} | "
                  f"Source matches {score['source_matches']}/{score['passages']} | "
                  f"Generation {score['seconds']:.2f}s | Chat calls {score['chat_calls']}")
        if mode == "agent":
            result += f" | Follow-ups {score['follow_up_searches']}"
        print(heading, result, flush=True)
        lines = [result, "", path["answer"], ""]
        if comparison:
            decision = path.get("decision", {})
            for gap in decision.get("missing_facts", []):
                lines.append(f"  Missing initially   {gap}")
            for event in path["metrics"]["events"]:
                if event["kind"] == "search":
                    lines.append(f"  Search in {event.get('article', 'linked articles')}   {event['query']}")
                    lines.append("    Found   " + (", ".join(event["hits"]) or "No passages"))
        if isinstance(review.get("lenient"), dict):
            lines.append(f"  Grading error   {review['lenient']['error']}")
        details = review.get("dimensions")
        if details:
            n = details["required"]
            reason = details["verdict_reason"] or "No explanation provided"
            lines.append(f"  Judge {details['judge_verdict'].upper()}  |  {reason}")
            if details["judge_verdict"] == "pass" and score["lenient"] == "fail":
                lines.append("  Python rejected the pass because coverage, accuracy or citation checks failed.")
            if score["lenient"] == "pass" and score["strict"] == "fail":
                lines.append("  Strict requires every fact to be covered.")
            lines.append(f"  Shared fact checks   Covered {details['completeness']}/{n}"
                         f"   Accurate {details['accuracy']}/{n}   Supported {details['citation_support']}/{n}")
            for fact in details["facts"]:
                issues = [key for key in ("covered", "accurate", "supported") if not fact[key]]
                ids = ", ".join(fact["passage_ids"]) or "none"
                lines.append(f"    Fact {fact['fact_id']}  {fact['target']}  |  Passage IDs  {ids}")
                if fact["invalid_ids"]:
                    lines.append(f"      Invalid IDs  {', '.join(fact['invalid_ids'])}")
                if issues:
                    lines.append(f"      Missing checks ({', '.join(issues)})")
                lines.append(f"      Judge  |  {fact['reason'].strip() or 'No explanation provided'}")
        if comparison:
            lines.extend([f"Embedding calls   {score['embedding_calls']}",
                          usage_table(score["calls"])])
            if review:
                lines.extend(["Judge only", usage_table(review["judge_usage"]["calls"])])
        else:
            lines.extend(["", "EVIDENCE", build_evidence(path["hits"], record["passages"])])
        section(stream, heading, "\n".join(lines))


def evaluation_summary(rows):
    totals = {}
    for mode, samples in rows.items():
        counts = {name: sum(row[name] == "pass" for row in samples)
                  for name in ("lenient", "strict")}
        counts["graded"] = sum(all(row[name] in ("pass", "fail") for name in ("strict", "lenient"))
                               for row in samples)
        if counts["graded"] != len(samples):
            for name in ("strict", "lenient"):
                counts[name + "_graded"] = sum(row[name] in ("pass", "fail") for row in samples)
            counts["skipped"] = sum(row["strict"] == "skipped" for row in samples)
            counts["errors"] = len(samples) - counts["graded"] - counts["skipped"]
        totals[MODE_NAMES[mode]] = counts
    return json.dumps(totals, indent=2)


def summary_text(mode, summary):
    seconds = summary["mean_seconds"]
    average = "unknown" if seconds is None else f"{seconds:.2f} s"
    lines = [f"{mode.upper()}   {summary['completed']}/{summary['cases']} answers   |   Mean time {average}"]
    for rubric in ("strict", "lenient"):
        counts = summary[rubric]
        lines.append(f"  {rubric.title():<8} {counts['pass']} passed   {counts['fail']} failed   "
                     f"{counts['error']} errors   {counts['skipped']} skipped")
    return "\n".join(lines)


def comparison_summary(rows):
    lines = ["Case       Seconds  Chats  Embeds    Est. USD   Strict / Lenient"]
    calls = []
    for row in rows:
        seconds = f"{row['seconds']:.3f}" if "seconds" in row else "unknown"
        lines.append(f"Q{row['id']!s:<9} {seconds:>7} {row.get('chat_calls', '-'):>6} "
                     f"{row.get('embedding_calls', '-'):>7} {money(row.get('estimated_usd')):>11}   "
                     f"{row['strict']} / {row['lenient']}")
        calls.extend(row.get("calls", []))
    lines.append(usage_table(calls))
    for field, name in (("reported_usd", "Reported"), ("estimated_usd", "Estimated")):
        values = [row.get(field) for row in rows]
        lines.append(f"{name} chat total   {money(None if None in values else sum(values))}")
    if any("seconds" not in row for row in rows):
        lines.append("Partial run. Failed calls may have unreported charges.")
    return "\n".join(lines)
