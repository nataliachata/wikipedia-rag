"""Offline review. A citation ID match alone cannot establish support."""
import json
import re
from pathlib import PurePosixPath


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, default=float)


def combined(shared, branch):
    return {key: None if None in (shared[key], branch[key]) else shared[key]+branch[key]
            for key in ("wall_ms", "chat_calls", "embedding_calls", "input_tokens", "output_tokens")}


def inspect_answer(case, path, passages):
    labels = {label for label, _ in path["hits"]}
    expected = {PurePosixPath(x).stem for x in case["sources"]}
    actual = {PurePosixPath(x.split("#")[0]).stem for x in labels}
    refs = [ref.strip() for group in re.findall(r"\[([^\]]+)\]", path["answer"])
            for ref in group.split(",")]
    return dict(source_recall=len(expected & actual)/len(expected) if expected else None,
                cited={ref: passages[ref] for ref in refs if ref in labels},
                unmatched=sorted(set(refs)-labels),
                accepted_values=case.get("accepted_values", {}),
                optional_facts=case.get("optional_facts", []),
                facts=[dict(target=f, covered=None, accurate=None, passage_id=None, quote=None, supported=None, notes="")
                       for f in case["key_facts"]])


def report(folder, records):
    rows, review = [], []
    lines = ["# Checkpoint 6.1 | Evidence review", "",
             "Shared retrieval is included in each path. Do not sum the paths for billing.",
             "Token counts cover chat only. Missing usage is shown as None.", "",
             "| Case | Path | Status | ms | Chat | Embed | Input | Output | Recall |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    details = []
    for r in records:
        case = r["case"]
        for mode, path in (r["paths"] or {"shared": r}).items():
            metrics = r["shared"] if mode == "shared" else combined(r["shared"], path["metrics"])
            status = path.get("error", "ok" if mode != "shared" else r["status"])
            audit = inspect_answer(case, path, r["passages"]) if "hits" in path else {}
            recall = audit.get("source_recall")
            row = dict(id=case["id"], mode=mode, status=status, **metrics, recall=recall)
            row.pop("events", None)
            rows.append(row)
            lines.append("| " + " | ".join(map(str, row.values())) + " |")
            answer = path.get("answer", "(no answer)")
            review.append(dict(case=case["id"], mode=mode, question=case["question"],
                               answer=answer, expected=case["grading_notes"], **audit,
                               observed_failure=None, risk_class=None, likely_cause=None,
                               cause_class=None, evidence_notes=""))
            details.extend(["", f"## {case['id']} / {mode}", case["question"], "",
                            answer, "", "Review criterion — "+case["grading_notes"], ""])
            for label, quote in audit.get("cited", {}).items():
                details.append(f"- **{label}** {quote}")
            if audit.get("unmatched"):
                details.append("Unmatched references — "+str(audit["unmatched"]))
            if audit and not audit["cited"]:
                details.append("No matching citations. Review whether abstention was appropriate.")
    write(folder/"summary.json", rows)
    write(folder/"review.json", review)
    (folder/"report.md").write_text("\n".join(lines+details), encoding="utf-8")
