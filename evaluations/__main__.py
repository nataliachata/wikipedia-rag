"""Checkpoint 6.1 audit CLI."""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
from .report import report, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Paid paired run against an existing index")
    run.add_argument("--adaptive", action="store_true", help="Recheck cached hits in the agent branch")
    run.add_argument("--cases", type=Path, required=True, help="Case file matching the selected corpus")
    run.add_argument("--corpus", type=Path, default=Path("data/Wikipedia"))
    run.add_argument("--index", type=Path, default=Path(".chroma/wikipedia"))
    run.add_argument("--out", type=Path, required=True)
    grading = commands.add_parser("grade", help="Paid rubric comparison on saved answers")
    grading.add_argument("folder", type=Path)
    grading.add_argument("--cases", type=Path, help="Use revised rubrics for matching saved IDs and questions")
    grading.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from rag_app import agent, retrieval
    if args.command == "grade":
        from .grading import grade
        records = [json.loads(line) for line in (args.folder/"runs.jsonl").read_text(encoding="utf8").splitlines()]
        if args.cases:
            cases = json.loads(args.cases.read_text(encoding="utf8"))
            revised = {case["id"]: case for case in cases}
            if len(revised) != len(cases):
                parser.error("Duplicate case IDs")
            for record in records:
                original = record["case"]
                case = revised.get(original["id"])
                if not case or case["question"] != original["question"]:
                    parser.error(f"Missing or mismatched case {original['id']}")
                record["case"] = case
        model = agent.make_llm(agent.check_api_key(), temperature=0)
        with args.out.open("x", encoding="utf8") as stream:
            for item in grade(records, model):
                print(json.dumps(item), file=stream, flush=True)
        return
    from .runner import capture
    cases = json.loads(args.cases.read_text(encoding="utf8"))
    required = {"id", "question", "key_facts", "sources", "grading_notes"}
    if not cases or any(not required.issubset(c) for c in cases) or len({c["id"] for c in cases}) != len(cases):
        parser.error("Supply complete cases with unique IDs.")
    if not args.corpus.is_dir():
        parser.error("Missing corpus directory")
    key = agent.check_api_key()
    passages, *index = retrieval.load_index(args.index, key)
    router = agent.make_llm(key, temperature=0)
    model = agent.make_llm(key)
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out/"config.json", dict(started=datetime.now(timezone.utc).isoformat(),
          corpus=args.corpus.name, passages=len(passages), model=model.model_name,
          temperature=model.temperature, embedding=retrieval.EMBED_MODEL,
          adaptive=args.adaptive, top_k=retrieval.TOP_K, pool=retrieval.POOL, vector_weight=retrieval.VECTOR_WEIGHT))
    records = []
    with (args.out/"runs.jsonl").open("x", encoding="utf8") as stream:
        for case in cases:
            record = capture(case, passages, index, args.corpus, router, model, adaptive=args.adaptive)
            records.append(record)
            print(json.dumps(record, ensure_ascii=False, default=float), file=stream, flush=True)
            print(case["id"], record["status"])
    report(args.out, records)


if __name__ == "__main__":
    main()
