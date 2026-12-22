"""Regrade frozen answers without repeating retrieval or generation."""
from hashlib import sha256
from rag_app.evaluation import FactIdError, judge
from .trace import Trace


def grade(records, model):
    for record in records:
        case = record["case"]
        for mode, path in record["paths"].items():
            if "answer" not in path or case.get("manual_review"):
                continue
            answer = path["answer"]
            item = dict(id=case["id"], mode=mode, answer_sha256=sha256(answer.encode()).hexdigest(),
                        model=getattr(model, "model_name", "test"))
            passages = record.get("passages", {})
            evidence = {k: passages[k] for k, _ in path.get("hits", []) if k in passages}
            trace = Trace()
            try:
                item.update(judge(trace.model("judge", model), case, answer, passages=evidence))
            except Exception as error:
                message = type(error).__name__
                if isinstance(error, FactIdError):
                    message = f"{message}  {error}"
                item["strict"] = item["lenient"] = {"error": message}
            item["metrics"] = trace.finish()
            yield item
