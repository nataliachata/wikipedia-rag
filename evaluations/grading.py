"""Regrade frozen answers without repeating retrieval or generation."""
from hashlib import sha256
from rag_app.evaluation import judge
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
            trace = Trace()
            for name in ("strict", "lenient"):
                try:
                    item[name] = judge(trace.model(name, model), case, answer, strict=name=="strict")
                except Exception as error:
                    item[name] = {"error": type(error).__name__}
            item["metrics"] = trace.finish()
            yield item
