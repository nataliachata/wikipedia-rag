"""Run paired comparisons with one shared lookup per question."""
from functools import wraps
from types import SimpleNamespace
from rag_app import agent, retrieval
from .trace import Trace


def tools(index, corpus, current, adaptive):
    # Each phase joins its worker threads before the next phase starts.
    def measured_call(stage, fn, kind="search"):
        @wraps(fn)
        def measured(*args):
            return current().wrap(stage, fn, kind)(*args)
        return measured

    *parts, embeddings = index
    measured = SimpleNamespace(embed_query=measured_call("embed", embeddings.embed_query, "embedding"))
    args = (*parts, measured)
    search = measured_call("retrieve", lambda q: retrieval.retrieve(q, *args, limit=None if adaptive else retrieval.TOP_K))
    article = measured_call("article", retrieval.build_article_search(*args))
    linked = measured_call("linked", retrieval.build_linked_search(*args, html_dir=corpus))
    return search, article, linked


def capture(case, passages, index, corpus, router, model, *, checker=None, paired=True, adaptive=False):
    record = {"case": case, "passages": {}, "paths": {}}
    reserve = []
    active = shared = Trace()
    try:
        q = case["question"]
        search, article, linked = tools(index, corpus, lambda: active, adaptive)
        route, queries, hits = agent.initial_lookup(
            shared.model("route", router), q, search, search(q),
            reserve=reserve if adaptive else None,
        )
        if adaptive:
            record["reserve"] = reserve
        record.update(route=route, queries=queries, initial_hits=hits)
        if route == "corpus_coverage":
            record["status"] = "manual_review"
            record["answer"] = agent.COVERAGE_REPLY
            return record
    except Exception as error:
        record.update(status="error", error=type(error).__name__)
        return record
    finally:
        record["shared"] = shared.finish()

    modes = ("baseline", "agent") if paired else ("agent",)
    for mode in modes:
        path = record["paths"][mode] = {"decision": {}}
        active = trace = Trace()
        try:
            writer = trace.model("answer", model)
            if mode == "baseline":
                final = hits
                response = agent.answer(writer, q, retrieval.build_evidence(hits, passages))
            else:
                def observe(**decision):
                    path["decision"] = decision
                    if adaptive:
                        path.setdefault("checks", []).append(decision)

                graph = agent.build_agent_graph(writer, passages, article, linked,
                    checker=trace.model("check", checker or model), observe=observe, reserve=reserve)
                result = graph.invoke(dict(question=q, hits=hits, executed=queries))
                response, final = result["response"], result["hits"]
                if adaptive:
                    path["expanded_hits"] = reserve[:retrieval.TOP_K] if len(path["checks"]) > 1 else []
                path["follow_up"] = result.get("searches", [])
            if not response.strip():
                raise ValueError("Empty answer")
            path.update(answer=response, hits=final)
            record["passages"].update({label: passages[label] for label, _ in final})
        except Exception as error:
            path["error"] = type(error).__name__
        finally:
            path["metrics"] = trace.finish()
    record["status"] = "partial" if any("error" in p for p in record["paths"].values()) else "complete"
    return record
