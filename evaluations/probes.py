"""Controlled component tests. No provider, index or paid calls."""
import json
from pathlib import Path
from types import SimpleNamespace
from rag_app.agent import decide, initial_lookup
from rag_app.indexing import iter_passages


class FixedReply:
    def __init__(self, content):
        self.content = content

    def invoke(self, messages):
        return SimpleNamespace(content=self.content)


def probes():
    docs = dict(iter_passages(Path("sample_corpus")))
    label = "Barbie.html#1"
    question = "Who directed Barbie and where was Ryan Gosling born?"
    checks = [{"target_id": 1, "quotes": ["directed by Greta Gerwig"], "missing_facts": []}]
    proposal = [{"query":"Where was Ryan Gosling born?", "article_title":"Ryan Gosling"}]
    rows = []
    targets = [question, "Who directed Barbie?", "Where was Ryan Gosling born?"]
    for name, raw in [
        ("omitted_detail", json.dumps(dict(checks=checks, searches=proposal))),
        ("explicit_gap", json.dumps(dict(checks=checks+[dict(target_id=2, quotes=[], missing_facts=["Birthplace"])], searches=proposal))),
        ("malformed", "invalid JSON")
    ]:
        observation = {}
        searches = decide(FixedReply(raw), question, [(label,1.0)], docs, targets, observation.update)
        rows.append(dict(probe=name, question=question, executed=targets, evidence=docs[label], scripted_reply=raw,
                         reason=observation["reason"], accepted_searches=searches))
    calls = []
    def search(query):
        calls.append(query)
        return [(query, 1.0)]
    for route, queries in [("multi_part", ["director", "birthplace"]), ("corpus_coverage", [])]:
        calls.clear()
        q = question if queries else "How many articles are in this collection?"
        plan = json.dumps(dict(type=route, queries=queries))
        _, _, hits = initial_lookup(FixedReply(plan), q, search, search(q))
        rows.append(dict(probe=route, question=q, scripted_reply=plan, search_calls=list(calls),
                         returned_labels=[x for x, _ in hits]))
    return dict(kind="controlled offline probes with scripted model replies and search stubs", results=rows)


if __name__ == "__main__":
    print(json.dumps(probes(), indent=2))
