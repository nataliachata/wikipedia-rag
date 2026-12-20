import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from evaluations.runner import capture
from evaluations.report import report, combined, inspect_answer
from evaluations.grading import grade
from evaluations.trace import Trace
from rag_app.indexing import iter_passages
from rank_bm25 import BM25Okapi
from rag_app.retrieval import tokenize


class Script:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.requests = []

    def invoke(self, messages):
        self.requests.append(messages)
        return SimpleNamespace(content=next(self.outputs), usage_metadata=dict(input_tokens=10, output_tokens=3))


class Audit(unittest.TestCase):
    def setUp(self):
        self.case = json.loads(Path("evaluations/cases/audit.json").read_text())[0]
        self.corpus = Path("sample_corpus")
        self.docs = dict(iter_passages(self.corpus))
        self.labels = list(self.docs)
        self.index = [self.labels, BM25Okapi([tokenize(x) for x in self.docs.values()]),
                      self, SimpleNamespace(embed_query=lambda q: [1.0])]

    def query(self, **kwargs):
        labels = kwargs.get("where", {}).get("source", {}).get("$in", self.labels)
        return {"ids":[labels], "distances":[list(range(len(labels)))]}

    def run_case(self, decision, route="single", queries=None):
        router = Script(json.dumps({"type": route, "queries":queries or []}))
        model = Script("Greta Gerwig [Barbie.html#1]", decision, "Greta Gerwig [Barbie.html#1]")
        return capture(self.case, self.docs, self.index, self.corpus, router, model)

    def test_paired(self):
        r = self.run_case('{"checks":[],"searches":[{"query":"cast","article_title":"Barbie"}]}',
                          "multi_part", ["film", "director"])
        self.assertEqual(r["status"], "complete", r)
        self.assertEqual(r["shared"]["embedding_calls"], 3)
        a = r["paths"]["agent"]
        self.assertEqual(combined(r["shared"], a["metrics"])["chat_calls"], 3)
        self.assertEqual(a["metrics"]["embedding_calls"], 1)
        with tempfile.TemporaryDirectory() as d:
            report(Path(d), [json.loads(json.dumps(r))])
            review = json.loads((Path(d)/"review.json").read_text())
            self.assertIn("Barbie.html#1", review[1]["cited"])
            self.assertIsNone(review[1]["facts"][0]["supported"])
        judge = Script("pass","fail","pass","pass")
        scores = list(grade([r], judge))
        self.assertEqual(scores[0]["strict"], "pass")
        self.assertEqual(scores[0]["lenient"], "fail")
        self.assertEqual(len(judge.requests), 4)
        self.assertEqual(*[json.loads(m[1][1])["submitted_answer"] for m in judge.requests[:2]])

    def test_invalid(self):
        a = self.run_case("invalid")["paths"]["agent"]
        self.assertEqual(a["decision"]["reason"], "invalid_decision")
        self.assertEqual(a["follow_up"], [(self.case["question"], None)])

    def test_quote(self):
        r = self.run_case('{"checks":[{"target_id":1,"quotes":["Greta   Gerwig", "directed by"]}],"searches":[]}')
        self.assertEqual(r["paths"]["agent"]["decision"]["reason"], "quotes_found")

    def test_omitted_target_without_proposal(self):
        r = self.run_case('{"checks":[{"target_id":1,"quotes":["Greta Gerwig"]}]}',
                          "multi_part", ["director", "birthplace"])
        a = r["paths"]["agent"]
        self.assertEqual(a["follow_up"], [("birthplace", None)])
        self.assertEqual(a["decision"]["missing_facts"], ["birthplace"])
        self.assertEqual([e["query"] for e in a["metrics"]["events"]
                          if e["stage"] == "linked"], ["birthplace"])

    def test_inventory_before_setup(self):
        from rag_app.__main__ import main
        from rag_app.scope import COVERAGE_REPLY, is_inventory_request
        cases = json.loads(Path("evaluations/cases/audit.json").read_text())
        case = next(c for c in cases if c["id"] == "coverage")
        with (patch("sys.argv", ["rag_app", "ask", case["question"]]),
              patch("rag_app.agent.check_api_key") as key,
              patch("builtins.print") as output):
            main()
            key.assert_not_called()
            output.assert_called_with(COVERAGE_REPLY)
        record = capture(case, {}, None, self.corpus, None, None)
        self.assertEqual(record["answer"], COVERAGE_REPLY)
        self.assertEqual(record["shared"]["events"], [])
        self.assertEqual(record["queries"], [])
        self.assertTrue(is_inventory_request("List all articles in the corpus."))
        self.assertFalse(is_inventory_request("How many actors played Ken in Barbie?"))
        self.assertFalse(is_inventory_request("How many articles are in the collection of a museum?"))

    def test_coverage(self):
        r = self.run_case("", "corpus_coverage")
        self.assertEqual(r["status"], "manual_review")
        self.assertEqual(r["shared"]["embedding_calls"], 1)
        self.assertFalse(r["paths"])

    def test_wrong_citation(self):
        result = inspect_answer(self.case, {"hits":[],"answer":"[Barbie.html#1]"}, self.docs)
        self.assertEqual(result["unmatched"], ["Barbie.html#1"])

    def test_missing_usage(self):
        trace = Trace()
        trace.wrap("answer", lambda: None, "chat")()
        self.assertIsNone(trace.finish()["input_tokens"])

    def test_failure(self):
        with patch.object(self, "query", side_effect=ValueError("private")):
            r = self.run_case("")
        self.assertEqual(r["status"], "error")
        self.assertNotIn("private", json.dumps(r))

    def test_probes(self):
        from evaluations.probes import probes
        rows = probes()["results"]
        self.assertEqual(rows[0]["accepted_searches"], [("Where was Ryan Gosling born?", "Ryan Gosling")])
        self.assertEqual(len(rows[2]["accepted_searches"]), 2)
        self.assertEqual(len(rows[1]["accepted_searches"]), 1)
        self.assertEqual(len(rows[3]["search_calls"]), 3)

    def test_linked_fallback(self):
        r = self.run_case('{"checks":[],"searches":[{"query":"unknown","article_title":"Absent"}]}')
        events = r["paths"]["agent"]["metrics"]["events"]
        self.assertIn("linked", [e["stage"] for e in events])
