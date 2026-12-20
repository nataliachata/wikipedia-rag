"""Index local HTML and ask questions from the command line."""

import argparse
import logging
from pathlib import Path

from .indexing import build_index
from .scope import COVERAGE_REPLY, is_inventory_request


def ask(args, api_key):
    from .agent import answer, build_agent_graph, initial_lookup, make_llm
    from .retrieval import (
        TOP_K, build_article_search, build_evidence, build_linked_search, load_index, retrieve,
    )

    passages, *retriever = load_index(args.index, api_key)

    reserve = []

    def search(query):
        return retrieve(query, *retriever, limit=None if args.adaptive else TOP_K)

    router = make_llm(api_key, temperature=0)
    llm = make_llm(api_key)
    route, queries, hits = initial_lookup(
        router, args.question, search, search(args.question),
        reserve=reserve if args.adaptive else None,
    )
    print(f"Route: {route}")
    if route == "corpus_coverage":
        print(COVERAGE_REPLY)
        return
    if args.baseline:
        print(answer(llm, args.question, build_evidence(hits, passages)))
    else:
        graph = build_agent_graph(
            llm, passages, build_article_search(*retriever),
            build_linked_search(*retriever, html_dir=args.corpus), reserve=reserve,
        )
        result = graph.invoke({"question": args.question, "executed": queries, "hits": hits})
        print(result["response"])
        hits = result["hits"]
    if args.evidence:
        print(f"\n{build_evidence(hits, passages)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preview = commands.add_parser("preview", help="Print extracted chunks without embedding")
    preview.add_argument("html", type=Path)
    preview.add_argument("--limit", type=int, default=2, help="Maximum chunks to print")
    index = commands.add_parser("index", help="Embed local HTML and build a Chroma index")
    question = commands.add_parser("ask", help="Answer using passages from the index")
    check = commands.add_parser("check-embedding", help="Test a stored vector offline")
    check.add_argument("label", help="Passage ID, for example Poland#30")
    for command in (index, question):
        command.add_argument("--corpus", type=Path, default=Path("data/Wikipedia"))
    for command in (index, question, check):
        command.add_argument("--index", type=Path, default=Path(".chroma/wikipedia"))
    question.add_argument("question")
    mode = question.add_mutually_exclusive_group()
    mode.add_argument("--adaptive", action="store_true", help="Recheck up to five cached hits before searching again")
    mode.add_argument("--baseline", action="store_true", help="Use initial retrieval only")
    question.add_argument("--evidence", action="store_true", help="Print the passages sent to the model")
    question.add_argument("--trace", action="store_true", help="Show routing and search decisions")
    args = parser.parse_args()
    if args.command == "preview":
        from itertools import islice
        from .indexing import iter_passages

        if not args.html.is_file() or args.html.suffix.lower() != ".html":
            parser.error("Choose an existing HTML file.")
        if args.limit < 1:
            parser.error("--limit must be positive.")
        chunks = iter_passages(args.html.parent, article_path=args.html)
        for number, (label, text, categories) in enumerate(islice(chunks, args.limit)):
            if number == 0:
                print("Category metadata:", ", ".join(categories) or "(none)")
            print(f"[{label}] {len(text.split())} words\n{text}\n")
        return
    if getattr(args, "trace", False):
        for name in ("rag_app.agent", "rag_app.retrieval"):
            logger = logging.getLogger(name)
            logger.setLevel(logging.DEBUG)
            logger.addHandler(logging.StreamHandler())
    if args.command == "ask" and not args.question.strip():
        parser.error("Enter a question.")

    if args.command == "ask" and is_inventory_request(args.question):
        print("Route: corpus_coverage")
        print(COVERAGE_REPLY)
        return

    try:
        if args.command == "check-embedding":
            from .retrieval import check_embedding
            check_embedding(args.index, args.label)
            return
        from .agent import check_api_key
        key = check_api_key()
        if args.command == "index":
            print(f"Indexed {build_index(args.corpus, args.index, key)} passages at {args.index}")
        else:
            ask(args, key)
    except (RuntimeError, OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
