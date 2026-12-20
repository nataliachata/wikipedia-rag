"""Index local HTML and ask questions from the command line."""

import argparse
import logging
from pathlib import Path

from .indexing import build_index
from .scope import COVERAGE_REPLY, is_inventory_request


def ask(args, api_key):
    from .agent import answer, build_agent_graph, initial_lookup, make_llm
    from .retrieval import (
        build_article_search, build_evidence, build_linked_search, load_index, retrieve,
    )

    passages, *retriever = load_index(args.index, api_key)

    def search(query):
        return retrieve(query, *retriever)

    router = make_llm(api_key, temperature=0)
    llm = make_llm(api_key)
    route, queries, hits = initial_lookup(router, args.question, search, search(args.question))
    print(f"Route: {route}")
    if route == "corpus_coverage":
        print(COVERAGE_REPLY)
        return
    if args.baseline:
        print(answer(llm, args.question, build_evidence(hits, passages)))
    else:
        graph = build_agent_graph(
            llm, passages, build_article_search(*retriever),
            build_linked_search(*retriever, html_dir=args.corpus),
        )
        result = graph.invoke({"question": args.question, "executed": queries, "hits": hits})
        print(result["response"])
        hits = result["hits"]
    if args.evidence:
        print(f"\n{build_evidence(hits, passages)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="Embed local HTML and build a Chroma index")
    question = commands.add_parser("ask", help="Answer using passages from the index")
    for command in (index, question):
        command.add_argument("--corpus", type=Path, default=Path("data/Wikipedia"))
        command.add_argument("--index", type=Path, default=Path(".chroma/wikipedia"))
    question.add_argument("question")
    question.add_argument("--baseline", action="store_true", help="Use initial retrieval only")
    question.add_argument("--evidence", action="store_true", help="Print the passages sent to the model")
    question.add_argument("--trace", action="store_true", help="Show routing and search decisions")
    args = parser.parse_args()
    if getattr(args, "trace", False):
        logging.getLogger("rag_app.agent").setLevel(logging.DEBUG)
        logging.getLogger("rag_app.agent").addHandler(logging.StreamHandler())
    if args.command == "ask" and not args.question.strip():
        parser.error("Enter a question.")

    if args.command == "ask" and is_inventory_request(args.question):
        print("Route: corpus_coverage")
        print(COVERAGE_REPLY)
        return

    from .agent import check_api_key

    try:
        key = check_api_key()
        if args.command == "index":
            print(f"Indexed {build_index(args.corpus, args.index, key)} passages at {args.index}")
        else:
            ask(args, key)
    except (RuntimeError, OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
