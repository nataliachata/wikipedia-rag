"""Answer a question or run the local evaluation suite."""
import argparse
from pathlib import Path

CORPUS = Path("data/Wikipedia")
INDEX = Path(".chroma/wikipedia")


def ask(question, key):
    from . import agent, retrieval

    passages, *index = retrieval.load_index(INDEX, key)

    def search(query):
        return retrieval.retrieve(query, *index)

    router = agent.make_llm(key, temperature=0)
    reserve = []
    route, queries, hits, origins = agent.initial_lookup(
        router, question, search, search(question), reserve=reserve,
    )
    if route == "corpus_coverage":
        return agent.COVERAGE_REPLY

    graph = agent.build_agent_graph(
        agent.make_llm(key), passages, retrieval.build_article_search(*index),
        retrieval.build_linked_search(*index, html_dir=CORPUS), reserve=reserve, search=search,
    )
    return graph.invoke(dict(question=question, executed=queries, hits=hits, origins=origins))["response"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ask", help="Ask a question").add_argument("question")
    commands.add_parser("evaluate", help="Compare initial answers and follow-ups")
    commands.add_parser("compare", help="Compare four model configurations")
    args = parser.parse_args()
    if args.command == "ask" and not args.question.strip():
        parser.error("Enter a question.")
    from .agent import check_api_key
    try:
        if not CORPUS.is_dir():
            raise ValueError(f"Missing Wikipedia folder: {CORPUS}")
        key = check_api_key()
        if args.command == "ask":
            print(ask(args.question, key))
        else:
            from evaluations.suite import run
            run(args.command, key, CORPUS, INDEX)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
