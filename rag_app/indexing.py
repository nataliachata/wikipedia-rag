"""Build a local passage index from HTML articles."""

from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from .retrieval import make_embeddings, tokenize


def clean_article_html(html: bytes) -> tuple[str, list[str]]:
    """Return article text and visible categories without changing the source file."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")

    # Save visible categories once, in page order, before removing the category box.
    # Hidden maintenance tags stay out of both the text and the metadata.
    categories = list(dict.fromkeys(
        name for link in soup.select("#mw-normal-catlinks li a")
        if (name := link.get_text(" ", strip=True))
    ))

    article = soup.select_one(".mw-parser-output, article, main") or soup.body or soup
    remove = (
        # Page controls, scripts, styles, navigation menus and print footers.
        "script, style, nav, footer, .mw-editsection, .mw-indicators, .printfooter",
        # Wikipedia's language picker can fill much of the first passage.
        "#p-lang-btn, #p-lang",
        # Remove inline markers like [1] and [a]. Keep the reference lists
        # and explanatory footnotes because they can contain additional facts.
        "sup.reference",
        # Category names belong in passage metadata, outside the embedding text.
        "#catlinks, #mw-normal-catlinks, #mw-hidden-catlinks",
    )
    for element in article.select(", ".join(remove)):
        element.decompose()

    # Keep headings, tables, infoboxes, captions and related-topic boxes.
    return article.get_text(" ", strip=True), categories


def iter_passages(corpus, *, article_path=None):
    """Yield the passage ID, embedding text and visible article categories."""
    paths = [article_path] if article_path else sorted(corpus.rglob("*.html"))
    for path in paths:
        text, categories = clean_article_html(path.read_bytes())
        words = text.split()
        for number, start in enumerate(range(0, len(words), 190), start=1):
            chunk = " ".join(words[start:start + 230])
            if tokenize(chunk):
                yield f"{path.relative_to(corpus).as_posix()}#{number}", chunk, categories
            if start + 230 >= len(words):
                break


def build_index(corpus, destination, api_key):
    import chromadb

    if destination.exists():
        raise RuntimeError(f"{destination} already exists. Choose a new --index path.")
    passages = iter_passages(corpus)
    batch = list(islice(passages, 64))
    if not batch:
        raise RuntimeError(f"No indexable HTML text found in {corpus}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    embeddings = make_embeddings(api_key)
    total = 0
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "index"
        client = chromadb.PersistentClient(path=str(staging))
        collection = client.create_collection("wiki-articles", embedding_function=None)
        while batch:
            labels, documents, categories = map(list, zip(*batch))
            collection.add(
                ids=labels,
                documents=documents,
                embeddings=embeddings.embed_documents(documents),
                metadatas=[
                    {"source": label, "categories": names} if names else {"source": label}
                    for label, names in zip(labels, categories)
                ],
            )
            total += len(batch)
            batch = list(islice(passages, 64))
        staging.rename(destination)
    return total


if __name__ == "__main__":
    import argparse
    from .agent import check_api_key

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/Wikipedia"))
    parser.add_argument("--index", type=Path, default=Path(".chroma/wikipedia"))
    args = parser.parse_args()
    try:
        count = build_index(args.corpus, args.index, check_api_key())
        print(f"Indexed {count} passages at {args.index}")
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
