"""Build a local passage index from HTML articles."""

from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from .retrieval import make_embeddings, tokenize


def iter_passages(corpus):
    from bs4 import BeautifulSoup

    for path in sorted(corpus.rglob("*.html")):
        soup = BeautifulSoup(path.read_bytes(), "html.parser")
        article = soup.select_one(".mw-parser-output, article, main") or soup.body or soup
        for element in article.select("script, style, nav, footer, .mw-editsection"):
            element.decompose()
        words = article.get_text(" ", strip=True).split()
        for number, start in enumerate(range(0, len(words), 190), start=1):
            chunk = " ".join(words[start:start + 230])
            if tokenize(chunk):
                yield f"{path.relative_to(corpus).as_posix()}#{number}", chunk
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
            labels, documents = map(list, zip(*batch))
            collection.add(
                ids=labels,
                documents=documents,
                embeddings=embeddings.embed_documents(documents),
                metadatas=[{"source": label} for label in labels],
            )
            total += len(batch)
            batch = list(islice(passages, 64))
        staging.rename(destination)
    return total
