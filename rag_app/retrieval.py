"""Hybrid Wikipedia retrieval over a local Chroma index."""

import re
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
EMBED_MODEL = "openai/text-embedding-3-small"
TOP_K = 5
POOL = 10
VECTOR_WEIGHT = 0.70
BM25_WEIGHT = 0.30


STOPWORDS = set(
    "a an the and but or nor so yet for in on at to of by with from into onto upon "
    "about above below between through during before after under over around along "
    "across is are was were be been being have has had do does did i we you he she it "
    "they me us him her them my our your his its their this that these those as if up "
    "out not no".split()
)


def tokenize(text):
    tokens = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text.lower().replace("’", "'"))
    return [t for t in tokens if t not in STOPWORDS]


def normalize(scores, distance=False):
    if not scores:
        return {}
    low, high = min(scores.values()), max(scores.values())
    if low == high:
        return dict.fromkeys(scores, 1.0)
    return {
        label: ((high - value) if distance else (value - low)) / (high - low)
        for label, value in scores.items()
    }


def retrieve(query, labels, bm25, collection, embeddings, *, candidate_indices=None, limit=TOP_K):
    tokens = tokenize(query)
    if candidate_indices is None:
        keyword_scores = zip(labels, bm25.get_scores(tokens))
        vector_filter = {}
        candidate_count = len(labels)
    else:
        if not candidate_indices:
            return []
        candidates = [labels[i] for i in candidate_indices]
        keyword_scores = zip(candidates, bm25.get_batch_scores(tokens, candidate_indices))
        # The capstone stores article titles in source, newer indexes use chunk IDs.
        sources = sorted({label.rsplit("#", 1)[0] for label in candidates})
        vector_filter = {"where": {"source": {"$in": sources + candidates}}}
        candidate_count = len(candidates)

    top_scores = sorted(keyword_scores, key=lambda item: item[1], reverse=True)[:POOL]
    keyword = normalize({label: score for label, score in top_scores if score > 0})

    # Vector side, keyed by the SAME chunk ids
    vector_query = embeddings.embed_query(query)
    res = collection.query(
        query_embeddings=[vector_query],
        n_results=min(POOL, candidate_count),
        include=["distances"],
        **vector_filter,
    )
    vector = normalize(dict(zip(res["ids"][0], res["distances"][0])), distance=True)

    combined = {
        label: BM25_WEIGHT * keyword.get(label, 0)
        + VECTOR_WEIGHT * vector.get(label, 0)
        for label in keyword.keys() | vector.keys()
    }
    hits = sorted(combined.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return hits


class ArticleLinks(HTMLParser):
    """Collect article link destinations from local Wikipedia HTML."""

    def __init__(self):
        super().__init__()
        self.titles = set()

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        href = dict(attrs).get("href")
        if not href:
            return
        try:
            target = urlsplit(href)
        except ValueError:
            return
        if target.scheme not in ("", "http", "https"):
            return
        if target.netloc and target.netloc.lower() != "en.wikipedia.org":
            return
        path = unquote(target.path)
        if path.startswith("/wiki/"):
            path = path[len("/wiki/"):]
        elif not target.netloc and path.lower().endswith(".html"):
            path = PurePosixPath(path).name[:-5]
        else:
            return
        if path and "/" not in path and ":" not in path:
            self.titles.add(normalize_title(path))


def normalize_title(title):
    return " ".join(title.replace("_", " ").casefold().split())


def build_article_search(labels, bm25, collection, embeddings):
    """Resolve a unique indexed title and search only its passages."""
    articles_by_title = defaultdict(set)
    indices_by_article = defaultdict(list)
    for index, label in enumerate(labels):
        article = label.split("#", 1)[0]
        title = normalize_title(PurePosixPath(article).name.removesuffix(".html"))
        articles_by_title[title].add(article)
        indices_by_article[article].append(index)

    def search_article(query, title):
        key = normalize_title(PurePosixPath(title).name.removesuffix(".html"))
        articles = articles_by_title.get(key, set())
        if len(articles) != 1:
            return []
        article = next(iter(articles))
        return retrieve(
            query, labels, bm25, collection, embeddings,
            candidate_indices=indices_by_article[article],
        )

    return search_article


def build_linked_search(labels, bm25, collection, embeddings, *, html_dir: Path):
    """Return a search scoped to relevant linked articles, or no scoped hits."""
    article_indices = defaultdict(list)
    for i, label in enumerate(labels):
        article_indices[label.split("#", 1)[0]].append(i)

    article_titles = defaultdict(list)
    for article in article_indices:
        article_titles[normalize_title(PurePosixPath(article).name.removesuffix(".html"))].append(article)

    html_paths = defaultdict(list)
    for path in sorted(html_dir.rglob("*.html")):
        html_paths[normalize_title(path.stem)].append(path)

    cached_links = {}

    def links_from(article):
        if article not in cached_links:
            relative_path = PurePosixPath(article)
            direct_path = html_dir / (article if article.endswith(".html") else article + ".html")
            matches = html_paths.get(normalize_title(relative_path.name.removesuffix(".html")), [])
            path = direct_path if direct_path.resolve().is_relative_to(html_dir.resolve()) and direct_path.is_file() else matches[0] if len(matches) == 1 else None
            links = ArticleLinks()
            if path is not None:
                try:
                    links.feed(path.read_text(encoding="utf-8", errors="replace"))
                    links.close()
                except OSError:
                    return set()
            cached_links[article] = links.titles
        return cached_links[article]

    def local_links(initial_hits):
        sources = {label.split("#", 1)[0] for label, _ in initial_hits}
        for source in sorted(sources):
            for title in links_from(source):
                matches = article_titles.get(title, [])
                if len(matches) == 1 and matches[0] not in sources:
                    yield title, matches[0]

    def count_mentions(title, texts, words):
        # A passage can introduce a name the question never mentions.
        # Match whole linked titles near question words, e.g. "Ryan Gosling as Ken".
        if len(title.split()) < 2:
            return 0
        pattern = re.compile(r"(?<!\w)" + re.escape(title) + r"(?!\w)")
        mentions = 0
        for text in texts:
            for match in pattern.finditer(text):
                context = text[max(0, match.start() - 30):match.end() + 30]
                if words.intersection(tokenize(context)):
                    mentions += 1
        return mentions

    def suggest_titles(query, initial_hits, passages=None):
        words = set(tokenize(query))
        texts = [passages[label].casefold() for label, _ in initial_hits] if passages else []
        scores = {}
        for title, article in local_links(initial_hits):
            overlap = len(words.intersection(tokenize(title)))
            mentions = count_mentions(title, texts, words)
            if overlap or mentions:
                name = PurePosixPath(article).stem.replace("_", " ")
                # A contextual name match outranks a single shared word.
                scores[name] = (max(overlap, 2 if mentions else 0), mentions)
        return sorted(scores, key=lambda name: (-scores[name][0], -scores[name][1], name))[:5]

    def search_linked(query, initial_hits):
        query_tokens = set(tokenize(query))
        linked_articles = set()
        for title, article in local_links(initial_hits):
            title_tokens = set(tokenize(title))
            if title_tokens and title_tokens <= query_tokens:
                linked_articles.add(article)
        candidates = sorted(
            i for article in linked_articles for i in article_indices[article]
        )
        return retrieve(
            query, labels, bm25, collection, embeddings, candidate_indices=candidates
        )

    search_linked.suggest_titles = suggest_titles
    return search_linked


def make_embeddings(api_key):
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=EMBED_MODEL,
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        check_embedding_ctx_length=False,
        chunk_size=100,
    )


def open_collection(index_dir):
    """Open the existing local Wikipedia collection without an API key."""
    import chromadb

    if not (index_dir / "chroma.sqlite3").is_file():
        raise RuntimeError(f"Index not found at {index_dir}. Run the index command first.")
    client = chromadb.PersistentClient(path=str(index_dir))
    names = sorted(
        n
        for n in (getattr(c, "name", c) for c in client.list_collections())
        if n.startswith("wiki-")
    )
    if len(names) != 1:
        raise RuntimeError(
            f"Expected one wiki-* collection in the index, found {names}."
        )
    return client.get_collection(name=names[0], embedding_function=None)


def check_embedding(index_dir, label):
    """Search with a stored vector, independent of chat, query embedding and BM25."""
    from math import isfinite, hypot

    collection = open_collection(index_dir)
    row = collection.get(ids=[label], include=["embeddings"])
    if not row["ids"]:
        raise RuntimeError(f"Unknown passage: {label}")
    vector = row["embeddings"][0]
    length = hypot(*vector)
    if not isfinite(length) or not length:
        raise RuntimeError(f"Invalid embedding for {label}")
    print(f"{label} | dimensions={len(vector)} | length={length:.4f}")
    result = collection.query(query_embeddings=[vector], n_results=min(TOP_K, collection.count()),
                              include=["documents", "distances"])
    print("Closest stored passages (lower distance is closer)")
    for hit, distance, text in zip(result["ids"][0], result["distances"][0], result["documents"][0]):
        print(f"{hit} | distance={distance:.5f} | {' '.join(text.split())[:100]}")
    if not result["ids"][0] or abs(result["distances"][0][0]) > 1e-5:
        raise RuntimeError("No near-zero match for the stored vector.")


def load_index(index_dir, api_key):
    """Load the collection and build its keyword index."""
    from rank_bm25 import BM25Okapi

    collection = open_collection(index_dir)
    embeddings = make_embeddings(api_key)

    passages = {}
    count = collection.count()
    for offset in range(0, count, 1000):
        page = collection.get(limit=1000, offset=offset, include=["documents"])
        passages.update(zip(page["ids"], page["documents"]))

    if not passages:
        raise RuntimeError(f"The selected collection {collection.name!r} is empty.")

    labels = list(passages)
    bm25 = BM25Okapi([tokenize(passages[label]) for label in labels])
    return passages, labels, bm25, collection, embeddings


def build_evidence(hits: list[tuple[str, float]], passages: dict[str, str]) -> str:
    return "\n\n".join(
        f"[{label}] score={score:.4f}\n{passages[label]}" for label, score in hits
    )


def merge_rankings(rankings, *, limit=TOP_K):
    """Sample each ranking in turn, skipping duplicate passage IDs."""
    selected = {}
    for rank in range(max(map(len, rankings), default=0)):
        for hits in rankings:
            if rank < len(hits):
                label, score = hits[rank]
                selected.setdefault(label, score)
                if len(selected) == limit:
                    return list(selected.items())
    return list(selected.items())
