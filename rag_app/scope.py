"""Recognize explicit requests for a collection inventory before retrieval."""

import re

COVERAGE_REPLY = (
    "I can answer questions about specific topics, but a complete list or total "
    "for this collection requires a corpus scan."
)

_COLLECTION = (
    r"(?:(?:this|the|your|our|my) )?(?:(?:entire|whole|local|wikipedia) )*"
    r"(?:collection|corpus|dataset|index)"
)
_ITEMS = r"(?:(?:distinct|unique|wikipedia) )*(?:articles|documents|pages|passages|files)"
_INVENTORY = re.compile(
    rf"(?:please )?(?:"
    rf"how many {_ITEMS} (?:are (?:there )?in|in|does) {_COLLECTION}(?: contain| have| include)?"
    rf"|(?:count|list|show) (?:all )?(?:the )?{_ITEMS} in {_COLLECTION}"
    rf"|what is the (?:total )?number of {_ITEMS} in {_COLLECTION}"
    rf"|how many distinct countries have their own article in {_COLLECTION}"
    rf")"
)


def is_inventory_request(question: str) -> bool:
    """Leave ambiguous and topic-specific questions to the normal router."""
    text = " ".join(question.casefold().split()).rstrip("?.!")
    # The historical count case adds this qualifier after the question.
    text = text.removesuffix("? give an exact count based only on the retrieved passages")
    return bool(_INVENTORY.fullmatch(text))
