"""Documents for the property tests of a parser: any JSON, and valid documents with a few changes."""

from __future__ import annotations

from collections.abc import Iterator
import copy
import math
from typing import Any

from hypothesis import strategies as st

# Also what Python reads and writes although JSON does not know it: NaN, infinity and half of a surrogate pair.
JSON: st.SearchStrategy[Any] = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(st.characters(), max_size=5),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=5), inner, max_size=3),
    max_leaves=5,
)

# Values that are often right by type and wrong by meaning.
_SMALL = st.sampled_from([None, True, False, -1, 0, 1, math.nan, math.inf, '', 'xy', [], {}])


def _places(node: Any) -> Iterator[tuple[Any, Any]]:
    """Every object or list in the document with each of its keys or positions."""
    if isinstance(node, dict | list):
        for key in node if isinstance(node, dict) else range(len(node)):
            yield node, key
            yield from _places(node[key])


@st.composite
def edited(draw: st.DrawFn, valid: st.SearchStrategy[Any]) -> Any:
    """A valid document in which up to three values are replaced, removed or repeated in another place.

    Random JSON alone is refused at the first check of a parser. These documents reach the later ones.
    """
    document = {'': copy.deepcopy(draw(valid))}
    for _ in range(draw(st.integers(0, 3))):
        places = list(_places(document))
        parent, key = draw(st.sampled_from(places))
        source, name = draw(st.sampled_from(places))
        change = draw(st.sampled_from(['replace', 'repeat', 'remove', 'add']))
        if change == 'remove' and parent is not document:
            del parent[key]
        elif change == 'add' and isinstance(parent[key], dict):
            parent[key][draw(st.text(max_size=5))] = draw(JSON)
        else:
            parent[key] = copy.deepcopy(source[name] if change == 'repeat' else draw(_SMALL | JSON))
    return document['']
