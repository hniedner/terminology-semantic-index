"""What ``prepare`` gives for any record always counts as prepared, so that no healthy build is taken for a damaged one."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from terminology_semantic_index.entries import is_prepared
from terminology_semantic_index.entries import prepare
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy

NAMES = ('first', 'second', 'third', 'fourth')
# Few texts, so that the kinds often share one.
TEXTS = st.sampled_from(['alpha', 'beta', ' alpha', 'gamma'])
FLAGS = st.tuples(*[st.booleans()] * 5).filter(lambda flags: any(flags[2:]))


@st.composite
def records(draw: st.DrawFn) -> tuple[SourceRecord, Profile]:
    """A record that a build accepts, with the profile of the build. The first kind is embedded and has a text."""
    kinds: list[TextKind] = []
    pairs: list[tuple[str, str]] = []
    for name, (required, single, embedded, words, exact) in zip(
        NAMES, draw(st.lists(FLAGS, min_size=1, max_size=len(NAMES))), strict=False
    ):
        first = not kinds
        kinds.append(
            TextKind(name=name, required=required, single=single, embedded=embedded or first, words=words, exact=exact)
        )
        texts = draw(st.lists(TEXTS, min_size=int(required or first), max_size=1 if single else 4))
        pairs += [(name, text) for text in texts]
    status = tuple(draw(st.lists(TEXTS, max_size=3)))
    profile = Profile(kinds=tuple(kinds), policies={'s': TextPolicy(name='p')}, attributes=('status',))
    return SourceRecord('K1', tuple(draw(st.permutations(pairs))), source='s', attributes={'status': status}), profile


@given(records())
def test_what_a_build_writes_is_never_taken_for_damage(given_record: tuple[SourceRecord, Profile]) -> None:
    record, profile = given_record

    assert is_prepared(prepare(record, profile), profile)
