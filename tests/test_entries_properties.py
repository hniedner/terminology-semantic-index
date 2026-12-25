"""What ``prepare`` gives for any record always counts as prepared, so that no healthy build is taken for a damaged one."""

from __future__ import annotations

from hypothesis import assume
from hypothesis import given
from hypothesis import reject
from hypothesis import strategies as st

from terminology_semantic_index.entries import is_prepared
from terminology_semantic_index.entries import prepare
from terminology_semantic_index.errors import IndexBuildError
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy

NAMES = ('first', 'second', 'third', 'fourth')
# Few texts, so that the kinds often share one.
TEXTS = st.sampled_from(['alpha', 'beta', ' alpha', '  ', 'gamma'])
FLAGS = st.tuples(*[st.booleans()] * 5).filter(lambda flags: any(flags[2:]))


@st.composite
def profiles(draw: st.DrawFn) -> Profile:
    chosen = draw(st.lists(FLAGS, min_size=1, max_size=len(NAMES)))
    assume(any(embedded for _, _, embedded, _, _ in chosen))
    kinds = tuple(
        TextKind(name=name, required=required, single=single, embedded=embedded, words=words, exact=exact)
        for name, (required, single, embedded, words, exact) in zip(NAMES, chosen, strict=False)
    )
    return Profile(kinds=kinds, policies={'s': TextPolicy(name='p')}, attributes=('status',))


@given(profiles(), st.data())
def test_what_a_build_writes_is_never_taken_for_damage(profile: Profile, data: st.DataObject) -> None:
    pairs = data.draw(st.lists(st.tuples(st.sampled_from([kind.name for kind in profile.kinds]), TEXTS), max_size=8))
    values = tuple(data.draw(st.lists(TEXTS, max_size=3)))
    try:
        entry = prepare(SourceRecord('K1', tuple(pairs), source='s', attributes={'status': values}), profile)
    except IndexBuildError:
        reject()

    assert is_prepared(entry, profile)
