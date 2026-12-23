"""What a build indexes: which profiles are refused, and the digest that identifies one."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import os
import subprocess
import sys

import pytest

from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy

NAME = TextKind(name='name', required=True, single=True, exact=True)
SYNONYM = TextKind(name='synonym')
POLICIES = {'ncit': TextPolicy(name='fields-1', digest='ab'), 'mondo': TextPolicy(name='fields-2')}
PROFILE = Profile(kinds=(NAME, SYNONYM), policies=POLICIES, attributes=('status',))


def one(kinds: tuple[TextKind, ...] = (NAME,), **changes: object) -> Profile:
    given: dict[str, object] = {'kinds': kinds, 'policies': {'ncit': TextPolicy(name='p')}, **changes}
    return Profile(**given)  # pyright: ignore[reportArgumentType]


REFUSED: dict[str, Callable[[], object]] = {
    'no-kind': lambda: one(()),
    'no-embedded-kind': lambda: one((TextKind(name='code', embedded=False),)),
    'kind-without-a-use': lambda: one((NAME, TextKind(name='x', embedded=False, words=False))),
    'no-source': lambda: one(policies={}),
    'blank-kind': lambda: one((TextKind(name=' '),)),
    'blank-source': lambda: one(policies={' ': TextPolicy(name='p')}),
    'blank-policy': lambda: one(policies={'ncit': TextPolicy(name=' ')}),
    'kind-twice': lambda: one((NAME, TextKind(name='name'))),
    'attribute-twice': lambda: one(attributes=('status', 'status')),
    'attribute-empty': lambda: one(attributes=('',)),
    'attribute-too-long': lambda: one(attributes=('a' * 65,)),
    'attribute-space': lambda: one(attributes=('a b',)),
    'attribute-dot': lambda: one(attributes=('a.b',)),
    'attribute-not-ascii': lambda: one(attributes=('é',)),
    'attribute-line-end': lambda: one(attributes=('status\n',)),
    'attributes-as-one-text': lambda: one(attributes='abc'),
    'source-with-nul': lambda: one(policies={'a\0b': TextPolicy(name='p')}),
    'source-with-half-a-character': lambda: one(policies={'\ud800': TextPolicy(name='p')}),
}


@pytest.mark.parametrize('build', REFUSED.values(), ids=REFUSED)
def test_a_profile_that_cannot_index_a_record_is_refused(build: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        _ = build()


def test_a_profile_takes_names_at_the_limits_and_kinds_with_one_use() -> None:
    kinds = (TextKind(name='v', words=False), TextKind(name='c', embedded=False, words=False, exact=True))

    profile = one(kinds, attributes=('a' * 64, 'A-z_0'))

    assert profile.attributes == ('a' * 64, 'A-z_0')


def test_lists_of_kinds_and_attributes_make_an_equal_profile() -> None:
    given = one([NAME, SYNONYM], attributes=['status'])  # pyright: ignore[reportArgumentType]

    assert given == one((NAME, SYNONYM), attributes=('status',))


def test_the_profile_keeps_its_own_copy_of_the_policies() -> None:
    mine = dict(POLICIES)
    profile = replace(PROFILE, policies=mine)

    mine['cl'] = TextPolicy(name='late')

    assert dict(profile.policies) == POLICIES


def test_the_digest_is_sha_256_in_hexadecimal_digits() -> None:
    assert len(PROFILE.digest) == 64
    assert set(PROFILE.digest) <= set('0123456789abcdef')


OTHERS: dict[str, Profile] = {
    'order': replace(PROFILE, kinds=(SYNONYM, NAME)),
    'kind-name': replace(PROFILE, kinds=(NAME, replace(SYNONYM, name='alias'))),
    'required': replace(PROFILE, kinds=(NAME, replace(SYNONYM, required=True))),
    'single': replace(PROFILE, kinds=(NAME, replace(SYNONYM, single=True))),
    'embedded': replace(PROFILE, kinds=(NAME, replace(SYNONYM, embedded=False))),
    'words': replace(PROFILE, kinds=(NAME, replace(SYNONYM, words=False))),
    'exact': replace(PROFILE, kinds=(NAME, replace(SYNONYM, exact=True))),
    'source': replace(PROFILE, policies={'ncit': POLICIES['ncit'], 'cl': POLICIES['mondo']}),
    'policy-name': replace(PROFILE, policies={**POLICIES, 'ncit': TextPolicy(name='fields-3', digest='ab')}),
    'policy-digest': replace(PROFILE, policies={**POLICIES, 'ncit': TextPolicy(name='fields-1', digest='cd')}),
    'no-policy-digest': replace(PROFILE, policies={**POLICIES, 'ncit': TextPolicy(name='fields-1')}),
    'attributes': replace(PROFILE, attributes=('state',)),
}


@pytest.mark.parametrize('other', OTHERS.values(), ids=OTHERS)
def test_the_digest_changes_with_everything_that_a_profile_states(other: Profile) -> None:
    assert other.digest != PROFILE.digest


SCRIPT = """
import sys
from terminology_semantic_index.profile import Profile, TextKind, TextPolicy
kinds = (TextKind(name='name', required=True, single=True, exact=True), TextKind(name='synonym'))
policies = [('ncit', TextPolicy(name='fields-1', digest='ab')), ('mondo', TextPolicy(name='fields-2'))]
policies = dict(policies[:: int(sys.argv[1])])
print(Profile(kinds=kinds, policies=policies, attributes=('status',)).digest)
"""


@pytest.mark.parametrize(('seed', 'direction'), [('1', '1'), ('2', '-1')], ids=['as-filled', 'filled-backwards'])
def test_equal_profiles_have_equal_digests_in_every_process(seed: str, direction: str) -> None:
    run = subprocess.run(  # noqa: S603 - the script above
        [sys.executable, '-c', SCRIPT, direction],
        env={**os.environ, 'PYTHONHASHSEED': seed},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == PROFILE.digest
