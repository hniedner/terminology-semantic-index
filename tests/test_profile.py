"""What a build indexes: which profiles are refused, and the digest that identifies one."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import os
import subprocess
import sys
from typing import Any
from typing import cast

import numpy as np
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


def many(number: int) -> tuple[TextKind, ...]:
    return tuple(TextKind(name=f'kind-{position}') for position in range(number))


REFUSED: dict[str, tuple[Callable[[], object], str]] = {
    'no-kind': (lambda: one(()), 'embedded$'),
    'one-kind-without-a-tuple': (lambda: one(cast('Any', NAME)), '^The kinds of a profile must be a tuple of TextKind'),
    'kinds-none': (lambda: one(cast('Any', None)), '^The kinds of a profile must be a tuple of TextKind'),
    'attributes-a-number': (lambda: one(attributes=5), '^The attributes of a profile must be a tuple of names$'),
    'flag-a-number': (lambda: TextKind(name='x', exact=cast('Any', 1)), '^exact of the kind x must be True or False$'),
    'flag-of-numpy': (
        lambda: TextKind(name='x', words=cast('Any', np.bool_(True))),
        '^words of the kind x must be True or False$',
    ),
    'digest-of-bytes': (
        lambda: TextPolicy(name='p', digest=cast('Any', b'5')),
        '^The digest of a text policy must be a text or None$',
    ),
    'no-embedded-kind': (lambda: one((TextKind(name='code', embedded=False),)), 'embedded$'),
    'kind-without-a-use': (lambda: one((NAME, TextKind(name='x', embedded=False, words=False))), 'kind x have no use$'),
    'no-source': (lambda: one(policies={}), '^A profile needs a text policy for each source$'),
    'blank-kind': (lambda: one((TextKind(name=' '),)), '^A kind of text needs a name'),
    'blank-source': (lambda: one(policies={' ': TextPolicy(name='p')}), '^A source needs a name'),
    'blank-policy': (lambda: one(policies={'ncit': TextPolicy(name=' ')}), '^A text policy needs a name'),
    'kind-twice': (lambda: one((NAME, TextKind(name='name'))), '^Each kind of text needs another name$'),
    'attribute-twice': (lambda: one(attributes=('status', 'status')), '^Each attribute needs another name$'),
    'attribute-empty': (lambda: one(attributes=('',)), '^The name of an attribute has 1 to 64 ASCII'),
    'attribute-too-long': (lambda: one(attributes=('a' * 65,)), '^The name of an attribute has 1 to 64 ASCII'),
    'attribute-space': (lambda: one(attributes=('a b',)), '^The name of an attribute has 1 to 64 ASCII'),
    'attribute-dot': (lambda: one(attributes=('a.b',)), '^The name of an attribute has 1 to 64 ASCII'),
    'attribute-not-ascii': (lambda: one(attributes=('é',)), '^The name of an attribute has 1 to 64 ASCII'),
    'attribute-line-end': (lambda: one(attributes=('status\n',)), '^The name of an attribute has 1 to 64 ASCII'),
    'kind-name-a-number': (lambda: TextKind(name=cast('Any', 5)), '^A kind of text needs a name'),
    'kinds-of-texts': (lambda: one(cast('Any', ('name',))), '^The kinds of a profile must be a tuple of TextKind'),
    'policy-a-text': (lambda: one(policies={'ncit': 'p'}), '^The policies of a profile must be a mapping of sources'),
    'policies-a-list': (lambda: one(policies=['ncit']), '^The policies of a profile must be a mapping of sources'),
    'attribute-a-number': (lambda: one(attributes=(5,)), '^The name of an attribute has 1 to 64 ASCII'),
    'attributes-as-a-set': (
        lambda: one(attributes={'a', 'b'}),
        '^The attributes of a profile must be a tuple of names$',
    ),
    'kinds-as-a-set': (
        lambda: one(cast('Any', frozenset({NAME}))),
        '^The kinds of a profile must be a tuple of TextKind',
    ),
    'attributes-as-one-text': (lambda: one(attributes='abc'), '^The attributes of a profile must be a tuple of names$'),
    'source-with-nul': (lambda: one(policies={'a\0b': TextPolicy(name='p')}), '^A source needs a name without a NUL'),
    'source-with-half-a-character': (
        lambda: one(policies={'\ud800': TextPolicy(name='p')}),
        '^A source needs a name without a NUL',
    ),
    'too-many-kinds': (lambda: one(many(128)), '^A profile has at most 127 kinds of text$'),
}


@pytest.mark.parametrize(('build', 'reason'), REFUSED.values(), ids=REFUSED)
def test_a_profile_that_cannot_index_a_record_is_refused(build: Callable[[], object], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        _ = build()


def test_a_profile_takes_names_at_the_limits_and_kinds_with_one_use() -> None:
    kinds = (TextKind(name='v', words=False), TextKind(name='c', embedded=False, words=False, exact=True))

    profile = one(kinds, attributes=('a' * 64, 'A-z_0'))

    assert profile.attributes == ('a' * 64, 'A-z_0')
    assert len(one(many(127)).kinds) == 127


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
