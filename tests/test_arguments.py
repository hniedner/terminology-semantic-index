"""What `tsi` says about its arguments: an ordinary name, number or path is quoted, and of anything else only the place.

A password can be given by mistake, in more ways than anybody can list.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import string
from typing import TYPE_CHECKING
from typing import Any

import pytest

from index_subject import opened
from index_subject import served
from operator_site import Operator
from operator_site import installed
from terminology_semantic_index.command import main
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    from collections.abc import Iterator

    from operator_site import Tsi

PASSWORD = 'Zq9xKw7v'  # noqa: S105 - of nobody
BUILD = '0123456789abcdef' * 2
STORE = 'kind = "sqlite"\npath = "../work/index.sqlite3"'
SOURCE = """format = 1
source = "{}"
key = "id"
text_policy = "one"

[[text]]
kind = "name"
path = "label"

[pages]
address = "https://example.org/{{release}}/{{offset}}/{{size}}"
size = 2
records = "found"
total = "total"
"""
FETCH = """
def make(address):
    raise RuntimeError('no such host')
"""


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Operator]:
    yield from installed(Operator(tmp_path), monkeypatch)


@pytest.fixture
def file(site: Operator) -> str:
    """A deployment with two sources, whose pages nobody can fetch."""
    for name in ('colours', 'shapes'):
        _ = (site.etc / f'{name}.toml').write_text(SOURCE.format(name))
    return site.deployment(sources=['colours.toml', 'shapes.toml'], fetch=site.function('http', FETCH), store=STORE)


def message_of(tsi: Tsi, *arguments: str) -> str:
    run = tsi(*arguments)
    assert run.out == ''
    return str(json.loads(run.err.splitlines()[-1])['message'])


BOTH = ('--release', 'colours=1', '--release', 'shapes=1')
PLACES: dict[str, tuple[str, ...]] = {
    'step': ('{}',),
    'deployment': ('list', '{}'),
    'one-too-many': ('list', 'FILE', '{}'),
    'after-an-option': ('list', 'FILE', '{}', '--show-error'),
    'mode': ('check', 'FILE', '--mode', '{}'),
    'mode-joined': ('check', 'FILE', '--mode={}'),
    'flag-joined': ('list', 'FILE', '--without-provider={}'),
    'build': ('activate', 'FILE', '{}'),
    'keep': ('activate', 'FILE', BUILD, '--keep', '{}'),
    'to': ('export', 'FILE', 'BUILT', '--to', '{}/not-there/new'),
    'questions': ('compare', 'FILE', 'BUILT', '--questions', '{}'),
    'records': ('build', 'FILE', *BOTH, '--records', '{}'),
    'records-of-a-source': ('build', 'FILE', *BOTH, '--records', 'colours={}'),
    'release': ('build', 'FILE', '--release', '{}'),
    'release-of-a-source': ('build', 'FILE', '--release', 'colours={}', '--release', 'shapes=1'),
    'release-of-another': ('build', 'FILE', '--release', 'other={}'),
    'retrieved': ('build', 'FILE', *BOTH, '--retrieved', '{}'),
    'retrieved-of-a-source': (
        *('build', 'FILE', *BOTH, '--records', 'colours=records.jsonl', '--retrieved', 'colours={}'),
    ),
}


def odd_strings() -> list[str]:
    """The password between random signs, of which at least one is in no ordinary name."""
    draw = random.Random(101)  # noqa: S311 - no secret
    signs = string.punctuation + ' \t\r\n\x00\x1b\x7f\u2028é\udcff'
    never = '@:=?#%&\'"\n\x00\x1b'
    return [
        ''.join(draw.choices(signs, k=draw.randrange(6)))
        + draw.choice(never)
        + draw.choice(['', 'bob', 'https'])
        + ''.join(draw.choices(signs, k=draw.randrange(6)))
        + PASSWORD
        + ''.join(draw.choices(signs, k=draw.randrange(6)))
        for _ in range(60)
    ]


FORMS = {
    'address': f'postgresql://bob:{PASSWORD}@db/t',
    'percent-encoded': f'postgresql%3A%2F%2Fbob%3A{PASSWORD}%40db',
    'no-host': f'postgresql://bob:{PASSWORD}',
    'after-a-slash': f'bob:/{PASSWORD}@db',
    'one-letter': f'b:/{PASSWORD}@db',
    'two-lines': f'postgresql:\n//bob:{PASSWORD}@db',
    'oracle': f'bob/{PASSWORD}@db',
    'passwd': f'passwd={PASSWORD}',
    'pass': f'pass={PASSWORD}',
    'token': f'token={PASSWORD}',
    'secret': f'secret={PASSWORD}',
    'colon': f'password: {PASSWORD}',
    'option': f'--password={PASSWORD}',
    'option-and-word': f'--password {PASSWORD}',
    'short-option-and-word': f'-p {PASSWORD}',
}


@pytest.mark.parametrize('place', PLACES.values(), ids=PLACES)
def test_no_error_shows_an_argument_that_is_more_than_a_name(
    site: Operator, file: str, tsi: Tsi, place: tuple[str, ...]
) -> None:
    build_id = served(opened(SqliteStore(site.work / 'index.sqlite3'))).build_id
    given = [{'FILE': file, 'BUILT': build_id}.get(one, one) for one in place]
    shown: list[tuple[str, str]] = []

    for odd in (*FORMS.values(), *odd_strings()):
        run = tsi(*(one.replace('{}', odd) for one in given))
        assert (run.code != 0, run.out) == (True, ''), odd
        shown += [(odd, run.err)] if PASSWORD in run.err else []

    assert shown == []


OPTIONS = ['--password', '--passwd', '--pass', '--token', '-p', '--PASSWORD']


@pytest.mark.parametrize('option', OPTIONS)
@pytest.mark.parametrize(
    'before',
    [(), ('list',), ('list', 'FILE'), ('activate', 'FILE'), ('build', 'FILE', '--release', '1')],
    ids=lambda one: ' '.join(one) or 'nothing',
)
def test_no_error_shows_the_word_after_an_option_that_is_not_known(
    file: str, tsi: Tsi, before: tuple[str, ...], option: str
) -> None:
    run = tsi(*(file if one == 'FILE' else one for one in before), option, PASSWORD)

    _ = run.failed(2, 'invalid_call')
    assert PASSWORD not in run.err


@pytest.mark.parametrize('first', [f'-=user:{PASSWORD}@host', f'--={PASSWORD}', f'--h={PASSWORD}', f'-{PASSWORD}'])
def test_no_error_shows_a_first_argument_that_begins_like_an_option(file: str, tsi: Tsi, first: str) -> None:
    for more in ((), ('list',), ('list', file)):
        run = tsi(first, *more)
        _ = run.failed(2, 'invalid_call')
        assert PASSWORD not in run.err


def test_an_argument_that_nobody_knows_is_named_by_its_place(file: str, tsi: Tsi) -> None:
    assert tsi('list', file, '--password', PASSWORD).failed(2, 'invalid_call').startswith('Argument 3 is not known')
    twice = ('--password', PASSWORD, '--password', PASSWORD)
    assert tsi('list', file, *twice).failed(2, 'invalid_call').startswith('Argument 3 is not known')
    for more in ((), ('one', 'more')):
        run = tsi('activate', file, BUILD, BUILD, *more)
        assert run.failed(2, 'invalid_call').startswith('Argument 4 is not known')


@pytest.mark.parametrize(
    ('arguments', 'told'),
    [
        (('destroy', 'FILE'), 'argument step: invalid choice'),
        (('check', 'FILE', '--mode', 'fuzzy'), 'argument --mode: invalid choice'),
        (('activate', 'FILE', BUILD, '--keep', 'all'), 'argument --keep: invalid int value'),
        (('activate', 'FILE', BUILD, '--keep'), 'argument --keep: expected one argument'),
        (('list',), 'the following arguments are required: deployment'),
    ],
    ids=['step', 'mode', 'keep', 'keep-nothing', 'no-file'],
)
def test_a_wrong_argument_is_named_by_its_option_and_the_help_that_says_more(
    file: str, tsi: Tsi, arguments: tuple[str, ...], told: str
) -> None:
    message = tsi(*(file if one == 'FILE' else one for one in arguments)).failed(2, 'invalid_call')

    step = f' {arguments[0]}' if arguments[0] != 'destroy' else ''
    assert message == f'{told}. `tsi{step} --help` says what is possible'


@pytest.mark.parametrize(
    ('arguments', 'named'),
    [
        (('list', 'a@b.toml'), 'the deployment file'),
        (('activate', 'FILE', 'a-build'), 'the id of the build'),
        (('export', 'FILE', BUILD, '--to', 'a=b'), '`--to`'),
        (('compare', 'FILE', BUILD, '--questions', 'a:b'), '`--questions`'),
        (('build', 'FILE', *BOTH, '--records', 'colours=a@b.jsonl'), '`--records`'),
        (('build', 'FILE', '--release', 'colours=1', '--release', 'shapes=v:1@prod'), '`--release`'),
        (('build', 'FILE', *BOTH, '--records', 'colours=r.jsonl', '--retrieved', 'colours=a@b'), '`--retrieved`'),
    ],
    ids=['deployment', 'build', 'to', 'questions', 'records', 'release', 'retrieved'],
)
def test_an_error_that_is_left_out_names_the_argument(
    file: str, tsi: Tsi, arguments: tuple[str, ...], named: str
) -> None:
    given = [file if one == 'FILE' else one for one in arguments]

    message, shown = message_of(tsi, *given), tsi(*given, '--show-errors')

    assert f'because {named} ' in message and '`--show-errors`' in message
    assert 'Traceback' in shown.err


ORDINARY = {
    'blanks': ('list', 'not there.toml'),
    'greek': ('list', 'όροι/ευρετήριο.toml'),
    'hindi': ('list', 'शब्दावली.toml'),
    'decomposed': ('list', 'Cafe\u0301.toml'),
    'signs': ('list', '~/user_1/v2.1+a, (b)-c.toml'),
    'windows': ('list', 'C:/data/index.toml'),
    'windows-too': ('list', 'c:\\data\\index.toml'),
    'questions': ('compare', 'FILE', BUILD, '--questions', 'user_1/v2.toml'),
    'records': ('build', 'FILE', *BOTH, '--records', 'colours=not there.jsonl'),
}


@pytest.mark.parametrize('arguments', ORDINARY.values(), ids=ORDINARY)
def test_a_file_with_an_ordinary_name_is_quoted(file: str, tsi: Tsi, arguments: tuple[str, ...]) -> None:
    message = message_of(tsi, *(file if one == 'FILE' else one for one in arguments))

    name = str(Path(arguments[-1].removeprefix('colours=')))
    assert message == f'{name} cannot be read: No such file or directory'


def test_the_name_of_what_is_there_is_quoted_whatever_it_is(site: Operator, tsi: Tsi) -> None:
    _ = (site.work / 'a:b@c=d.toml').write_text('format = 2')

    assert message_of(tsi, 'list', 'a:b@c=d.toml').startswith('a:b@c=d.toml')


@pytest.mark.parametrize('build_id', [BUILD, BUILD[:8]], ids=['whole', 'cut-off'])
def test_a_build_that_is_not_there_is_quoted(site: Operator, file: str, tsi: Tsi, build_id: str) -> None:
    """To copy too little of it is an everyday mistake."""
    _ = served(opened(SqliteStore(site.work / 'index.sqlite3')))

    assert message_of(tsi, 'activate', file, build_id) == f'Unknown build {build_id}; list the available builds'


PURL = 'http://purl.obolibrary.org/obo/hp/releases/2026-11-24/hp-base.owl'


@pytest.mark.parametrize('version', ['26.09d', PURL, 'https://example.org:8080/a_b/~c/'], ids=['name', 'purl', 'port'])
def test_a_failed_fetch_names_the_source_the_request_and_the_address(file: str, tsi: Tsi, version: str) -> None:
    run = tsi('build', file, '--release', f'colours={version}', '--release', 'shapes=1')

    [error] = [one for one in run.events if one['event'] == 'error']
    assert (run.code, error['code']) == (4, 'operator_function')
    assert 'http:make failed with RuntimeError' in error['message'] and 'colours' in error['message']
    assert error['details'].keys() == {'expected', 'source', 'request', 'address'}
    assert error['details']['source'] == 'colours'


@pytest.mark.parametrize(
    'version',
    [
        f'http://bob:{PASSWORD}@example.org/1',
        f'https://example.org/?key={PASSWORD}',
        f'ftp://example.org/{PASSWORD}',
        f'http://example.org/http://{PASSWORD}/',
        f'at http://{PASSWORD}/',
    ],
    ids=['user', 'query', 'other-scheme', 'two', 'later'],
)
def test_another_web_address_is_left_out_and_the_details_keep_their_names(file: str, tsi: Tsi, version: str) -> None:
    run = tsi('build', file, '--release', f'colours={version}', '--release', 'shapes=1')

    [error] = [one for one in run.events if one['event'] == 'error']
    assert PASSWORD not in run.err
    assert '`--release`' in error['message']
    assert error['details'].keys() == {'expected', 'source', 'request', 'address'}
    assert (error['details']['source'], error['details']['request']) == ('colours', 1)


@pytest.mark.parametrize('retrieved', ['yesterday', '2026-01-05', '2026-13-05T08:00:00Z', '2026-01-05T08:00:00'])
def test_a_time_that_is_wrong_says_why(file: str, tsi: Tsi, retrieved: str) -> None:
    given = ('--records', 'colours=records.jsonl', '--retrieved', f'colours={retrieved}')

    assert message_of(tsi, 'build', file, *BOTH, *given).startswith('--release or --retrieved of colours: ')


def test_a_call_that_does_not_fit_the_sources_is_explained_whatever_the_value_is(file: str, tsi: Tsi) -> None:
    """These sentences are of `tsi` itself and hold no value."""
    message = message_of(tsi, 'build', file, '--release', f'token={PASSWORD}')

    assert message == '--release needs SOURCE=VALUE with one of the sources colours, shapes'


def test_a_deployment_file_that_is_not_there_is_quoted_also_with_records_of_a_source(tsi: Tsi) -> None:
    """Nobody has looked at the records yet, so no error can hold them."""
    message = message_of(tsi, 'build', 'not-there.toml', '--records', f'token={PASSWORD}')

    assert message == 'not-there.toml cannot be read: No such file or directory'


def test_details_keep_their_names_and_what_cannot_hold_a_password(monkeypatch: pytest.MonkeyPatch, tsi: Tsi) -> None:
    details: dict[str, Any] = {
        'build_id': 'b1',
        'count': 3,
        'share': 0.5,
        'good': True,
        'none': None,
        'address': f'https://example.org/{PASSWORD}?a=1',
        'several': [f'a={PASSWORD}'],
    }

    def fail(_: Path) -> Any:
        raise IndexStateError(f'it is {PASSWORD}', **details)

    monkeypatch.setattr('terminology_semantic_index.command.load_deployment', fail)

    [hidden], [plain] = tsi('list', 'a=b').events, tsi('list', 'a').events

    assert plain['details'] == details and plain['message'] == f'it is {PASSWORD}'
    assert PASSWORD not in json.dumps(hidden)
    assert hidden['details'].keys() == details.keys()
    kept = ('build_id', 'count', 'share', 'good', 'none')
    assert {name: hidden['details'][name] for name in kept} == {name: details[name] for name in kept}


def test_an_unexpected_error_tells_its_class_and_shows_its_traceback_only_if_no_argument_is_odd(
    monkeypatch: pytest.MonkeyPatch, tsi: Tsi
) -> None:
    def fail(path: Path) -> Any:
        raise RuntimeError(f'nobody expected {path}')

    monkeypatch.setattr('terminology_semantic_index.command.load_deployment', fail)

    plain, odd, shown = tsi('list', 'a'), tsi('list', f'a={PASSWORD}'), tsi('list', f'a={PASSWORD}', '--show-errors')

    assert (plain.code, odd.code, shown.code) == (1, 1, 1)
    assert 'Traceback' in plain.err and '"RuntimeError: nobody expected a"' in plain.err
    assert 'Traceback' not in odd.err and '"RuntimeError: ' in odd.err and PASSWORD not in odd.err
    assert f'nobody expected a={PASSWORD}' in shown.err


def test_show_errors_prints_an_argument_that_is_not_known(tsi: Tsi) -> None:
    assert PASSWORD in tsi('list', 'a', '--password', PASSWORD, '--show-errors').err
    assert PASSWORD in tsi('check', 'a', '--mode', PASSWORD, '--show-errors').err


def test_the_arguments_of_the_process_are_counted_from_the_first_one_on(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr('sys.argv', ['tsi', 'list', 'a', PASSWORD])

    assert main() == 2

    shown = capsys.readouterr().err
    assert 'Argument 3 is not known' in shown and PASSWORD not in shown
