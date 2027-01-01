"""A source configuration: what ``read_source`` accepts, and the records and releases that a ``Source`` reads."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterator
from datetime import UTC
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any
from typing import cast
from urllib.parse import parse_qs
from urllib.parse import urlsplit

import pytest

from recorded_sample import SAMPLE
from recorded_sample import RecordedModel
from recorded_sample import recorded_build
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import ConfigurationError
from terminology_semantic_index.ingest import IngestError
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.sources import Source
from terminology_semantic_index.sources import load_source
from terminology_semantic_index.sources import profile_of
from terminology_semantic_index.sources import read_source
from terminology_semantic_index.sqlite_store import SqliteStore

EXAMPLE = Path(__file__).parent.parent / 'examples' / 'ncit' / 'ncit.toml'
SENTINEL = 'SENTINEL-do-not-repeat'
RELEASE = SourceRelease('vocab', '1')

HEAD = """format = 1
source = "vocab"
key = "code"
key_pattern = "C[0-9]+"
text_policy = "vocab-1"
"""
LABEL = """
[[text]]
kind = "label"
path = "label"
required = true
single = true
exact = true
"""
ALIAS = """
[[text]]
kind = "alias"
path = "aliases[].text"
"""
NOTE = """
[[text]]
kind = "note"
path = "props[type=Note Text].value"
single = true
"""
TAG = """
[[text]]
kind = "tag"
path = "tags[]"
"""
ATTRIBUTES = """
[attributes]
state = "meta.state"
group = "props[type=Group].value"
"""
MUST_EQUAL = """
[must_equal]
source = "origin.name"
release = "version"
"""
LATEST = """
[release]
address = "https://source.test/releases?latest=true"
version = "[].version"
date = "[].date"
"""
PAGES = """
[pages]
address = "https://source.test/{release}/items?size={size}&from={offset}&keep={other}"
size = 2
total = "found.total"
records = "found.items"
"""
CONFIG = HEAD + LABEL + ALIAS + NOTE + TAG + ATTRIBUTES + MUST_EQUAL + LATEST + PAGES


def changed(old: str, new: str, config: str = CONFIG) -> str:
    assert old in config
    return config.replace(old, new, 1)


def source_of(config: str = CONFIG) -> Source:
    return read_source(config.encode())


def raw(key: object = 'C1', **more: object) -> dict[str, object]:
    return {'code': key, 'label': 'Alpha', 'origin': {'name': 'vocab'}, 'version': '1'} | more


def line(document: object) -> bytes:
    return json.dumps(document).encode() + b'\n'


def lines_of(*documents: object) -> list[bytes]:
    return [line(document) for document in documents]


def paged(records: list[dict[str, object]], *lengths: int) -> tuple[Callable[[str], bytes], list[str]]:
    """A server that gives ``size`` records from the offset, or the stated number for one request after another."""
    asked: list[str] = []
    wanted = iter(lengths)

    def fetch(address: str) -> bytes:
        query = parse_qs(urlsplit(address).query)
        begin = int(query['from'][0])
        end = begin + next(wanted, int(query['size'][0]))
        asked.append(address)
        return json.dumps({'found': {'total': len(records), 'items': records[begin:end]}}).encode()

    return fetch, asked


def unexpected(address: str) -> bytes:
    pytest.fail(f'nothing must be requested, but was: {address}')


def records(count: int) -> list[dict[str, object]]:
    return [raw(f'C{number}') for number in range(1, count + 1)]


# The file


def test_a_file_gives_its_name_kinds_policy_and_attributes_in_its_order(tmp_path: Path) -> None:
    path = tmp_path / 'source.toml'
    _ = path.write_bytes(CONFIG.encode())

    for source in (read_source(CONFIG.encode()), load_source(path), load_source(cast('Any', str(path)))):
        assert source.name == 'vocab'
        assert source.kinds == (
            TextKind(name='label', required=True, single=True, exact=True),
            TextKind(name='alias'),
            TextKind(name='note', single=True),
            TextKind(name='tag'),
        )
        assert source.attributes == ('state', 'group')
        assert source.policy.name == 'vocab-1'
        assert re.fullmatch('[0-9a-f]{64}', source.policy.digest or '')


def test_only_the_required_keys_make_a_source() -> None:
    source = source_of('format=1\nsource="s"\nkey="k"\ntext_policy="p"\n[[text]]\nkind="t"\npath="v"\n')

    assert (source.kinds, source.attributes) == ((TextKind(name='t'),), ())
    [found] = source.read_lines(lines_of({'k': 'any key.at all', 'v': 'x'}), SourceRelease('s', '1'))
    assert (found.key, found.fields, dict(found.attributes)) == ('any key.at all', (('t', 'x'),), {})


def test_a_file_that_cannot_be_opened_is_an_os_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _ = load_source(tmp_path / 'absent.toml')


def test_a_loaded_file_that_is_wrong_is_refused(tmp_path: Path) -> None:
    path = tmp_path / 'source.toml'
    _ = path.write_bytes(changed('format = 1', 'format = 2').encode())

    with pytest.raises(ConfigurationError, match='format'):
        _ = load_source(path)


@pytest.mark.parametrize(
    ('content', 'told'),
    [
        (b'', 'format'),
        (b'format = ', 'TOML'),
        (b'\xff\xfe', 'TOML'),
        (CONFIG.replace('format = 1', 'format = 1\nformat = 1').encode(), 'TOML'),
    ],
    ids=['empty', 'not-toml', 'not-utf-8', 'key-twice'],
)
def test_content_that_is_no_toml_file_is_refused(content: bytes, told: str) -> None:
    with pytest.raises(ConfigurationError, match=told) as refusal:
        _ = read_source(content)

    assert refusal.value.code == 'invalid_configuration' and isinstance(refusal.value, ValueError)


def test_a_file_without_a_kind_that_is_embedded_is_refused_with_the_reason() -> None:
    with pytest.raises(ConfigurationError, match='embedded'):
        _ = source_of('format=1\nsource="s"\nkey="k"\ntext_policy="p"\n[[text]]\nkind="t"\npath="v"\nembedded=false\n')


def _drop(line_: str, config: str = CONFIG) -> str:
    return changed(f'\n{line_}\n', '\n', config)


INVALID = {
    # missing
    'no-format': (_drop('format = 1', '\n' + CONFIG), 'format'),
    'no-source': (_drop('source = "vocab"'), 'source'),
    'no-key': (_drop('key = "code"'), 'key'),
    'no-policy': (_drop('text_policy = "vocab-1"'), 'text_policy'),
    'no-text': (HEAD, 'text'),
    'no-kind': (changed('kind = "alias"\n', ''), 'text[1].kind'),
    'no-path': (changed('path = "aliases[].text"\n', ''), 'text[1].path'),
    'no-release-address': (_drop('address = "https://source.test/releases?latest=true"'), 'release.address'),
    'no-release-version': (_drop('version = "[].version"'), 'release.version'),
    'no-pages-address': (changed(f'address = "{PAGES.split(chr(34))[1]}"\n', ''), 'pages.address'),
    'no-size': (_drop('size = 2'), 'pages.size'),
    'no-total': (_drop('total = "found.total"'), 'pages.total'),
    'no-records': (_drop('records = "found.items"'), 'pages.records'),
    'release-without-pages': (changed(PAGES, ''), 'release'),
    'pages-of-any-release': (changed('{release}/', '').replace('release = "version"\n', ''), 'pages.address'),
    'must-equal-number': (changed(MUST_EQUAL, '', 'must_equal = 3\n' + CONFIG), 'must_equal'),
    'empty-must-equal': (changed(MUST_EQUAL, '\n[must_equal]\n'), 'must_equal'),
    # wrong type or value
    'format-2': (changed('format = 1', 'format = 2'), 'format'),
    'format-text': (changed('format = 1', 'format = "1"'), 'format'),
    'format-true': (changed('format = 1', 'format = true'), 'format'),
    'source-number': (changed('source = "vocab"', 'source = 5'), 'source'),
    'source-blank': (changed('source = "vocab"', 'source = " "'), 'source'),
    'key-list': (changed('key = "code"', 'key = ["code"]'), 'key'),
    'policy-blank': (changed('text_policy = "vocab-1"', 'text_policy = ""'), 'text_policy'),
    'source-with-nul': (changed('source = "vocab"', 'source = "a\\u0000"'), 'source'),
    'policy-with-nul': (changed('text_policy = "vocab-1"', 'text_policy = "a\\u0000"'), 'text_policy'),
    'pattern-number': (changed('key_pattern = "C[0-9]+"', 'key_pattern = 1'), 'key_pattern'),
    'pattern-invalid': (changed('key_pattern = "C[0-9]+"', 'key_pattern = "C["'), 'key_pattern'),
    'pattern-too-large': (changed('"C[0-9]+"', '"C{4294967296}"'), 'key_pattern'),
    'pattern-too-deep': (changed('"C[0-9]+"', f'"{"(" * 5000}C{")" * 5000}"'), 'key_pattern'),
    'text-not-a-list': (HEAD + '\n[text]\nkind = "label"\npath = "label"\n', 'text'),
    'text-a-word': (HEAD.replace('key =', 'text = "label"\nkey ='), 'text'),
    'text-empty': (HEAD.replace('key =', 'text = []\nkey ='), 'text'),
    'kind-blank': (changed('kind = "alias"', 'kind = " "'), 'text[1].kind'),
    'kind-twice': (changed('kind = "alias"', 'kind = "label"'), 'text[1].kind'),
    'flag-text': (changed('required = true', 'required = "yes"'), 'text[0].required'),
    'flag-number': (changed('exact = true', 'exact = 1'), 'text[0].exact'),
    'kind-without-use': (changed('kind = "alias"', 'kind = "alias"\nembedded = false\nwords = false'), 'text[1]'),
    'attributes-not-a-table': (changed(ATTRIBUTES, '', 'attributes = 3\n' + CONFIG), 'attributes'),
    'attribute-number': (changed('state = "meta.state"', 'state = 3'), 'attributes.state'),
    'attribute-name': (changed('state = "meta.state"', '"a b" = "meta.state"'), 'attributes'),
    'address-blank': (
        changed('address = "https://source.test/releases?latest=true"', 'address = " "'),
        'release.address',
    ),
    'size-zero': (changed('size = 2', 'size = 0'), 'pages.size'),
    'size-negative': (changed('size = 2', 'size = -1'), 'pages.size'),
    'size-float': (changed('size = 2', 'size = 2.0'), 'pages.size'),
    'size-text': (changed('size = 2', 'size = "2"'), 'pages.size'),
    'size-true': (changed('size = 2', 'size = true'), 'pages.size'),
    'size-enormous': (changed('size = 2', 'size = 0x' + 'f' * 5_000), 'pages.size'),
    # paths, wherever the file has one
    'path-key': (changed('key = "code"', 'key = "co de"'), 'key'),
    'path-text': (changed('path = "aliases[].text"', 'path = "aliases[].sub[].text"'), 'text[1].path'),
    'path-attribute': (changed('state = "meta.state"', 'state = "meta..state"'), 'attributes.state'),
    'path-must-equal': (changed('source = "origin.name"', 'source = "origin.name?"'), 'must_equal.source'),
    'path-must-equal-release': (changed('release = "version"', 'release = ".version"'), 'must_equal.release'),
    'path-version': (changed('version = "[].version"', 'version = "[0].version"'), 'release.version'),
    'path-date': (changed('date = "[].date"', 'date = ""'), 'release.date'),
    'path-total': (changed('total = "found.total"', 'total = "found[x].total"'), 'pages.total'),
    'path-records': (changed('records = "found.items"', 'records = "found.ítems"'), 'pages.records'),
}


def test_the_largest_page_is_accepted() -> None:
    pages = read_source(changed('size = 2', 'size = 1_000_000').encode()).pages

    assert pages is not None and pages.size == 1_000_000


@pytest.mark.parametrize(('config', 'named'), INVALID.values(), ids=INVALID.keys())
def test_a_file_that_is_incomplete_or_wrong_is_refused_and_the_key_is_named(config: str, named: str) -> None:
    with pytest.raises(ConfigurationError) as refusal:
        _ = source_of(config)

    assert refusal.value.code == 'invalid_configuration'
    assert str(refusal.value).startswith(named)


@pytest.mark.parametrize(
    ('after', 'named'),
    [
        ('format = 1', 'password'),
        ('exact = true', 'text[0].password'),
        ('[must_equal]', 'must_equal.password'),
        ('[release]', 'release.password'),
        ('[pages]', 'pages.password'),
    ],
    ids=['top', 'text', 'must-equal', 'release', 'pages'],
)
def test_an_unknown_key_is_refused_by_name_and_its_value_is_not_repeated(after: str, named: str) -> None:
    config = changed(f'{after}\n', f'{after}\npassword = "{SENTINEL}"\n')

    with pytest.raises(ConfigurationError) as refusal:
        _ = source_of(config)

    assert named in str(refusal.value)
    assert SENTINEL not in str(refusal.value) + repr(refusal.value.details)


@pytest.mark.parametrize('section', ['release', 'pages'])
@pytest.mark.parametrize(
    'address',
    [
        'http://source.test/x',
        'ftp://source.test/x',
        'file:///etc/x',
        'source.test/x',
        'https:///x',
        'https://user@source.test/x',
        'https://user:word@source.test/x',
        'https://[::1/x',
        'https://source.test:99999/x',
        'https://source.test/x?from={offset}#{release}',
        'https://{release}/x',
        'https://data{release}.source.test/x',
        'https://data{.source.test/x',
        'https://data}.source.test/x',
        'https://source.test:{offset}/x',
        ' https://source.test/x',
        'https://source.test/x\\ny',
        'https://source .test/x',
        'https://source.test/x y',
        'https://source.test/\\u007f',
    ],
)
def test_only_an_https_address_with_a_host_and_without_a_user_is_accepted(section: str, address: str) -> None:
    old = {'release': 'https://source.test/releases?latest=true', 'pages': PAGES.split('"')[1]}[section]

    with pytest.raises(ConfigurationError, match=rf'{section}\.address'):
        _ = source_of(changed(old, address))


# The digest and the profile


@pytest.mark.parametrize(
    'config',
    [
        '# a comment\n' + CONFIG.replace('single = true', 'single = true # another'),
        changed(
            'kind = "alias"\n', 'kind="alias"\nrequired=false\nsingle=false\nembedded=true\nwords=true\nexact=false\n'
        ),
        CONFIG.replace('source.test', 'mirror.test').replace('size = 2', 'size = 50'),
        changed('key = "code"', 'key = "id"'),
        changed('text_policy = "vocab-1"', 'text_policy = "vocab-2"'),
        changed('source = "vocab"', 'source = "other"'),
        changed(LATEST + PAGES, ''),
        changed(MUST_EQUAL, ''),
    ],
    ids=['comments', 'defaults', 'address', 'key', 'policy-name', 'source-name', 'no-pages', 'no-must-equal'],
)
def test_the_digest_is_the_same_while_texts_and_attributes_are_the_same(config: str) -> None:
    assert source_of(config).policy.digest == source_of().policy.digest


@pytest.mark.parametrize(
    'config',
    [
        changed('path = "aliases[].text"', 'path = "aliases[].name"'),
        changed('kind = "alias"', 'kind = "synonym"'),
        changed('exact = true', 'exact = false'),
        changed('kind = "alias"\n', 'kind = "alias"\nembedded = false\n'),
        changed(ALIAS + NOTE, NOTE + ALIAS),
        changed('state = "meta.state"', 'state = "meta.status"'),
        changed('state = "meta.state"', 'status = "meta.state"'),
        changed('group = "props[type=Group].value"\n', ''),
    ],
    ids=['path', 'kind', 'flag', 'embedded', 'order', 'attribute-path', 'attribute-name', 'attribute-less'],
)
def test_the_digest_changes_with_the_texts_and_the_attributes(config: str) -> None:
    assert source_of(config).policy.digest != source_of().policy.digest


SECOND = changed('source = "vocab"', 'source = "second"').replace('vocab-1', 'second-1')


def test_the_profile_of_several_sources_has_the_shared_kinds_and_the_policy_of_each() -> None:
    swapped = ATTRIBUTES.replace('state = "meta.state"\n', '') + 'state = "meta.state"\n'
    first, second = (
        source_of(),
        source_of(SECOND.replace('aliases[].text', 'other[].text').replace(ATTRIBUTES, swapped)),
    )
    assert second.attributes == ('group', 'state')

    profile = profile_of([first, second])

    assert profile == Profile(
        kinds=first.kinds, policies={'vocab': first.policy, 'second': second.policy}, attributes=('group', 'state')
    )
    assert profile_of([second, first]).digest == profile.digest
    assert first.policy != second.policy


DIFFER = "'vocab' and 'second'"


@pytest.mark.parametrize(
    ('other', 'told'),
    [
        (CONFIG, 'same source'),
        (changed('kind = "alias"', 'kind = "synonym"', SECOND), DIFFER),
        (changed('exact = true', 'exact = false', SECOND), DIFFER),
        (changed(ALIAS + NOTE, NOTE + ALIAS, SECOND), DIFFER),
        (changed(TAG, '', SECOND), DIFFER),
        (changed('state = "meta.state"', 'status = "meta.state"', SECOND), DIFFER),
    ],
    ids=['same-source-twice', 'kind', 'flag', 'order', 'one-kind-less', 'attribute-name'],
)
def test_sources_that_do_not_fit_one_collection_are_refused(other: str, told: str) -> None:
    with pytest.raises(ConfigurationError, match=told):
        _ = profile_of([source_of(), source_of(other)])


def test_the_profile_of_no_source_is_refused() -> None:
    with pytest.raises(ConfigurationError, match='source'):
        _ = profile_of([])


# Records


def test_a_record_gives_its_texts_in_the_order_of_the_file_unchanged_and_without_the_blank_ones() -> None:
    document = raw(
        tags=['t2', None, '', 't1'],
        aliases=[{'text': '  Beta\t'}, {'text': None}, {}, {'text': ' \n'}, {'text': 'Alpha'}],
        props=[
            {'type': 'Group', 'value': 'g2'},
            {'type': 'note text', 'value': 'other case'},
            {'type': 'Note Text', 'value': 'noted'},
            {'value': 'no type'},
            {'type': 'Group', 'value': 'g1'},
        ],
        meta={'state': 'live'},
        extra={'kept': [1, None]},
    )

    [found] = source_of().read_lines(lines_of(document), RELEASE)

    assert found == SourceRecord(
        'C1',
        (
            ('label', 'Alpha'),
            ('alias', '  Beta\t'),
            ('alias', 'Alpha'),
            ('note', 'noted'),
            ('tag', 't2'),
            ('tag', 't1'),
        ),
        payload=document,
        source='vocab',
        attributes={'state': ('live',), 'group': ('g2', 'g1')},
    )


@pytest.mark.parametrize(
    'more',
    [{}, {'aliases': None, 'tags': [], 'props': [], 'meta': None}, {'aliases': [], 'meta': {'state': '  '}}],
    ids=['absent', 'null-and-empty', 'blank'],
)
def test_a_record_without_a_value_has_no_text_and_every_attribute_empty(more: dict[str, object]) -> None:
    [found] = source_of().read_lines(lines_of(raw(**more)), RELEASE)

    assert found.fields == (('label', 'Alpha'),)
    assert dict(found.attributes) == {'state': (), 'group': ()}


def test_a_filter_takes_its_text_as_it_is_written() -> None:
    path = 'a-b.list[t_1=x.y = "z"].v-1'
    source = source_of(changed('"props[type=Note Text].value"', f"'{path}'"))
    document = raw(**{'a-b': {'list': [{'t_1': 'x.y = "z"', 'v-1': 'found'}, {'t_1': 'x.y = z', 'v-1': 'not'}]}})

    [found] = source.read_lines(lines_of(document), RELEASE)

    assert found.fields == (('label', 'Alpha'), ('note', 'found'))


def test_lines_are_read_one_after_another() -> None:
    read: list[int] = []

    def lines() -> Iterator[bytes]:
        for number in (1, 2):
            read.append(number)
            yield line(raw(f'C{number}'))

    found = source_of().read_lines(lines(), RELEASE)

    assert next(found).key == 'C1'
    assert read == [1]
    assert [record.key for record in found] == ['C2']


def test_an_open_binary_file_is_read(tmp_path: Path) -> None:
    path = tmp_path / 'records.jsonl'
    _ = path.write_bytes(line(raw('C1')) + line(raw('C2')).rstrip(b'\n'))

    with path.open('rb') as file:
        assert [record.key for record in source_of().read_lines(file, RELEASE)] == ['C1', 'C2']


def _refused(error: IngestError, path: str, record: object) -> None:
    said = str(error)
    assert error.code == 'invalid_record'
    assert (error.details['path'], error.details['record']) == (path, record)
    assert type(error.details['record']) is type(record)
    assert path in said and str(record) in said and 'None' not in said
    assert SENTINEL not in said + repr(error.details)


def _read_label_list(way: str, document: dict[str, object]) -> list[SourceRecord]:
    source = source_of(changed('path = "label"', 'path = "label[]"', _drop('key_pattern = "C[0-9]+"')))
    if way == 'lines':
        return list(source.read_lines(lines_of(document), RELEASE))
    fetch, _ = paged([document])
    with source.read_pages(RELEASE, fetch) as found:
        return list(found)


@pytest.mark.parametrize('way', ['lines', 'pages'])
@pytest.mark.parametrize('blank', [' \t', '\u200b'], ids=['ascii-blank', 'zero-width-space'])
def test_a_blank_label_does_not_count_as_a_second_text(way: str, blank: str) -> None:
    document = raw('\u200b', label=['pine', blank], meta={'state': '\u200b'})

    [found] = _read_label_list(way, document)

    assert found == SourceRecord(
        '\u200b',
        (('label', 'pine'),),
        payload=document,
        source='vocab',
        attributes={'state': ('\u200b',), 'group': ()},
    )


@pytest.mark.parametrize('way', ['lines', 'pages'])
@pytest.mark.parametrize('blank', [' \t', '\u200b'], ids=['ascii-blank', 'zero-width-space'])
def test_a_blank_label_does_not_supply_the_required_text(way: str, blank: str) -> None:
    with pytest.raises(IngestError, match="has no text of the kind 'label'") as refusal:
        _ = _read_label_list(way, raw(label=[blank]))

    _refused(refusal.value, 'label[]', 'C1')


@pytest.mark.parametrize('bad', [7, '\u200b\0'], ids=['number', 'nul'])
def test_a_malformed_label_is_not_discarded_as_blank(bad: object) -> None:
    with pytest.raises(IngestError) as refusal:
        _ = _read_label_list('lines', raw(label=['pine', bad]))

    _refused(refusal.value, 'label[]', 'C1')


ALIASES, NOTES, GROUPS = 'aliases[].text', 'props[type=Note Text].value', 'props[type=Group].value'
REFUSED = {
    # the key: a record without a usable one is named by its number
    'key-absent': ({'code': None}, 'code', 2),
    'key-blank': ({'code': ' '}, 'code', 2),
    'key-number': ({'code': 7}, 'code', 2),
    'key-list': ({'code': ['C2']}, 'code', 2),
    'pattern-after': ({'code': 'C2x'}, 'code', 'C2x'),
    'pattern-before': ({'code': 'xC2'}, 'code', 'xC2'),
    # wrong types at a step
    'text-number': ({'label': 7}, 'label', 'C2'),
    'text-list': ({'label': [SENTINEL]}, 'label', 'C2'),
    'text-object': ({'label': {'x': SENTINEL}}, 'label', 'C2'),
    'list-is-object': ({'aliases': {'text': SENTINEL}}, ALIASES, 'C2'),
    'list-is-text': ({'aliases': SENTINEL}, ALIASES, 'C2'),
    'entry-is-text': ({'aliases': [SENTINEL]}, ALIASES, 'C2'),
    'entry-is-null': ({'aliases': [None]}, ALIASES, 'C2'),
    'entry-text-number': ({'aliases': [{'text': 7}]}, ALIASES, 'C2'),
    'taken-entry-object': ({'tags': [{'x': SENTINEL}]}, 'tags[]', 'C2'),
    'filter-on-a-number': ({'props': [{'type': 7, 'value': SENTINEL}]}, NOTES, 'C2'),
    'filtered-not-a-list': ({'props': SENTINEL}, NOTES, 'C2'),
    'step-into-text': ({'meta': SENTINEL}, 'meta.state', 'C2'),
    'attribute-boolean': ({'meta': {'state': True}}, 'meta.state', 'C2'),
    'attribute-number': ({'props': [{'type': 'Group', 'value': 7}]}, GROUPS, 'C2'),
    # texts
    'required-absent': ({'label': None}, 'label', 'C2'),
    'required-blank': ({'label': '  '}, 'label', 'C2'),
    'single-twice': ({'props': [{'type': 'Note Text', 'value': SENTINEL}] * 2}, NOTES, 'C2'),
    # must_equal
    'source-other': ({'origin': {'name': SENTINEL}}, 'origin.name', 'C2'),
    'source-absent': ({'origin': {}}, 'origin.name', 'C2'),
    'release-other': ({'version': '2'}, 'version', 'C2'),
    'release-absent': ({'version': None}, 'version', 'C2'),
    'release-number': ({'version': 1}, 'version', 'C2'),
}


def test_a_key_that_the_pattern_refuses_names_the_entry_of_the_source_file() -> None:
    with pytest.raises(IngestError, match=r'\bkey_pattern\b'):
        _ = list(source_of().read_lines(lines_of(raw('C2x')), RELEASE))


def test_a_very_long_key_that_the_pattern_refuses_is_shown_in_part() -> None:
    with pytest.raises(IngestError, match=r'\bkey_pattern\b') as refused:
        _ = list(source_of().read_lines(lines_of(raw('x' * 5_000)), RELEASE))

    assert len(str(refused.value)) < 500 and refused.value.details['record'] == 'x' * 200


@pytest.mark.parametrize(('more', 'path', 'record'), REFUSED.values(), ids=REFUSED.keys())
def test_a_refused_record_is_named_with_its_path_and_without_its_content(
    more: dict[str, object], path: str, record: object
) -> None:
    bad = raw('C2', note=SENTINEL) | more

    with pytest.raises(IngestError) as refusal:
        _ = list(source_of().read_lines(lines_of(raw('C1'), bad), RELEASE))

    _refused(refusal.value, path, record)


@pytest.mark.parametrize(
    ('bad', 'told'),
    [
        (b'', 'JSON'),
        (b'\n', 'JSON'),
        (b'  \t\n', 'JSON'),
        (b'[{}]\n', 'not an object'),
        (b'null\n', 'not an object'),
        (f'"{SENTINEL}"\n'.encode(), 'not an object'),
        (f'{{{SENTINEL}\n'.encode(), 'JSON'),
        (b'\xff{}\n', 'JSON'),
    ],
    ids=['empty', 'newline', 'blank', 'list', 'null', 'text', 'not-json', 'not-utf-8'],
)
def test_a_line_that_is_no_json_object_is_refused_by_its_number(bad: bytes, told: str) -> None:
    with pytest.raises(IngestError, match=rf'Record 2 .*{told}') as refusal:
        _ = list(source_of().read_lines([line(raw('C1')), bad], RELEASE))

    assert (refusal.value.code, refusal.value.details['record']) == ('invalid_record', 2)
    assert SENTINEL not in str(refusal.value) + repr(refusal.value.details)


# Behind the last key of a record that is right otherwise.
REPEATED = [f', "note": "{SENTINEL}", "note": "b"}}', ', "of": [{"note": 1, "note": 1}]}']


@pytest.mark.parametrize('bad', REPEATED, ids=['at-the-top', 'inside-and-equal'])
def test_a_key_that_an_object_has_twice_is_refused_by_its_name(bad: str) -> None:
    """Python keeps the last value alone, so the first one would be lost without a sign."""
    second = json.dumps(raw('C2')).removesuffix('}') + bad

    with pytest.raises(IngestError, match=r"Record 2 .*'note' twice") as refusal:
        _ = list(source_of().read_lines([line(raw('C1')), second.encode()], RELEASE))

    assert (refusal.value.code, refusal.value.details['record']) == ('invalid_record', 2)
    assert SENTINEL not in str(refusal.value) + repr(refusal.value.details)


@pytest.mark.parametrize('bad', REPEATED, ids=['at-the-top', 'inside-and-equal'])
def test_a_page_with_an_object_that_has_a_key_twice_is_refused_by_the_name_of_the_key(bad: str) -> None:
    only = json.dumps(raw('C1')).removesuffix('}') + bad
    page = f'{{"found": {{"total": 1, "items": [{only}]}}}}'.encode()

    with pytest.raises(IngestError, match="'note' twice") as refusal, source_of().read_pages(RELEASE, lambda _: page):
        pytest.fail('records of a refused page')

    assert refusal.value.code == 'invalid_page'
    assert SENTINEL not in str(refusal.value) + repr(refusal.value.details)


def test_a_key_that_is_twice_in_an_object_of_a_page_is_placed_among_the_objects_that_have_it() -> None:
    """Each object counts once, also one that has another such object inside, and no object without the key."""
    objects = [
        json.dumps(raw('C1', note=1)),
        json.dumps(raw('C2')),
        json.dumps(raw('C3', note=1, of=[{'note': 2}])).removesuffix('}')
        + f', "more": {{"note": "{SENTINEL}", "note": "b"}}}}',
        json.dumps(raw('C4', note=1)),
    ]
    page = f'{{"found": {{"total": 4, "items": [{", ".join(objects)}]}}}}'.encode()

    with pytest.raises(IngestError) as refusal, source_of().read_pages(RELEASE, lambda _: page):
        pytest.fail('records of a refused page')

    # C1, then C3 and the object in it, then the one that has the key twice.
    assert "'note' twice" in str(refusal.value) and 'in object 4 of those with this key' in str(refusal.value)
    assert refusal.value.code == 'invalid_page'
    assert SENTINEL not in str(refusal.value) + repr(refusal.value.details)


def test_a_key_that_is_twice_in_an_object_whose_place_is_taken_later_is_found_too() -> None:
    page = b'{"found": {"note": 1, "note": 2}, "found": 3}'

    with pytest.raises(IngestError, match="'note' twice in one object, in object 1 of those with this key"):
        _ = source_of().read_pages(RELEASE, lambda _: page).__enter__()


def test_a_page_with_a_key_twice_that_is_no_json_further_on_is_refused_as_such() -> None:
    with pytest.raises(IngestError) as refusal, source_of().read_pages(RELEASE, lambda _: b'[{"a": 1, "a": 2}, '):
        pytest.fail('records of a refused page')

    assert (str(refusal.value), refusal.value.code) == (
        'The answer of the source is not JSON in UTF-8',
        'invalid_page',
    )


@pytest.mark.parametrize(
    ('section', 'other'), [('release = "version"\n', 'version'), ('source = "origin.name"\n', 'origin')]
)
def test_only_the_stated_entry_of_must_equal_is_checked(section: str, other: str) -> None:
    source = source_of(changed(section, ''))

    assert [found.key for found in source.read_lines(lines_of(raw(**{other: None})), RELEASE)] == ['C1']


@pytest.mark.parametrize('version', ['', ' \t'], ids=['empty', 'whitespace'])
def test_json_lines_refuses_a_blank_release_before_yielding_records(version: str) -> None:
    source = source_of(_drop('release = "version"'))
    release = SourceRelease('vocab', version)

    with pytest.raises(IngestError) as refusal:
        _ = next(source.read_lines(lines_of(raw(version=None)), release))

    assert refusal.value.code == 'invalid_release'


@pytest.mark.parametrize('way', ['lines', 'pages'])
def test_a_release_of_another_source_is_refused_before_anything_is_read(way: str) -> None:
    other = SourceRelease('another', '1')

    lines = iter([b'{}\n'])

    with pytest.raises(IngestError) as refusal:
        if way == 'lines':
            _ = list(source_of().read_lines(lines, other))
        else:
            with source_of().read_pages(other, unexpected):
                pytest.fail('records of another source')
    assert refusal.value.code == 'invalid_release'
    assert "'another'" in str(refusal.value) and "'vocab'" in str(refusal.value)
    assert next(lines) == b'{}\n'


# The latest release


@pytest.mark.parametrize(
    ('entry', 'date'),
    [
        ({'version': '26.1', 'date': '2026-01-31'}, '2026-01-31'),
        ({'version': '26.1'}, None),
        ({'version': '26.1', 'date': None}, None),
    ],
    ids=['dated', 'no-date', 'null-date'],
)
def test_the_latest_release_is_asked_once_and_has_the_time_before_the_request(
    entry: dict[str, object], date: str | None
) -> None:
    asked: list[str] = []
    during: list[datetime] = []

    def fetch(address: str) -> bytes:
        asked.append(address)
        during.append(datetime.now(UTC))
        return json.dumps([entry]).encode()

    before = datetime.now(UTC).replace(microsecond=0)

    release = source_of().latest_release(fetch)

    assert asked == ['https://source.test/releases?latest=true']
    assert (release.source, release.version, release.date) == ('vocab', '26.1', date)
    assert release.retrieved_at is not None and release.retrieved_at.endswith('Z')
    assert before <= datetime.fromisoformat(release.retrieved_at) <= during[0]


@pytest.mark.parametrize('field', ['version', 'date'])
def test_the_latest_release_ignores_blank_strings_beside_one_text(field: str) -> None:
    document = [{field: ''}, {'version': '26.1', 'date': '2026-01-31'}, {field: ' \t'}]

    release = source_of().latest_release(lambda _address: json.dumps(document).encode())

    assert (release.version, release.date) == ('26.1', '2026-01-31')


BAD_RELEASES = {
    'not-json': (SENTINEL, None),
    'no-entry': ([], 'version'),
    'two-versions': ([{'version': SENTINEL}, {'version': '2'}], 'version'),
    'blank': ([{'version': ' ', 'date': SENTINEL}, {'version': ''}], 'version'),
    'number': ([{'version': SENTINEL}, {'version': 1}, {'version': ''}], 'version'),
    'not-a-list': ({'version': SENTINEL}, 'version'),
    'half-a-surrogate': ([{'version': '\ud800', 'date': SENTINEL}], 'version'),
    'date-with-half-a-surrogate': ([{'version': '1', 'date': '\ud800'}], 'date'),
    'date-number': ([{'version': SENTINEL, 'date': '2026-01-31'}, {'date': 1}, {'date': ''}], 'date'),
    'two-dates': ([{'version': '1', 'date': SENTINEL}, {'date': '2026-01-31'}], 'date'),
}


@pytest.mark.parametrize(('document', 'named'), BAD_RELEASES.values(), ids=BAD_RELEASES.keys())
def test_a_release_response_without_exactly_one_version_is_refused(document: object, named: str | None) -> None:
    content = document.encode() if isinstance(document, str) else json.dumps(document).encode()

    with pytest.raises(IngestError) as refusal:
        _ = source_of().latest_release(lambda _address: content)

    assert refusal.value.code == 'invalid_page'
    assert SENTINEL not in str(refusal.value)
    assert (f'[].{named}' if named else 'JSON') in str(refusal.value)


# Pages


@pytest.mark.parametrize('version', ['.', '..'])
def test_a_release_that_would_be_a_step_in_the_address_is_refused(version: str) -> None:
    release = SourceRelease('vocab', version)

    with pytest.raises(IngestError) as refusal, source_of().read_pages(release, unexpected):
        pass

    assert refusal.value.code == 'invalid_release'
    assert 'part of an address' in str(refusal.value)


def test_pages_are_all_read_before_the_first_record_from_addresses_with_encoded_values() -> None:
    documents = [raw(f'C{number}', version='a/b c?&') for number in range(1, 6)]
    fetch, asked = paged(documents)
    updates: list[tuple[int, int, int]] = []

    def progress(pages: int, size: int, total: int) -> None:
        updates.append((pages, size, total))

    with source_of().read_pages(SourceRelease('vocab', 'a/b c?&'), fetch, progress=progress) as found:
        assert asked == [
            f'https://source.test/a%2Fb%20c%3F%26/items?size=2&from={offset}&keep={{other}}' for offset in (0, 2, 4)
        ]
        assert [(record.key, record.source, record.payload) for record in found] == [
            (document['code'], 'vocab', document) for document in documents
        ]
    assert updates == [(3, 5, 5)]


@pytest.mark.parametrize('lengths', [(1,), (3,), (2, 1)], ids=['short', 'long', 'short-later'])
def test_a_page_with_another_number_of_records_than_it_must_have_stops_the_release(lengths: tuple[int, ...]) -> None:
    fetch, _ = paged(records(5), *lengths)

    with pytest.raises(IngestError), source_of().read_pages(RELEASE, fetch):
        pytest.fail('records of an incomplete page were given')


def test_a_total_that_changes_between_pages_stops_the_release() -> None:
    totals = iter([4, 5])

    def fetch(address: str) -> bytes:
        begin = int(parse_qs(urlsplit(address).query)['from'][0])
        return json.dumps({'found': {'total': next(totals), 'items': records(4)[begin : begin + 2]}}).encode()

    with pytest.raises(IngestError), source_of().read_pages(RELEASE, fetch):
        pytest.fail('records were given although the total changed')


@pytest.mark.parametrize(
    ('more', 'path', 'record'),
    [({'code': None}, 'code', 4), ({'version': '2'}, 'version', 'C4')],
    ids=['number-in-the-release', 'other-release'],
)
def test_a_refused_record_of_a_later_page_stops_the_release(more: dict[str, object], path: str, record: object) -> None:
    documents = records(5)
    documents[3] |= more | {'note': SENTINEL}
    fetch, _ = paged(documents)

    with pytest.raises(IngestError) as refusal, source_of().read_pages(RELEASE, fetch):
        pytest.fail('records were given although one is refused')

    _refused(refusal.value, path, record)


def _page(found: object) -> object:
    return {'found': found}


ITEMS = [raw('C1')]
BAD_PAGES = {
    'not-json': (SENTINEL.encode(), None),
    'not-utf-8': (b'\xff', None),
    'no-total': (json.dumps(_page({'items': ITEMS, 'x': SENTINEL})).encode(), 'found.total'),
    'total-text': (json.dumps(_page({'total': SENTINEL, 'items': ITEMS})).encode(), 'found.total'),
    'total-float': (json.dumps(_page({'total': 1.0, 'items': ITEMS})).encode(), 'found.total'),
    'total-true': (json.dumps(_page({'total': True, 'items': ITEMS})).encode(), 'found.total'),
    'no-records': (json.dumps(_page({'total': 1, 'x': SENTINEL})).encode(), 'found.items'),
    'records-object': (json.dumps(_page({'total': 1, 'items': {'x': SENTINEL}})).encode(), 'found.items'),
    'step-wrong': (json.dumps(_page(SENTINEL)).encode(), 'found.'),
}


@pytest.mark.parametrize(('content', 'named'), BAD_PAGES.values(), ids=BAD_PAGES.keys())
def test_a_page_response_without_total_and_records_is_refused(content: bytes, named: str | None) -> None:
    with pytest.raises(IngestError) as refusal, source_of().read_pages(RELEASE, lambda _address: content):
        pytest.fail('records of an invalid page were given')

    assert refusal.value.code == 'invalid_page'
    assert (named or 'JSON') in str(refusal.value)
    assert str(refusal.value.details.get('path', '')).startswith(named or '')
    assert SENTINEL not in str(refusal.value)


@pytest.mark.parametrize('content', [None, '[]', 7, [b'[]']], ids=str)
def test_what_the_function_that_fetches_returns_must_be_bytes(content: Any) -> None:
    for ask in (
        lambda: source_of().latest_release(lambda _address: content),
        lambda: source_of().read_pages(RELEASE, lambda _address: content).__enter__(),
    ):
        with pytest.raises(IngestError, match='bytes') as refusal:
            _ = ask()
        assert refusal.value.code == 'invalid_page'


class OfflineError(ValueError):
    """A ``ValueError``, which the source must not take for a fault of the response."""


@pytest.mark.parametrize('way', ['release', 'first-page', 'later-page'])
def test_an_error_of_the_function_that_fetches_passes_through(way: str) -> None:
    error = OfflineError('offline')
    served, _ = paged(records(3))

    def fetch(address: str) -> bytes:
        if way == 'later-page' and 'from=0' in address:
            return served(address)
        raise error

    with pytest.raises(OfflineError) as raised:
        if way == 'release':
            _ = source_of().latest_release(fetch)
        else:
            with source_of().read_pages(RELEASE, fetch):
                pytest.fail('records were given')

    assert raised.value is error


def test_a_file_without_these_sections_neither_asks_for_a_release_nor_reads_pages() -> None:
    source = source_of(changed(LATEST + PAGES, ''))

    with pytest.raises(ConfigurationError, match='vocab'):
        _ = source.latest_release(unexpected)
    with pytest.raises(ConfigurationError, match='vocab'), source.read_pages(RELEASE, unexpected):
        pytest.fail('records were given')


def test_records_can_be_at_a_path_with_a_step_into_a_list_and_a_date_need_not_be_described() -> None:
    config = (
        changed('size = 2', 'size = 1').replace('"found.items"', '"found.items[]"').replace('date = "[].date"\n', '')
    )
    fetch, asked = paged(records(2))
    source = source_of(config)

    with source.read_pages(RELEASE, fetch) as found:
        assert [record.key for record in found] == ['C1', 'C2']

    assert len(asked) == 2
    assert source.latest_release(lambda _address: b'[{"version": "1", "date": "2026-01-01"}]').date is None


@pytest.mark.parametrize('entry', [None, 'text', [raw('C2')]], ids=['null', 'text', 'list'])
@pytest.mark.parametrize('path', ['found.items', 'found.items[]', 'found.items[].inner'])
def test_an_entry_of_a_page_that_is_no_record_is_refused_and_not_left_out(path: str, entry: object) -> None:
    inner = path.endswith('inner')
    entries = [{'inner': raw('C1')} if inner else raw('C1'), {'inner': entry} if inner else entry]
    content = json.dumps({'found': {'total': 1, 'items': entries}}).encode()
    source = source_of(changed('"found.items"', json.dumps(path)))

    with pytest.raises(IngestError) as refusal, source.read_pages(RELEASE, lambda _address: content):
        pytest.fail('records were given although an entry is none')

    assert (refusal.value.code, refusal.value.details['record']) == ('invalid_record', 2)


@pytest.mark.parametrize('items', [None, []], ids=['null', 'empty'])
def test_a_page_whose_list_is_missing_is_refused_by_its_path_also_with_a_step_into_the_list(items: object) -> None:
    content = json.dumps({'found': {'total': 1, 'items': items}}).encode()
    source = source_of(changed('"found.items"', '"found.items[]"'))

    with (
        pytest.raises(IngestError, match=r'found\.items\[\]') as refusal,
        source.read_pages(RELEASE, lambda _: content),
    ):
        pytest.fail('records of an invalid page were given')

    assert refusal.value.code == 'invalid_page'


def test_a_line_with_a_list_is_no_record_whatever_the_paths_are() -> None:
    config = HEAD.replace('"code"', '"[].code"') + LABEL.replace('path = "label"', 'path = "[].label"')

    with pytest.raises(IngestError) as refusal:
        _ = list(source_of(config).read_lines([line([raw('C1')])], RELEASE))

    assert refusal.value.code == 'invalid_record'


def test_pages_whose_address_has_no_release_need_it_in_the_records() -> None:
    fetch, _ = paged(records(1))

    with source_of(changed('{release}/', '')).read_pages(RELEASE, fetch) as found:
        assert [record.key for record in found] == ['C1']
    with (
        pytest.raises(IngestError),
        source_of(changed('{release}/', '')).read_pages(SourceRelease('vocab', '2'), fetch),
    ):
        pytest.fail('records of another release were given')


def test_pages_can_be_read_without_a_release_section() -> None:
    fetch, _ = paged(records(1))

    with source_of(changed(LATEST, '')).read_pages(RELEASE, fetch) as found:
        assert [record.key for record in found] == ['C1']


# The NCIt example with the recorded pages


def evs(version_of_last: str = '26.09d') -> tuple[Callable[[str], bytes], list[str]]:
    """EVS with the recorded concepts of release 26.09d. The last one can say that it is of another release."""
    concepts = [concept['raw'] for concept in SAMPLE['records']]
    concepts[-1] = concepts[-1] | {'version': version_of_last}
    asked: list[str] = []

    def fetch(address: str) -> bytes:
        asked.append(address)
        if '/metadata/' in address:
            return json.dumps([{'version': '26.09d', 'date': '2026-09-28'}]).encode()
        query = parse_qs(urlsplit(address).query)
        begin, size = int(query['fromRecord'][0]), int(query['pageSize'][0])
        return json.dumps({'total': len(concepts), 'concepts': concepts[begin : begin + size]}).encode()

    return fetch, asked


def answers(index: SemanticIndex, build_id: str) -> list[object]:
    """Every hit of every recorded question in every mode, with its scores."""
    queries = json.loads((Path(__file__).parent / 'fixtures' / 'evaluation' / 'test-only-v1.json').read_bytes())
    return [
        [
            (hit.record.key, hit.rank, hit.score, hit.lexical, hit.vector, hit.matched_on)
            for hit in index.search_build(build_id, one['query'], limit=50, mode=mode).hits
        ]
        for one in queries['queries']
        for mode in ('lexical', 'vector', 'hybrid')
    ]


def test_the_recorded_pages_become_a_build_with_the_recorded_scores(tmp_path: Path) -> None:
    source = load_source(EXAMPLE)
    fetch, asked = evs()
    index = SemanticIndex(SqliteStore(tmp_path / 'index.sqlite3'), RecordedModel())

    release = source.latest_release(fetch)
    with source.read_pages(release, fetch) as found:
        read = list(found)
    built = index.build(read, [release], profile_of([source]), kind='production')

    assert (release.version, release.date) == ('26.09d', '2026-09-28')
    assert len(asked) == 2 and '/concept/ncit_26.09d/search?' in asked[1]
    assert {record.key: dict(record.attributes) for record in read} == {
        concept['code']: {
            'status': (concept['raw']['conceptStatus'],),
            'semantic_type': tuple(concept['evidence'].get('semantic_types', ())),
        }
        for concept in SAMPLE['records']
    }
    recorded = SemanticIndex(SqliteStore(tmp_path / 'recorded.sqlite3'), RecordedModel())
    expected = answers(recorded, recorded_build(recorded).build_id)
    assert any(expected)
    assert answers(index, built.build_id) == expected


def test_a_recorded_page_with_a_concept_of_another_release_stops_the_build(tmp_path: Path) -> None:
    source = load_source(EXAMPLE)
    fetch, _ = evs(version_of_last='26.10a')
    index = SemanticIndex(SqliteStore(tmp_path / 'index.sqlite3'), RecordedModel())
    release = source.latest_release(fetch)

    with pytest.raises(IngestError) as refusal, source.read_pages(release, fetch) as found:
        _ = index.build(found, [release], profile_of([source]))

    assert (refusal.value.code, refusal.value.details['record']) == ('invalid_record', SAMPLE['records'][-1]['code'])
