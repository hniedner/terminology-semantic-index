"""Opt-in English plurals as seen by search callers, deployment operators and evaluation authors."""

from __future__ import annotations

from dataclasses import replace
import json
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import pytest

from index_subject import SOURCE
from index_subject import built
from index_subject import opened
from index_subject import record
from index_subject import served
from memory_store import Database
from memory_store import MemoryStore
from memory_store import memory_subject
from opensearch_subject import opensearch_subject
from operator_site import Operator
from operator_site import installed
from postgres_subject import postgres_subject
from sqlite_subject import sqlite_subject
from terminology_semantic_index.errors import EvaluationSetError
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.evaluation_sets import read_set
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.results import Page
from terminology_semantic_index.sqlite_store import SqliteStore
from terminology_semantic_index.store import Filter
from terminology_semantic_index.words import LONGEST_WORD
from test_comparison import ASIDE
from test_comparison import FIRST
from test_evaluation import asked
from test_evaluation import document

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from pathlib import Path

    from operator_site import Tsi
    from store_contract import Subject
    from terminology_semantic_index.engine import SemanticIndex
    from terminology_semantic_index.fusion import Mode


def english() -> Ranking:
    return Ranking(plurals='english_v1')


SUBJECTS: dict[str, tuple[Callable[[Path], Subject], int | None]] = {
    'legacy-custom': (lambda _: memory_subject(window=2), 2),
    'sqlite': (sqlite_subject, None),
    'postgres': (lambda _: postgres_subject(), None),
    'opensearch': (lambda _: opensearch_subject(), 1000),
}


@pytest.mark.parametrize(('make', 'window'), SUBJECTS.values(), ids=SUBJECTS)
def test_typed_exact_names_and_expanded_totals_agree_with_and_without_a_filter(
    tmp_path: Path, make: Callable[[Path], Subject], window: int | None
) -> None:
    subject = make(tmp_path)
    try:
        store = subject.open()
        default = opened(store)
        build = served(
            default,
            [record('Z', 'metastases'), record('A', 'metastasis'), record('R', 'bone metastasis', status='Retired')],
        )
        index = opened(store, ranking=english())
        active = Filter(any_of={'status': ('Active',)})

        first = index.search_page('metastases', mode='lexical', limit=1)
        filtered = index.search_page('metastases', mode='lexical', condition=active, limit=2)
        staged = index.search_build(build.build_id, 'metastases', mode='lexical', condition=active, limit=2)

        assert (first.total, first.window, [hit.record.key for hit in first.hits]) == (3, window, ['Z'])
        assert (filtered.total, [hit.record.key for hit in filtered.hits]) == (2, ['Z', 'A'])
        assert filtered == staged
        assert first.words_searched == filtered.words_searched == ('metastases', 'metastasis')
        assert (first.hits[0].matched_on, first.hits[0].rank, first.hits[0].score) == ('name', 1, 1.0)
        assert default.search_page('metastases', mode='lexical', limit=1).total == 1
    finally:
        subject.close()


# These groups are representative; the published list can have more entries.
@pytest.mark.parametrize(
    ('forms', 'singulars'),
    [
        ('cells bodies classes boxes branches brushes', 'cell body class box branch brush'),
        (
            'metastases diagnoses stenoses viruses prognoses thromboses sinuses fetuses',
            'metastasis diagnosis stenosis virus prognosis thrombosis sinus fetus',
        ),
        ('headaches aches criteria nuclei varices', 'headache ache criterion nucleus varix'),
    ],
    ids=['suffixes', 'trial-list', 'revised-list'],
)
def test_plural_words_find_records_that_only_contain_their_singulars(forms: str, singulars: str) -> None:
    index = opened(MemoryStore(Database('forms')), ranking=english())
    names = singulars.split()
    _ = served(index, [record(f'C{number}', name) for number, name in enumerate(names)])

    page = index.search_page(forms, mode='lexical')

    assert (page.total, {hit.record.payload['label'] for hit in page.hits}) == (len(names), set(names))
    assert page.words_searched == (*forms.split(), *names)


def test_protected_and_ineligible_words_do_not_search_other_spellings() -> None:
    index = opened(MemoryStore(Database('protected')), ranking=english())
    _ = served(index, [record('C1', 'AIDS'), record('C2', 'lens'), record('C3', 'aid'), record('C4', 'len')])

    words = 'AIDS SARS lens KRAS HRAS NRAS media data glass census iris købs abc2s oxs'
    page = index.search_page(words, mode='lexical')
    singular = index.search_page('aid', mode='lexical')

    assert page.words_searched == tuple(words.lower().split())
    assert {hit.record.key for hit in page.hits} == {'C1', 'C2'}
    assert (singular.words_searched, [hit.record.key for hit in singular.hits]) == (('aid',), ['C3'])


# The frozen public spellings. Keep this table independent of the production rule.
FROZEN_FORMS = {
    'aches': 'ache',
    'aliases': 'alias',
    'alveoli': 'alveolus',
    'analyses': 'analysis',
    'anastomoses': 'anastomosis',
    'apices': 'apex',
    'aponeuroses': 'aponeurosis',
    'appendices': 'appendix',
    'atlases': 'atlas',
    'atria': 'atrium',
    'axes': 'axis',
    'bacilli': 'bacillus',
    'backaches': 'backache',
    'bacteria': 'bacterium',
    'biases': 'bias',
    'bronchi': 'bronchus',
    'bullae': 'bulla',
    'bursae': 'bursa',
    'buses': 'bus',
    'calculi': 'calculus',
    'calories': 'calorie',
    'calves': 'calf',
    'calyces': 'calyx',
    'catalyses': 'catalysis',
    'cirrhoses': 'cirrhosis',
    'condylomata': 'condyloma',
    'conjunctivae': 'conjunctiva',
    'consortia': 'consortium',
    'cortices': 'cortex',
    'crises': 'crisis',
    'criteria': 'criterion',
    'dermatoses': 'dermatosis',
    'diagnoses': 'diagnosis',
    'diatheses': 'diathesis',
    'earaches': 'earache',
    'echoes': 'echo',
    'emboli': 'embolus',
    'epiphyses': 'epiphysis',
    'exostoses': 'exostosis',
    'fetuses': 'fetus',
    'fibromatoses': 'fibromatosis',
    'foci': 'focus',
    'focuses': 'focus',
    'fungi': 'fungus',
    'ganglia': 'ganglion',
    'gases': 'gas',
    'glomeruli': 'glomerulus',
    'granulomata': 'granuloma',
    'halves': 'half',
    'headaches': 'headache',
    'helices': 'helix',
    'hemangiomata': 'hemangioma',
    'humeri': 'humerus',
    'hydrolyses': 'hydrolysis',
    'hyphae': 'hypha',
    'hypotheses': 'hypothesis',
    'indices': 'index',
    'keratoses': 'keratosis',
    'kilocalories': 'kilocalorie',
    'knives': 'knife',
    'laminae': 'lamina',
    'larvae': 'larva',
    'leaves': 'leaf',
    'leiomyomata': 'leiomyoma',
    'lenses': 'lens',
    'leptomeninges': 'leptomeninx',
    'loci': 'locus',
    'matrices': 'matrix',
    'meatuses': 'meatus',
    'meninges': 'meninx',
    'metastases': 'metastasis',
    'micronuclei': 'micronucleus',
    'mitochondria': 'mitochondrion',
    'mitoses': 'mitosis',
    'mosquitoes': 'mosquito',
    'movies': 'movie',
    'mucopolysaccharidoses': 'mucopolysaccharidosis',
    'mucosae': 'mucosa',
    'mycoses': 'mycosis',
    'necroses': 'necrosis',
    'nevi': 'nevus',
    'niches': 'niche',
    'nuclei': 'nucleus',
    'nucleoli': 'nucleolus',
    'octopuses': 'octopus',
    'orthoses': 'orthosis',
    'papillae': 'papilla',
    'paraganglia': 'paraganglion',
    'parentheses': 'parenthesis',
    'pathogeneses': 'pathogenesis',
    'petechiae': 'petechia',
    'phalanges': 'phalanx',
    'phenomena': 'phenomenon',
    'plexi': 'plexus',
    'plexuses': 'plexus',
    'potatoes': 'potato',
    'prognoses': 'prognosis',
    'prostheses': 'prosthesis',
    'psychoses': 'psychosis',
    'scapulae': 'scapula',
    'sequelae': 'sequela',
    'sera': 'serum',
    'sinuses': 'sinus',
    'spermatozoa': 'spermatozoon',
    'staphylococci': 'staphylococcus',
    'statuses': 'status',
    'stenoses': 'stenosis',
    'sterna': 'sternum',
    'stigmata': 'stigma',
    'stimuli': 'stimulus',
    'stomachaches': 'stomachache',
    'stomata': 'stoma',
    'streptococci': 'streptococcus',
    'sulci': 'sulcus',
    'synopses': 'synopsis',
    'syntheses': 'synthesis',
    'testes': 'testis',
    'thoraces': 'thorax',
    'thrombi': 'thrombus',
    'thromboses': 'thrombosis',
    'ties': 'tie',
    'tomatoes': 'tomato',
    'toothaches': 'toothache',
    'trabeculae': 'trabecula',
    'troches': 'troche',
    'varices': 'varix',
    'vertebrae': 'vertebra',
    'vertices': 'vertex',
    'villi': 'villus',
}


@pytest.fixture(scope='module')
def rule_index() -> SemanticIndex:
    index = opened(MemoryStore(Database('frozen-rule')), ranking=english())
    _ = served(index, [record('C1', 'unrelated')])
    return index


@pytest.mark.parametrize(('plural', 'singular'), FROZEN_FORMS.items(), ids=FROZEN_FORMS)
def test_frozen_list_names_the_singular_for_every_entry(rule_index: SemanticIndex, plural: str, singular: str) -> None:
    assert rule_index.search_page(plural, mode='lexical').words_searched == (plural, singular)


@pytest.mark.parametrize(
    ('words', 'additions'),
    [
        ('aids hras kras lens lives nras sars', ()),
        (
            'acoustics aerobics aesthetics analytics athletics biomechanics biometrics biostatistics calisthenics '
            'ceramics demographics diagnostics dietetics electronics energetics ergonomics forensics graphics '
            'gymnastics linguistics logistics mechanics obstetrics optics pharmaceutics politics psychometrics '
            'robotics semantics therapeutics',
            (),
        ),
        (
            'pharmacogenomics cybernetics thermodynamics astrophysics bioinformatics ethnomathematics '
            'pediatrics bioethics orthodontics orthopedics orthopaedics',
            (),
        ),
        ('as oxs købs abc2s glass census iris cell pneumoniae cerevisiae uteri pylori dogmata data media', ()),
        ('retroviruses micrometastases', ('retrovirus', 'micrometastasis')),
        ('bodies classes boxes branches brushes cars', ('body', 'class', 'box', 'branch', 'brush', 'car')),
        (
            'statistics characteristics clinics chemotherapeutics diabetes pancreas diseases responses',
            ('statistic', 'characteristic', 'clinic', 'chemotherapeutic', 'diabete', 'pancrea', 'disease', 'response'),
        ),
    ],
    ids=['protected', 'field-names', 'field-suffixes', 'guards', 'special-suffixes', 'regular-suffixes', 'regular-s'],
)
def test_frozen_rules_leave_only_the_specified_words_alone(
    rule_index: SemanticIndex, words: str, additions: tuple[str, ...]
) -> None:
    assert rule_index.search_page(words, mode='lexical').words_searched == (*words.split(), *additions)


@pytest.mark.parametrize(
    ('plural', 'singulars'),
    [
        ('tuberculoses', ('tuberculosis', 'tuberculose')),
        ('paralyses', ('paralysis',)),
        ('scleroses', ('sclerosis', 'sclerose')),
        ('neuroses', ('neurosis', 'neurose')),
        ('dialyses', ('dialysis',)),
        ('doses', ('dose',)),
        ('hexoses', ('hexosis', 'hexose')),
        ('theses', ('thesis', 'these')),
    ],
)
def test_amended_suffixes_search_the_expected_forms_in_order(plural: str, singulars: tuple[str, ...]) -> None:
    index = opened(MemoryStore(Database('amended-suffixes')), ranking=english())
    _ = served(index, [record(name, name) for name in (plural, *singulars)])

    page = index.search_page(plural, mode='lexical')

    assert page.words_searched == (plural, *singulars)
    assert page.hits[0].record.key == plural
    assert {hit.record.key for hit in page.hits} == {plural, *singulars}


def test_amended_suffixes_defer_to_listed_and_compound_forms(rule_index: SemanticIndex) -> None:
    query = 'diagnoses retroviruses micrometastases neuroses scleroses'

    page = rule_index.search_page(query, mode='lexical')

    assert page.words_searched == (
        *query.split(),
        'diagnosis',
        'retrovirus',
        'micrometastasis',
        'neurosis',
        'neurose',
        'sclerosis',
        'sclerose',
    )


@pytest.mark.parametrize(('count', 'left_out', 'appended'), [(63, 0, ('cell',)), (64, 0, ()), (65, 1, ())])
def test_typed_words_and_repeats_get_the_64_slots_before_expansion(
    count: int, left_out: int, appended: tuple[str, ...]
) -> None:
    index = opened(MemoryStore(Database('limit')), ranking=english())
    _ = served(index, [record('C1', 'cell'), record('C2', 'body'), record('C3', 'lesions')])
    first = ('cells', 'bodies', 'cells', *(f'w{number}' for number in range(61)))
    typed = (*first, 'lesions')[:count]

    page = index.search_page(' '.join(typed), mode='lexical')

    assert (page.words_searched, page.words_not_searched) == ((*typed[:64], *appended), left_out)
    assert [hit.record.key for hit in page.hits] == (['C1'] if appended else [])


def test_amended_suffixes_give_the_last_free_word_slot_to_the_is_form() -> None:
    typed = ('scleroses', 'bodies', *(f'w{number}' for number in range(61)))
    index = opened(MemoryStore(Database('last-slot')), ranking=english())
    _ = served(index, [record('is', 'sclerosis'), record('e', 'sclerose'), record('later', 'body')])

    page = index.search_page(' '.join(typed), mode='lexical')

    assert (page.words_searched, page.words_not_searched) == ((*typed, 'sclerosis'), 0)
    assert (page.total, [hit.record.key for hit in page.hits]) == (1, ['is'])


def test_40_typed_plurals_leave_room_for_only_the_first_24_singulars() -> None:
    singular_names = (
        'zebra yak wombat toad snail shark seal quail puma otter '
        'newt mole mink llama lizard lemur koala iguana hyena hare '
        'goat frog ferret cat dog camel boar bear bat ant '
        'bean carrot date fig grape lemon melon olive pear plum'
    )
    singulars = singular_names.split()
    typed = tuple(f'{word}s' for word in singulars)
    index = opened(MemoryStore(Database('room')), ranking=english())
    _ = served(index, [record('included', 'cat'), record('omitted', 'dog'), record('typed', 'plums')])

    page = index.search_page(' '.join(typed), mode='lexical')

    assert {hit.record.key for hit in page.hits} == {'included', 'typed'}
    assert (page.words_searched, page.words_not_searched) == ((*typed, *singulars[:24]), 0)


@pytest.mark.parametrize(('query', 'keys'), [(' \t\n ', []), (' ++ ', ['C1'])], ids=['blank', 'punctuation-only'])
def test_an_opted_in_query_without_words_reports_an_empty_word_list(query: str, keys: list[str]) -> None:
    index = opened(MemoryStore(Database('no-words')), ranking=english())
    _ = served(index, [record('C1', '++')])

    page = index.search_page(query, mode='lexical')

    assert (page.total, [hit.record.key for hit in page.hits]) == (len(keys), keys)
    assert page.words_searched == ()


def test_the_page_json_keeps_ordered_unique_additions_and_reads_older_answers() -> None:
    index = opened(MemoryStore(Database('page')), ranking=english())
    _ = served(index, [record('C1', 'cell box body')])
    # One singular is already typed and one plural is typed twice. The long word does not occupy a slot.
    page = index.search_page(f'Boxes, cells boxes cell bodies {"x" * (LONGEST_WORD + 1)}', mode='lexical')

    encoded = json.loads(json.dumps(page.to_dict()))
    assert (encoded['words_searched'], encoded['words_not_searched']) == (
        ['boxes', 'cells', 'boxes', 'cell', 'bodies', 'box', 'body'],
        1,
    )
    assert Page.from_dict(encoded) == page
    del encoded['words_searched']  # A page sent by 1.0.0 had no such key.
    assert Page.from_dict(encoded).words_searched is None


def test_a_page_constructed_with_only_the_release_arguments_has_no_word_list() -> None:
    manifest = built(opened(MemoryStore(Database('legacy-page'))))

    page = Page(hits=(), total=0, window=None, words_not_searched=0, manifest=manifest)

    assert page.words_searched is None
    assert page.to_dict()['words_searched'] is None


def test_default_and_explicit_off_keep_the_release_ranking_identity() -> None:
    expected = b'{"fusion":1,"lexical_weight":0.3,"store":"custom","vector_weight":0.7,"words":"words-2"}'
    assert Ranking().identity('custom').encode() == expected
    assert Ranking(plurals='off').identity('custom').encode() == expected
    assert json.loads(english().identity('custom')) == {**json.loads(expected), 'plurals': 'english_v1'}


@pytest.mark.parametrize('bad', ['english_v2', None], ids=['unknown-name', 'null'])
def test_an_unknown_plural_policy_is_refused(bad: object) -> None:
    with pytest.raises(ValueError, match='plurals'):
        _ = Ranking(plurals=cast('Any', bad))


@pytest.mark.parametrize('mode', ['lexical', 'vector', 'hybrid'])
def test_modes_unaffected_by_the_option_have_the_same_page_json(mode: Mode) -> None:
    store = MemoryStore(Database('unchanged'))
    default = opened(store)
    _ = served(default, [record('A', 'cell'), record('B', 'cells in tissue'), record('C', 'tissue')])
    ranking = Ranking(plurals='off') if mode == 'lexical' else english()
    other = opened(store, ranking=ranking)

    baseline = default.search_page('cells', mode=mode).to_dict()
    actual = other.search_page('cells', mode=mode).to_dict()

    assert baseline['words_searched'] is None
    assert json.dumps(actual).encode() == json.dumps(baseline).encode()


@pytest.mark.parametrize('lexical', [None, {'hit_at_5': 1, 'mrr_at_10': 0}], ids=['missing', 'zero'])
def test_an_opted_in_evaluation_set_needs_a_positive_lexical_floor(lexical: dict[str, float] | None) -> None:
    index = opened(MemoryStore(Database('set')))
    content = document(index, asked('cells', 'C1'))
    content['ranking']['plurals'] = 'english_v1'
    if lexical is not None:
        content['floors']['lexical'] = lexical

    with pytest.raises(EvaluationSetError, match=r'floors\.lexical') as refused:
        _ = read_set(json.dumps(content).encode())

    assert refused.value.code == 'invalid_evaluation_set'


def test_an_evaluation_set_for_the_off_ranking_still_refuses_a_lexical_floor() -> None:
    index = opened(MemoryStore(Database('off-set')), ranking=Ranking(plurals='off'))
    content = document(index, asked('cells', 'C1'))
    _ = read_set(json.dumps(content).encode())
    content['floors']['lexical'] = {'hit_at_5': 1, 'mrr_at_10': 1}

    with pytest.raises(EvaluationSetError) as refused:
        _ = read_set(json.dumps(content).encode())

    assert refused.value.code == 'invalid_evaluation_set'


def test_a_programmatic_evaluation_set_refuses_a_malformed_ranking_as_an_evaluation_error() -> None:
    index = opened(MemoryStore(Database('malformed-ranking')))
    content = document(index, asked('cells', 'C1'))
    valid = read_set(json.dumps(content).encode())

    with pytest.raises(EvaluationSetError) as refused:
        _ = replace(valid, ranking='{"plurals":')

    assert refused.value.code == 'invalid_evaluation_set'


@pytest.mark.parametrize(('hit', 'mrr', 'passed'), [(0.5, 0.5, True), (0.75, 0.5, False), (0.5, 0.75, False)])
def test_an_opted_in_build_needs_its_own_passing_lexical_evaluation_to_serve(
    hit: float, mrr: float, passed: bool
) -> None:
    store = MemoryStore(Database('admission'))
    default = opened(store)
    index = opened(store, ranking=english())
    build = built(default, [record('C1', 'cell')], kind='production').build_id
    queries = (asked('cells', 'C1'), asked('clouds', 'C1'))
    assert default.evaluate(build, read_set(json.dumps(document(default, *queries)).encode()))['passed'] is True
    _ = default.activate(build)
    with pytest.raises(IndexEvaluationError) as refused:
        _ = index.search_page('cells', mode='lexical')
    assert refused.value.code == 'evaluation_required'
    content = document(index, *queries)
    content['floors']['lexical'] = floor = {'hit_at_5': hit, 'mrr_at_10': mrr}

    report: Any = index.evaluate(build, read_set(json.dumps(content).encode()))

    assert report['floors']['lexical'] == floor
    assert [one['first_expected_rank'] for one in report['results']['lexical']['queries']] == [1, None]
    assert report['passed'] is passed
    assert index.list_builds()[0].admitted is passed


def production_cell(index: SemanticIndex, key: str, **set_options: object) -> str:
    build = built(index, [record(key, 'cell')], kind='production').build_id
    content = document(index, asked('cells', key), **set_options)
    assert index.evaluate(build, read_set(json.dumps(content).encode()))['passed'] is True
    return build


def test_readiness_activation_and_rollback_refuse_admission_for_the_off_ranking() -> None:
    store = MemoryStore(Database('off-admission'))
    default, index = opened(store), opened(store, ranking=english())
    previous = production_cell(default, 'first')
    _ = default.activate(previous)
    current = production_cell(default, 'second')

    with pytest.raises(IndexEvaluationError, match=previous) as readiness:
        _ = index.verify_active()
    with pytest.raises(IndexEvaluationError, match=current) as activation:
        _ = index.activate(current)
    assert default.verify_active().manifest.build_id == previous

    _ = default.activate(current)
    with pytest.raises(IndexEvaluationError, match=previous) as rollback:
        _ = index.rollback(current)

    assert {error.value.code for error in (readiness, activation, rollback)} == {'evaluation_required'}
    assert default.verify_active().manifest.build_id == current


def test_readiness_activation_and_rollback_accept_admission_for_the_opted_in_ranking() -> None:
    index = opened(MemoryStore(Database('opted-in-admission')), ranking=english())
    floors = {mode: {'hit_at_5': 1, 'mrr_at_10': 1} for mode in ('lexical', 'vector', 'hybrid')}
    previous = production_cell(index, 'first', floors=floors)
    assert index.activate(previous).manifest.build_id == previous
    current = production_cell(index, 'second', floors=floors)

    assert index.activate(current).manifest.build_id == current
    assert index.verify_active().manifest.build_id == current
    assert index.rollback(current).manifest.build_id == previous
    assert index.verify_active().manifest.build_id == previous


def test_a_sample_can_serve_the_opted_in_ranking_without_an_evaluation() -> None:
    index = opened(MemoryStore(Database('sample-admission')), ranking=english())
    build = built(index, [record('C1', 'cell')])

    assert index.activate(build.build_id).manifest == build
    assert index.verify_active().manifest == build
    assert not index.list_builds()[0].reports
    page = index.search_page('cells', mode='lexical')
    assert [hit.record.key for hit in page.hits] == ['C1']


@pytest.fixture
def operator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Operator]:
    yield from installed(Operator(tmp_path), monkeypatch)


def test_deployment_can_enable_plurals_without_repeating_the_default_weights(operator: Operator, tsi: Tsi) -> None:
    index = opened(SqliteStore(operator.etc / 'index.sqlite3'))
    build = built(index, [record('C1', 'cell')]).build_id
    file = operator.deployment(sources=None)
    before = tsi('binding', file, build).succeeded()
    with (operator.etc / 'deployment.toml').open('a') as deployment:
        _ = deployment.write('[ranking]\nplurals = "english_v1"\n')

    after = tsi('binding', file, build).succeeded()

    assert after == {**before, 'ranking': {**before['ranking'], 'plurals': 'english_v1'}}


def test_deployment_enables_plurals_in_only_the_lexical_ranking_of_compare(operator: Operator, tsi: Tsi) -> None:
    index = opened(SqliteStore(operator.etc / 'index.sqlite3'))
    first, aside = FIRST[0], ASIDE[0]
    build = built(index, [record(first, 'cell'), record(aside, 'body'), record('A0', 'tree')]).build_id
    queries = [asked('cells', first), asked('bodies', aside)]
    questions = {'format': 1, 'version': 'plurals', 'sources': [SOURCE], 'queries': queries}
    _ = (operator.work / 'questions.json').write_text(json.dumps(questions))
    file = operator.deployment(sources=None, ranking=(0.3, 0.7))
    before = tsi('compare', file, build, '--questions', 'questions.json', '--final').succeeded()
    with (operator.etc / 'deployment.toml').open('a') as deployment:
        _ = deployment.write('plurals = "english_v1"\n')

    after = tsi('compare', file, build, '--questions', 'questions.json', '--final').succeeded()

    assert after['ranking'] == {**before['ranking'], 'plurals': 'english_v1'}
    assert [row['ranks']['lexical'] for row in before['answers']] == [None, None]
    assert [row['ranks']['lexical'] for row in after['answers']] == [1, 1]
    for old, new in zip(before['answers'], after['answers'], strict=True):
        assert {name: rank for name, rank in new['ranks'].items() if name != 'lexical'} == {
            name: rank for name, rank in old['ranks'].items() if name != 'lexical'
        }
