"""Singular alternatives for English queries, independent of the stored word analyser."""

from __future__ import annotations

from itertools import chain

__all__ = ['append_singulars']

# The rules and tables below belong to english_v1. A change needs a different ranking identity.
_PROTECTED = frozenset(('aids', 'hras', 'kras', 'lens', 'lives', 'nras', 'sars'))
_FIELD_ENDINGS = (
    'omics',
    'netics',
    'dynamics',
    'physics',
    'informatics',
    'mathematics',
    'iatrics',
    'ethics',
    'odontics',
    'pedics',
    'paedics',
)
_FIELDS = frozenset(
    (
        'acoustics',
        'aerobics',
        'aesthetics',
        'analytics',
        'athletics',
        'biomechanics',
        'biometrics',
        'biostatistics',
        'calisthenics',
        'ceramics',
        'demographics',
        'diagnostics',
        'dietetics',
        'electronics',
        'energetics',
        'ergonomics',
        'forensics',
        'graphics',
        'gymnastics',
        'linguistics',
        'logistics',
        'mechanics',
        'obstetrics',
        'optics',
        'pharmaceutics',
        'politics',
        'psychometrics',
        'robotics',
        'semantics',
        'therapeutics',
    )
)
_SHORTEST = 4
_SHORTEST_AMBIGUOUS = 6
_SINGULARS = {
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


def append_singulars(words: tuple[str, ...], limit: int) -> tuple[str, ...]:
    """Keep every typed word, then add new singulars in order while the store has room."""
    if len(words) >= limit:
        return words
    held = set(words)
    added: list[str] = []
    for one in chain.from_iterable(map(_singulars, words)):
        if one not in held:
            held.add(one)
            added.append(one)
            if len(words) + len(added) == limit:
                break
    return (*words, *added)


def _singulars(word: str) -> tuple[str, ...]:
    if _is_kept_as_typed(word):
        return ()
    if word in _SINGULARS:
        return (_SINGULARS[word],)
    if word.endswith('viruses'):
        return (word[:-2],)
    if word.endswith('metastases'):
        return (word[:-2] + 'is',)
    return _unlisted_singulars(word)


def _is_kept_as_typed(word: str) -> bool:
    return len(word) < _SHORTEST or not word.isascii() or not word.isalpha() or word in _PROTECTED


def _unlisted_singulars(word: str) -> tuple[str, ...]:
    if len(word) >= _SHORTEST_AMBIGUOUS:
        if word.endswith('yses'):
            return (word[:-2] + 'is',)
        if word.endswith(('oses', 'eses')):
            return word[:-2] + 'is', word[:-1]
    regular = _regular_singular(word)
    return (regular,) if regular != word else ()


def _regular_singular(word: str) -> str:
    if _is_field_name(word):
        return word
    if word.endswith('ies'):
        return word[:-3] + 'y'
    if word.endswith(('sses', 'xes', 'ches', 'shes')):
        return word[:-2]
    if _ends_in_plural_s(word):
        return word[:-1]
    return word


def _is_field_name(word: str) -> bool:
    """Whether the word names a field of study, such as genetics, which is no plural."""
    return word in _FIELDS or word.endswith(_FIELD_ENDINGS)


def _ends_in_plural_s(word: str) -> bool:
    return word.endswith('s') and word[-2] not in 'sui'
