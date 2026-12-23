"""Counts of judged-query sources for issue #85, step 1. The definitions and expected numbers are in README.md.

Prints numbers only, never pairs. Python 3.10+, standard library only.

python3 -I count_sources.py synonyms   <concepts.jsonl>
python3 -I count_sources.py gloss      <concepts.jsonl>
python3 -I count_sources.py cadsr      <concepts.jsonl> <cadsr state directory>
python3 -I count_sources.py mondo      <concepts.jsonl> <mondo_exactmatch_ncit.sssom.tsv>
python3 -I count_sources.py medmentions <concepts.jsonl> <corpus_pubtator.txt.gz> <nci_code_cui_map_202402.dat>
python3 -I count_sources.py mapsets    <concepts.jsonl>        (reads the public EVS REST API)
python3 -I count_sources.py hpo        <hp.obo>
"""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
import sys
import time
import urllib.request


def norm(text):
    """Lower case, runs of a-z and 0-9 joined by one space. Every other character separates words."""
    return ' '.join(re.findall(r'[a-z0-9]+', text.lower()))


def has_word(text):
    """At least three letters in a row, so that bare numbers and short codes are left out."""
    return re.search('[a-z]{3}', text) is not None


def query_length(text):
    return 2 <= len(text.split()) <= 8


def shares_no_word(text, names):
    return not set(text.split()) & set(' '.join(names).split())


class Ncit:
    """The active concepts: P310 (Concept_Status) contains neither 'Retired' nor 'Obsolete'."""

    def __init__(self, path):
        self.preferred = {}  # code -> normalised P108
        self.names = {}  # code -> {normalised name: {term sources}}; the preferred name has the source 'PREF'
        self.gloss = {}  # code -> definitions with the source NCI-GLOSS (P325)
        self.definitions = {}  # code -> all other definitions (P97 and P325)
        self.retired = 0
        with open(path, encoding='utf-8') as lines:
            for line in lines:
                self._add(json.loads(line))
        self.owners = defaultdict(set)  # normalised name -> codes of the active concepts that have it
        for code, names in self.names.items():
            for name in names:
                self.owners[name].add(code)

    def _add(self, record):
        names, gloss, other, status, preferred = defaultdict(set), [], [], '', ''
        for item in record['annotations']:
            kind, value = item['code'], item['value']
            qualifiers = {q['code']: q['value'] for group in item.get('axioms') or [] for q in group}
            if kind == 'P108':
                preferred = norm(value)
                names[preferred].add('PREF')
            elif kind == 'P90':
                names[norm(value)].add(qualifiers.get('P384'))
            elif kind == 'P310':
                status += value
            elif kind == 'P97':
                other.append(value)
            elif kind == 'P325':
                (gloss if qualifiers.get('P378') == 'NCI-GLOSS' else other).append(value)
        if 'Retired' in status or 'Obsolete' in status:
            self.retired += 1
            return
        code = record['code']
        self.preferred[code], self.names[code] = preferred, dict(names)
        self.definitions[code] = other
        if gloss:
            self.gloss[code] = gloss


def synonyms(ncit):
    print('active concepts', len(ncit.names), '| retired or obsolete', ncit.retired)
    by_source = Counter()
    for names in ncit.names.values():
        by_source.update(set().union(*names.values()) - {'PREF'})
    print('concepts with a caDSR synonym', by_source['caDSR'])
    pairs = [
        (name, code)
        for code, names in ncit.names.items()
        for name in names
        if name != ncit.preferred[code] and usable_name(ncit, name)
    ]
    report_held_out(ncit, 'all synonyms', pairs)
    for source in ('caDSR', 'GDC', 'NCI-GLOSS', 'CTRP', 'PCDC', 'CDISC', 'FDA', 'NICHD'):
        report_held_out(ncit, f'only from {source}', only_from(ncit, source))


def usable_name(ncit, name):
    return len(ncit.owners[name]) == 1 and has_word(name) and query_length(name)


def only_from(ncit, source):
    """Names that no other source and no preferred name of the same concept gives."""
    return [
        (name, code)
        for code, names in ncit.names.items()
        for name, sources in names.items()
        if sources == {source} and usable_name(ncit, name)
    ]


def report_held_out(ncit, label, pairs):
    apart = sum(shares_no_word(name, [n for n in ncit.names[code] if n != name]) for name, code in pairs)
    print(label, '| pairs', len(pairs), '| codes', len({c for _, c in pairs}), '| no shared word', apart)


def gloss(ncit):
    """Definitions, then lay terms. Only the first NCI-GLOSS definition of a concept is used."""
    kept = near_copies = 0
    for code, texts in ncit.gloss.items():
        text = norm(texts[0])
        words = set(text.split())
        if any(f' {name} ' in f' {text} ' for name in ncit.names[code] if len(name) > 2):
            continue
        if any(overlap(words, set(norm(d).split())) > 0.6 for d in ncit.definitions[code]):
            near_copies += 1
        elif 5 <= len(text.split()) <= 40:
            kept += 1
    print('NCI-GLOSS definitions', sum(map(len, ncit.gloss.values())), '| codes', len(ncit.gloss))
    print('usable definitions', kept, '| dropped as near copies', near_copies)
    report_held_out(ncit, 'lay terms (only from NCI-GLOSS)', only_from(ncit, 'NCI-GLOSS'))


def overlap(one, other):
    return len(one & other) / max(1, len(one | other))


def lines_of(path):
    with open(path, encoding='utf-8') as lines:
        yield from map(json.loads, lines)


def cadsr(ncit, state):
    state = Path(state)
    concepts = defaultdict(set)  # (value meaning id, version) -> {(code, is it NCIt)}
    for row in lines_of(state / 'concept_usage.jsonl'):
        if row['role'] == 'value meaning':
            concepts[tuple(row['item'])].add((row['code'], row['ncit']))
    kinds, code_of, pairs = Counter(), {}, set()
    for row in lines_of(state / 'value_meanings.jsonl'):
        key = (row['VMPUBLICID'], row['VMVERSION'])
        used = concepts.get(key)
        if not used:
            kinds['no concept'] += 1
        elif not all(is_ncit for _, is_ncit in used):
            kinds['another code system'] += 1
        elif len(used) > 1:
            kinds['several concepts'] += 1
        else:
            kinds['one NCIt concept'] += 1
            code = next(iter(used))[0]
            if code in ncit.names:
                code_of[key] = code
                pairs.add((norm(row.get('VALUEMEANING') or ''), code))
            else:
                kinds['.. of which not active'] += 1
    for row in lines_of(state / 'permissible_values.jsonl'):
        code = code_of.get((row.get('VMPUBLICID'), row.get('VMVERSION')))
        if code:
            pairs.add((norm(row['VALIDVALUE']), code))
    print('value meanings', dict(kinds))
    report_new(ncit, 'caDSR', {pair for pair in pairs if has_word(pair[0])})


def report_new(ncit, label, pairs):
    """The "new" filter: first drop names of the concept itself, then names of any other active concept."""
    own = {(text, code) for text, code in pairs if text in ncit.names[code]}
    other = {(text, code) for text, code in pairs - own if text in ncit.owners}
    new = pairs - own - other
    short = {pair for pair in new if query_length(pair[0])}
    apart = sum(shares_no_word(text, ncit.names[code]) for text, code in short)
    print(label, '| distinct', len(pairs), '| a name of the concept', len(own), '| a name of another', len(other))
    print('  new', len(new), '| new, 2-8 words', len(short), '| codes', len({c for _, c in short}), end=' ')
    print('| no shared word', apart)


def mondo(ncit, path):
    """Rows, not distinct pairs, and no limit on length."""
    counts = Counter()
    with open(path, encoding='utf-8') as lines:
        for line in lines:
            if not line.startswith('MONDO:'):
                continue
            fields = line.rstrip('\n').split('\t')
            label, code = norm(fields[1]), fields[3].split(':')[1]
            counts['rows'] += 1
            if code not in ncit.names:
                counts['not active'] += 1
            elif label in ncit.names[code]:
                counts['a name of the concept'] += 1
            elif label in ncit.owners:
                counts['a name of another'] += 1
            else:
                counts['new'] += 1
    print('Mondo', dict(counts))


def medmentions(ncit, corpus, cui_map):
    codes_of = defaultdict(set)
    with open(cui_map, encoding='utf-8', errors='replace') as lines:
        for line in lines:
            fields = line.split('|')
            if fields[0] in ncit.names:
                codes_of[fields[1].strip()].add(fields[0])
    mentions = with_code = 0
    pairs = set()
    with gzip.open(corpus, 'rt', encoding='utf-8') as lines:
        for line in lines:
            fields = line.rstrip('\n').split('\t')
            if len(fields) != 6:
                continue
            mentions += 1
            cui = fields[5].replace('UMLS:', '')
            if cui in codes_of:
                with_code += 1
                pairs.add((norm(fields[3]), cui))
    changed = {
        (text, cui)
        for text, cui in pairs
        if has_word(text) and not any(text in ncit.names[code] for code in codes_of[cui])
    }
    new = {(text, cui) for text, cui in changed if text not in ncit.owners}
    short = {(text, cui) for text, cui in new if query_length(text)}
    print('MedMentions mentions', mentions, '| with an NCIt code', with_code, '| distinct (text, CUI)', len(pairs))
    print('  not a name of the concept', len(changed), '| new', len(new), end=' ')
    print('| new, 2-8 words', len(short), '| CUIs', len({cui for _, cui in short}))


def mapsets(ncit):
    """Only rows of the type 'Has Synonym'. Not limited in length."""
    for name in ('NCIt_Maps_To_GDC', 'NCIt_Maps_To_ICDO3', 'NCIt_Maps_To_MedDRA'):
        rows, start, total = [], 0, 1
        while start < total:
            address = f'https://api-evsrest.nci.nih.gov/api/v1/mapset/{name}/maps?pageSize=1000&fromRecord={start}'
            request = urllib.request.Request(address, headers={'User-Agent': 'generic-client/1.0'})
            with urllib.request.urlopen(request, timeout=60) as answer:
                page = json.load(answer)
            total = page['total']
            rows += page.get('maps', [])
            start += 1000
            time.sleep(0.3)
        print(name, 'rows', total, Counter(row.get('type') for row in rows).most_common(4))
        report_new(ncit, name, {
            (norm(row.get('targetName') or ''), row['sourceCode'])
            for row in rows
            if row.get('type') == 'Has Synonym' and row['sourceCode'] in ncit.names
        })


def hpo(path):
    """EXACT synonyms of the type layperson that equal no other name of their term. Occurrences, not distinct pairs.

    As in the original, a [Typedef] after the last term overwrites that term's name; the effect is one term at most.
    """
    terms, term = {}, None
    with open(path, encoding='utf-8') as lines:
        for line in map(str.rstrip, lines):
            if line == '[Term]':
                term = {'name': '', 'lay': [], 'other': [], 'obsolete': False}
            elif line.startswith('id: HP:'):
                terms[line[4:]] = term
            elif line.startswith('name:') and term is not None:
                term['name'] = line[6:]
            elif line.startswith('is_obsolete'):
                term['obsolete'] = True
            elif line.startswith('synonym:'):
                text, scope, kind = re.match(r'synonym: "(.*?)" (\w+) ?(\w*)', line).groups()
                term['lay' if kind == 'layperson' and scope == 'EXACT' else 'other'].append(text)
    active = [t for t in terms.values() if not t['obsolete']]
    kept = []
    for t in active:
        names = [norm(n) for n in [*t['other'], t['name']]]
        kept += [(norm(text), t['name'], names) for text in t['lay'] if norm(text) not in names]
    apart = sum(shares_no_word(text, names) for text, _, names in kept)
    print('HPO active terms', len(active), '| layperson synonyms', len(kept), end=' ')
    print('| terms', len({name for _, name, _ in kept}), '| no shared word', apart)


if __name__ == '__main__':
    command, *paths = sys.argv[1:]
    if command == 'hpo':
        hpo(*paths)
    else:
        count = {
            'synonyms': synonyms, 'gloss': gloss, 'cadsr': cadsr,
            'mondo': mondo, 'medmentions': medmentions, 'mapsets': mapsets,
        }[command]
        count(Ncit(paths[0]), *paths[1:])
