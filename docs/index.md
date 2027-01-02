# Terminology semantic index

A search index for versioned records of any terminology, ontology or registry, with any embedding model. It finds
records by words, by meaning, or by both, and every answer names the release that it comes from.

`SemanticIndex` keeps its rules in one place, and a store holds the rows:

| Store | For | Needs |
| --- | --- | --- |
| `SqliteStore(path)` | One file on a local disk. The path is a plain one: `:memory:` is the name of a file too, and an address such as `file:/data/index.sqlite3` is refused | Nothing else |
| `PostgresStore(connect, schema, role=...)` | A schema in PostgreSQL 15 or later with pgvector 0.8 or later | A function of yours that returns a DB-API connection, and the [role](adopting.md#what-the-application-supplies) with whose rights the store works |
| `OpenSearchStore(send, prefix)` | Indexes in OpenSearch 2.19.0 or later with the k-NN plugin | A function of yours that sends one HTTP request |

The name of a `schema` has 1 to 63 of the characters `a-z`, `0-9` and `_`, and does not start with a digit. A `prefix` can also have `-`, and starts with a letter.

Search by words needs no other package. Search by meaning needs NumPy 2.5.2 or later, which the extra `index` installs.

## Installation

```bash
pip install 'terminology-semantic-index[index]'
```

Leave out `[index]` only where nothing but search by words runs, on an index that was built and activated elsewhere: every build needs an embedding provider, and a production build needs an evaluation before it can be activated, which needs NumPy. Python 3.12 or later is needed, and NumPy 2.5.2 or later for `[index]`: NumPy 2.5.0 and 2.5.1 from PyPI, which bring OpenBLAS 0.3.33, computed wrong similarities in our tests on Linux with an ARM processor, and 2.5.2 and later computed right ones. **A NumPy from elsewhere, such as conda or a Linux distribution, can bring that OpenBLAS with a newer version of NumPy too.** So before the first search by meaning in SQLite, the package looks once whether the similarities are right. If not, such a search ends with an `IndexCapabilityError`, and a search by words works. A driver for PostgreSQL, an HTTP
client and the library that runs your model are yours to choose and to install.

## Example

```python
from pathlib import Path

from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.ingest import SourceRecord, SourceRelease
from terminology_semantic_index.profile import Profile, TextKind, TextPolicy
from terminology_semantic_index.sqlite_store import SqliteStore

profile = Profile(
    kinds=(TextKind(name='name', single=True, exact=True), TextKind(name='definition')),
    policies={'colours': TextPolicy(name='name-and-definition-1')},
    attributes=('status',),
)
records = [
    SourceRecord('R', (('name', 'red'), ('definition', 'the colour of blood')), attributes={'status': ('active',)}),
    SourceRecord('G', (('name', 'green'), ('definition', 'the colour of grass')), attributes={'status': ('active',)}),
]

index = SemanticIndex(SqliteStore(Path('colours.sqlite3')), HashingEmbeddingProvider())
build = index.build(records, [SourceRelease('colours', '2026-01')], profile, kind='sample')
index.activate(build.build_id)

page = index.search_page('colour of grass', limit=1, mode='lexical')
print(page.total, page.hits[0].record.key, page.hits[0].record.release)
```

It prints `2 G 2026-01`: both records hold a word of the query, and the best one is green.

The hashing provider is for tests and development: it knows words, not their meaning. A real application passes its own
[embedding provider](#embedding-provider).

## Profile and records

A **profile** says what a build indexes:

- **`kinds`:** the kinds of text in the order of priority. For each: whether a record needs one (`required`), whether it
  can have only one (`single`), and what a text is used for: a vector (`embedded`), the search by words (`words`), and
  whether a query that equals it puts the record first (`exact`).
- **`policies`:** for each source the name that you give to the way its texts are chosen. Change the name when you
  change that way.
- **`attributes`:** the names of what a search can filter by.

A build stores its profile, so searches need none, and a changed profile affects only new builds.

A **record** is a `SourceRecord` with a key, its texts as pairs of kind and text, attributes with one or more values each,
and a payload, a dictionary that comes back with every hit. It is stored as JSON: a tuple comes back as a list, and everything else unchanged.

- With several sources in one build, each record names its `source`. The same key in two sources is two records.
- Blank texts are dropped. A text that a record repeats is stored once, under the first of its kinds; a later kind keeps
  a copy only if it has a use that no stored copy has.
- Refused with `IndexBuildError`: a record twice (but `upsert_records`, and `tsi sample` with `--records`, keep the last one), an unknown kind, attribute or source, a missing required text, a second
  text of a single kind, no text that is embedded, a payload that is no dictionary, is not JSON or has a key that is no text, a NUL character or half a surrogate
  pair in a key, a text or a value, and a key that has more than 2,048 bytes in UTF-8 together with its source.

`reconcile_pages` turns pages of a source into records and gives them only after all pages fit to one release.

## Source files

If a source offers its records as JSON, a TOML file can describe them, and you write no code for it. The
[NCIt example](https://github.com/hniedner/terminology-semantic-index/tree/main/examples/ncit) is a complete one.

```toml
format = 1
source = "colours"
key = "id"
text_policy = "colours-1"       # change this name when you change which texts are used

[[text]]                        # in the order of priority, with the keys of a kind
kind = "name"
path = "label"
required = true
exact = true

[[text]]
kind = "synonym"
path = "names[type=synonym].text"

[attributes]
status = "state"
```

```python
from terminology_semantic_index.sources import load_source, profile_of

source = load_source(Path('colours.toml'))
release = SourceRelease('colours', '2026-01')
with Path('colours.jsonl').open('rb') as lines:
    build = index.build(source.read_lines(lines, release), [release], profile_of([source]), kind='sample')
```

- **Paths** are keys joined by dots. One of them can be followed by `[]` for every entry of a list, or by `[key=text]` for the
  entries that have this text there. What is absent, null or blank gives no text; a value of another type is refused, also where a text is compared. In a list of objects, as with `names[].text`, each entry must be an object: `{"text": null}` gives no text, and an entry that is null itself is refused.
  So a wrong path gives a kind without texts and no error. The manifest of a build has in `texts` how many texts it holds of each kind, and the index
  reports `index_kinds_without_texts` with the names of the empty ones. A text that repeats one of an earlier kind is not counted again unless
  the build keeps a copy of it. For names-only word search, one copy must support both exact names and words.
  Nothing joins two fields or fills a template. If a text needs that, make the records in Python, or prepare a file of records before.
- **Optional keys:** `key_pattern` is a regular expression for the whole key. `[must_equal]` has the paths `source` and
  `release`, whose values must be those of the build.
- **Records in memory** take the same way, so that the paths and the digest of the profile stay those of the file:
  `source.read_lines((json.dumps(one).encode() for one in concepts), release)`.
- **Pages over HTTPS** need `[pages]` with `address`, `size`, `total` and `records`, and to ask for the newest release `[release]`
  with `address`, `version` and `date`. `{release}`, `{offset}` and `{size}` are filled in. An address has no user name, password or fragment.
  Either `{release}` in the address or `release` in `[must_equal]` is required. The URL relies on the server honoring and freezing the requested release. If records carry a version, use `must_equal.release` to check it.
  `source.latest_release(fetch)` gives the release, and `with source.read_pages(release, fetch) as records` the records.
  `fetch` is your function: it gets an address and returns the bytes, so proxies, credentials, certificates, time limits
  and retries are yours.
- **What does not fit is refused:** a mistake in the file with `ConfigurationError`, which names the key, and a record or page with
  `IngestError`, which names the path and the record.
- **A file is as trusted as code**, because it names addresses. Never take it from a user of the search.
- **Lines have no end mark:** a file that was cut off between two lines looks complete. Compare its digest or the number of
  records with what the source states.

## Builds

An operator can do all of this with the command [`tsi`](command.md).

| Operation | What it does |
| --- | --- |
| `build` | Embeds and stores records as a new build. It is complete, but not active. One that fails is discarded, unless the store cannot note that, such as on a [full disk](operations.md#space-and-time) or a lost server: then it stays as `building` until `discard_build` |
| `rebuild` | Embeds the stored records of a build again, for example with another model |
| `upsert_records` | Adds records to the active sample or replaces them there, and activates the result. Of several given records with one key the last one counts. If no sample of the same release is active, the given records alone become the new active sample |
| `activate` | Serves a build from now on and keeps the builds that were active last, one by default |
| `rollback` | Leaves the active build, which is its argument, and serves the one before it |
| `discard_build` | Marks a build that is neither active nor kept as discarded and attempts to delete its rows. If deletion fails, `index_build_removal_pending` reports it and `list_builds()` still lists the build. SQLite can clean up a dead builder on the next build; PostgreSQL and OpenSearch report `index_build_unfinished` instead |
| `list_builds` | Every build with its state and evaluations. `admitted` says whether the build has the evaluation that it needs under the ranking of this index. It does not look at the state or the model. A build of another [rule for words](design.md#rules-for-every-store) never is. A sample needs no evaluation, so any other sample is admitted, and still never takes the place of a production build |

**An activation deletes complete builds that it does not keep.** A sample activation, including `upsert_records`, keeps complete
production builds that have never been active. They take space until a production build is activated or they are discarded with
`discard_build`. A 1.0.x process on the same collection still deletes them. A production activation still supersedes other complete
builds that it does not keep, also those that wait for evaluation. Activating the already active build changes nothing; a smaller
`keep` takes effect only at the next switch.

A build is for `production`, unless you call it a `sample` with `kind='sample'`. A production build needs an [evaluation](#evaluation) that it passed with the ranking
in use. A sample needs none, so it never takes the place of a production build: `activate` and `upsert_records` refuse it, and
a rollback from a production build does not go to a sample. Keep samples in a collection of their own.

All builds of a collection hold the same set of sources. Builds and changes can come from several processes: only one of two
competing changes wins, and the other one is checked again.

## Evaluation

An evaluation asks a build questions of which you know the answers, and compares the result with floors that you measured before.
It guards against a model, a text or a ranking that got worse without anybody noticing.

`index.evaluate(build_id, load_set(path))`, with `load_set` from `terminology_semantic_index.evaluation_sets`, asks every question in all three modes, stores the report, and returns it. The build
passes if vector and hybrid search both reach their floors and every expected record is in the build. With the English plural rule on, lexical search must reach its floors too. It activates nothing.
To replay a question from an `evaluate` or `compare` report, use `searched_query` when present, otherwise `query`.

```json
{
  "format": 1,
  "version": "colours-1",
  "test_only": false,
  "releases": {"colours": ["2026-01"]},
  "model": {
    "provider": "hashing", "model": "hashing-128", "revision": "hashing-v1", "dimensions": 128, "similarity": "cosine"
  },
  "profile": "4bd3...",
  "ranking": {
    "fusion": 1, "lexical_weight": 0.3, "store": "sqlite/1 search=exact", "vector_weight": 0.7, "words": "words-2"
  },
  "floors": {
    "vector": {"hit_at_5": 0.8, "mrr_at_10": 0.7},
    "hybrid": {"hit_at_5": 0.9, "mrr_at_10": 0.8}
  },
  "queries": [{"query": "colour of grass", "category": "definition", "expected": ["G"]}]
}
```

- **To write one:** build, and take `model`, `profile` and `ranking` from `index.evaluation_binding(build_id)`. Set `test_only` to
  `true` and the floors to 0, and evaluate. That measures and cannot admit a production build. Read `hit_at_5` and `mrr_at_10`
  under `results` for `vector` and `hybrid`, set the floors a little below them, set `test_only` to `false`, and evaluate again.
- **With English plurals:** add `floors.lexical` with the same two metrics. Read the lexical results to set those floors.
  The plural rule has its own ranking identity. Evaluate an existing production build for that identity before serving it; no rebuild is needed.
- **`releases`:** for each source the versions for which the set is valid, or `null` for any, as in `{"ncit": null}`. With `null`, a new release needs no new
  set, but it is evaluated like every build. The report names expected records that a release no longer has.
- **`expected`:** the keys of the records that answer the question; the first one in the ranking counts. If the set has several
  sources, each is an object with `source` and `key`.
- **The report** that `evaluate` returns says under `passed` whether the build reached every floor and holds every expected record; with a `test_only` set it is always false for a production build. `missing` has the `count` of the records that it lacks and names the first 100. `score` is the smaller `mrr_at_10` of vector and hybrid search. A build that does not pass is no error here: `activate`
  refuses it.
- **A set is valid for one ranking.** Another store, other weights or a new major version of PostgreSQL or OpenSearch give other scores, so they
  need a set of their own with floors that were measured there.
- **`test_only`:** such a set measures every build, but for a production build the report does not pass and is not stored.
  Without it, a floor must be above 0.
- **What admits a build** is in `list_builds`: `reports` holds the latest report for each ranking, and `evidence` holds the
  latest passing report for each ranking. A later pass replaces the report that originally admitted the build.
- **Later evaluations:** a failed one does not withdraw a build that was activated, so a rollback to it stays possible. The index
  reports `index_evaluation_regressed`. A build that was never activated needs its latest evaluation to pass.

Floors are your engineering judgement against regressions. They do not prove that the answers are right for a clinical or any
other purpose.

## Comparing rankings

An evaluation protects what you have. A comparison asks whether other weights, or one of the two searches alone, would find more on your
terminology. It stores nothing and admits nothing.

`index.compare(build_id, load_questions(path))` and [`tsi compare`](command.md#steps) take a file with questions of your users
and the records that answer them:

```json
{
  "format": 1,
  "version": "colours-questions-1",
  "sources": ["colours"],
  "queries": [{"query": "colour of grass", "category": "typed by users", "expected": ["G"]}]
}
```

**What is compared,** all on one build: words alone (`lexical`), the vector alone (`vector`), weights of the words from 0.1 to 0.9
(`weighted-0.1` and so on), the ranking of the index (`index`), and [reciprocal rank
fusion](https://doi.org/10.1145/1571941.1572114) with the constant 60 (`reciprocal-rank`). The last one exists only here. With the default weights, `index` and
`weighted-0.3` are the same ranking, so their numbers are equal, and if they are the best, `chosen` names `index`.
The English plural rule, when selected, affects only the `lexical` row.

**Two halves.** One half of the questions chooses the ranking with the highest `mrr_at_10`, and gives numbers for every ranking. The other
half is set aside, and nothing is ranked or embedded for it. With `final=True` it scores the ranking of the index, the chosen one and the
three without weights, each with its difference to that of the index and a 95 % interval. `better` is true only if the whole interval of the
chosen one is above 0. **Look at it once.** After you changed something because of it, these questions are no longer new.

Questions that share an expected record are always in the same half, and the smallest record by key and source of such a group decides in
which. So the halves are the same in every run and for every build. A record can be in the other half with another file, so do not choose
with one file and confirm with another.

**How to read the report:**

- **`exact`** counts questions that equal a name of the build. Every ranking puts those records first, so they are left out. **`skipped`** counts
  questions without an expected record in the build.
- **`shared_words` and `other_words`** split the questions: do all their words occur in one text of an expected record? Questions that were
  made from the texts of a terminology favour the words.
- **`window`** names the limit of a store such as OpenSearch. All rankings are then made from the records inside of it.
- **`shortened`** repeats the number of the manifest: a model that cuts many texts starts with a disadvantage.
- **`answers`** holds the rank of each question. A question has only the answers that your file names, so the numbers are too low if other
  records are right too.

**Two models or stores:** a file of questions is bound to no model, so it also measures a sample or a model that has no evaluation set yet. Make a build with each, compare both with the same file, and give the two reports to
`difference` from `terminology_semantic_index.comparison`. It returns the difference with its interval. Choosing between them on the half that was set
aside is a look at it too: `part='chosen_on'` keeps it for later. `left_out` counts the questions that only one report measured. For two profiles
this number can be large, and then the difference says little: a question that equals a name under one of them is `exact` there, and drops out.

**Before you start:** questions about a few hundred different records are needed before an interval says much. `groups` counts what is independent in each half: questions
that share a record are one group. With fewer than 10 groups `better` is always false, because such an interval is too narrow. A record that very many questions name makes one large group and
unequal halves. A run searches the store for each question and keeps
nothing until its end, so try it with about 20 questions first. The file above only shows the format: with very few questions one half can be empty, and the
comparison can then be refused with the code `too_few_questions`.

The figures are not those of an evaluation, also with the same questions: questions that equal a name are left out, and each number is for one half of the rest.

### Default weights

`Ranking()` gives 0.3 to the words and 0.7 to the vector. Name both weights, `Ranking(lexical_weight=0.55, vector_weight=0.45)`, to
use others: for example those with which your evaluation set was measured.

The default was chosen in December 2026: 984 questions with two models proposed 0.3, and 4,285 others, set aside until then, were ranked once and
confirmed it. The rule for the choice was changed once, after the first results on the 984, and was fixed before the others were ranked. The table shows
`mrr_at_10` for those 4,285. The terms and definitions of NCI-GLOSS and the lay phrases were left out of the builds that they were asked on. The
[whole measurement](https://github.com/hniedner/terminology-semantic-index/issues/85) has the intervals, and says how to make the
questions again: the scripts, the public source files and the digests to compare. The texts out of caDSR are not published here.

| Questions about | Model | Words alone | 0.55 and 0.45 | **0.3 and 0.7** | Vector alone |
| --- | --- | --- | --- | --- | --- |
| NCIt, 1,013 values of forms in caDSR | SapBERT | 0.586 | 0.671 | **0.706** | 0.701 |
| | all-MiniLM-L6-v2 | 0.586 | 0.642 | **0.654** | 0.617 |
| NCIt, 345 lay terms of NCI-GLOSS | SapBERT | 0.493 | 0.628 | **0.686** | 0.739 |
| | all-MiniLM-L6-v2 | 0.493 | 0.554 | **0.578** | 0.577 |
| NCIt, 1,175 definitions of NCI-GLOSS | SapBERT | 0.168 | 0.242 | **0.310** | 0.352 |
| | all-MiniLM-L6-v2 | 0.168 | 0.224 | **0.274** | 0.292 |
| Human Phenotype Ontology, 1,752 lay phrases | SapBERT | 0.326 | 0.513 | **0.620** | 0.749 |
| | all-MiniLM-L6-v2 | 0.326 | 0.412 | **0.460** | 0.483 |

- **0.3 is better than 0.55 in every row.** The vector alone is better still in five of the eight, most of all where laypeople describe
  something in other words. So if your model was trained on the names of your terminology and your users ask in other words, try the mode `vector` or a lower
  weight of the words first.
- **What was not measured:** every question is another wording of a name, or a definition. None is a query that somebody typed, with a code, an abbreviation or a part of
  a word, where a search by words is strong. The 0.3 for the words is the precaution for those. There are only small signs of it: of the twelve questions of the
  [NCIt example](https://github.com/hniedner/terminology-semantic-index/tree/main/examples/ncit#the-measured-sets), the words alone find all in the first five and the vector alone eleven, and
  "kinase inhibition" fell from the first place to the second with the new weights.
- **SapBERT was trained on synonyms of UMLS,** which contains the names of both terminologies, so it has an advantage here. The other model was not, and gives the same
  order of 0.55 and 0.3.
- **The table was measured with SQLite.** PostgreSQL compares every record too. OpenSearch scales the scores over at most 1,000 records by words and 1,000 by vector, so the same weights mix a little
  differently there. With the 984 questions that proposed the weights and SapBERT, 0.3 was better than 0.55 in OpenSearch too: 0.700 and 0.674, a difference of 0.026 with an interval of 0.015 to 0.037. The vector
  alone had 0.697.
- **No person checked the pairs from caDSR.** Some name a wrong or a too general concept, which lowers every column alike.

Your terminology, model and users can differ from all of this: measure with your own questions as described above.

## Search

```python
from terminology_semantic_index.catalog import Pin
from terminology_semantic_index.store import Filter

live = Filter(any_of={'status': ('active',)})
first = index.search_page('colour of grass', limit=10, condition=live)
second = index.search_page(
    'colour of grass', limit=10, offset=10, condition=live, pin=Pin(build_id=first.manifest.build_id)
)
```

- **`search_page`** takes the query, a `limit`, an `offset`, a `mode` (`lexical`, `vector` or `hybrid`), a `condition` and a
  `pin`. The page holds the hits, the exact number of all matches, and the manifest of the build that answered. **In vector and hybrid mode every record that passes the condition is a match,** with a more or less similar text. So only the `total` of a
  search by words counts what fits the query: do not show the other one as a number of hits.
- **Fields:** a `Page` has `hits`, `total`, `window` (how many records can be paged, or `None` for all), `words_not_searched` and `manifest`. **If `words_not_searched` is not 0,** a search by words left out so many words of the query, because it had more than 64 or because they were longer than 255 characters; tell your user. A `Hit` has `record` (with `key`, `source`, `release` and `payload`), `rank`, `score`,
  `lexical`, `vector` and `matched_on`, the kind of its best text. `activate` and `rollback` return the `manifest` and `pending`, the superseded builds whose rows could not be deleted yet.
- **A blank query** is refused in vector and hybrid mode, because a model would give any records for it. So do not search while a field is empty. In lexical mode it finds nothing. Blank is what holds only white space, control characters,
  signs of format (the Unicode categories Cc and Cf, without the few of them that show, such as the Arabic sign for the end of a verse), such as a zero-width space, and what else shows nothing, such as the fillers of Hangul, the empty pattern of Braille and signs that choose a variation. A text of a record that is blank in this sense is dropped. A query only of signs, such as `+++`, is answered, because a record can have that name; its hits by meaning can be without sense.
- **Words** are compared whole, without case and without a single accent on a Latin letter: `Querflote` finds `Querflöte`, but by default `lutes` and `lut` do not find `lute`. `GROSSE` and `Große` match as whole names, not as words: `ß` and `ss` differ in word matching. There are no stems or prefixes in a word search; by default a record that holds one of several words is found. What is no
  letter or digit separates words, so `tam tam` finds `tam-tam`, and `tamtam` does not. Five signs that do not show count as not there, in a search by words and for an exact name: the soft hyphen (U+00AD), the zero-width non-joiner and joiner (U+200C, U+200D), the word joiner (U+2060) and the byte order mark (U+FEFF). They come with copied text, and `colour` finds a word that holds one. A zero-width space (U+200B) separates words, because that is its meaning: if your texts hold one inside a word, remove it before you build. The stored and the embedded text keep all of them.
- **English plurals:** `Ranking(plurals='english_v1')` appends singular alternatives in `lexical` mode only. Typed words keep priority if the 64 slots fill. Exact matches still use the typed name. A text with both forms can rank ahead of a text with one. With short, general queries, such as a two-word fragment, the order among similar records can change. `Page.words_searched` holds the words used, even if a form does not occur in the build; it is `None` when the rule is off or the mode is not lexical. A singular query does not add plural forms.
- **All words in one text:** `search_page` and `search_build` take `word_match='all'` in `lexical` mode. One text has to hold each typed word or one of its searched singular alternatives; together, different texts of a record do not count. Exact names still qualify. The raw word score of each qualifying text is unchanged; scaling uses the qualifying texts. The default is `any`, and `Page.word_match` names the choice. `all` is refused with `invalid_query` if the mode is not lexical or typed words would be left out, and with `missing_capability` if the store cannot do it. The total is exact.
  OpenSearch refuses a multi-group total above 100,000 distinct records with `exact_total_limit`; narrow the query or filter.
  For a lexical search box, try `word_match='all'` first; if the total is zero, retry with `'any'` and tell users that the search was broadened.
- **A phrase, or an exact name:** in `lexical` mode, `word_match='phrase'` finds the typed words next to each other, in this order, in one text: `renal cell` finds `Renal-Cell Carcinoma`, but not `Cell, renal` or `Renal clear cell`. Case, accents and signs count as in every word search, and exact names come first. It uses the typed words also with English plurals. `word_match='exact'` finds only records of which one whole name equals the query. For an exact name, case and the amount of white space do not count, but accents and signs do: `querflote` finds `Querflöte` as a word, and not as an exact name. Filters, pages, the exact total and matched text work as usual.
- **Only names:** `names_only=True` in `lexical` mode leaves out the texts of kinds without `exact=True`, such as definitions, for `any`, `all` and `phrase`. So `word_match='all', names_only=True` finds all words within one name.
- **Where these work:** SQLite and PostgreSQL, also with builds of 1.0.0. OpenSearch can do `exact`, including with `names_only=True`, but refuses `phrase` and `names_only` with other word rules. Only the first 1,000 records can be paged there. PostgreSQL reads every text that holds all the phrase's words to check their order, so a phrase of very common words, such as `of the`, can take seconds. With `names_only=True` there are fewer such texts to check.
- **Preferred name first:** `Ranking(preferred_name_first=True)` orders exact-name matches by the matching text kind's
  position in the profile, then by key and source. If `name` comes before `synonym`, a record named `Renal` comes before
  a record whose synonym is `Renal`, even if the second record has an earlier key. This changes neither scores nor totals,
  and works on all three stores. It is off by default. Evaluate and admit a production build under the new ranking
  before serving it with this option; no rebuild is needed.
- **Matched text:** pass `include_matched_text=True` to `search_page` or `search_build` to get the winning stored text in `Hit.matched_text`. Ranking and scores do not change. If texts tie by the scores that decide the winner, the earlier stored field is shown. Without the option, `matched_text` is `None` and there is no extra read. This text can come from an indexed field that is not in the payload, so only ask for it when the application may show it. A store without this ability raises `missing_capability`; a missing winner is a storage error.
- **Condition:** a `Filter` with values of which a record needs one (`any_of`) and values that it must not have (`none_of`), for
  each attribute. The values are texts in a tuple, a list or a set. A dictionary is refused. To search without a condition, leave the argument out: `None` is refused.
- **Pin:** `Pin(build_id=...)` keeps the next pages on the build of the first one. `Pin(releases={'source': 'version'})` asks for
  a release that is still kept. An earlier build that is kept for a rollback answers both, so that pages which a user has begun do
  not break off. An application that accepts only the active build searches without a pin and compares the `manifest` of the page with
  the build that it expects. If the build is gone, the search raises instead of answering from another one.
- **`get_record_snapshot`** gives one record. **`verify_active`** checks the build that serves without computing a vector, with a search by words each time, for
  [a readiness probe](operations.md#probe-a-service), and names the modes that can be served. `vector` and `hybrid` are missing there without a provider or NumPy, with SQLite also if NumPy computes wrong similarities on this machine, and if the store cannot compare vectors: with PostgreSQL if the connection does not
  find the type `vector`, and with OpenSearch if the server refuses scripts. The search then raises `IndexCapabilityError`, whose message says what to do. So the role of a probe needs the rights of a search. A service that searches only by words is ready without them if its index has no provider.
- **Score:** a number from 0 to 1 that orders the hits of one query. It is not a probability, and not comparable between two queries: the
  scores by words and by meaning, `lexical` and `vector`, are scaled in each search, so that the best text that was found has 1 and the weakest one 0; if all are
  equally good, all have 1. Hybrid search adds the two with their [weights](#default-weights). An exact match has 1. So do not cut a list at a fixed score.
- **Order:** exact matches come first, then the score, then key and source; in vector mode two different similarities that give one score keep their order. The same query on the same build gives the same
  pages.
- **As JSON:** a page, a hit, a record, a snapshot, a readiness and a manifest have `to_dict`, and `from_dict` on their class reads it back, so
  that a service can send them. A client ignores fields that a later version added. Anything else that does not fit raises
  `IndexCompatibilityError` with the code `unreadable_answer`. An activation and a build status have only `to_dict`.
- **Limits:** a query has at most 10,000 characters, and its first 64 words are searched. A filter has at most 65,536 values, all attributes together, and at most 500 attributes. If you need more, give the records an attribute for it when you build, or use `none_of`. The time grows with the store and
  with how common the words are. With 214,000 records and 932,000 texts, a hybrid search takes 1.4 to 2.9 seconds, depending on the store ([size and time](adopting.md#size-and-time)). In SQLite on a laptop, a search with
  64 words took 1.8 seconds. In SQLite nothing stops a search that runs, in PostgreSQL the `statement_timeout` of the store ends each statement that takes longer, but not the ranking after it, and in OpenSearch a
  time limit in `send` ends only the wait ([what the application supplies](adopting.md#what-the-application-supplies)), so a service should
  set a lower limit on the length of a query.

An index without a provider can do everything that computes no vector: search by words, list, check, activate, roll back and
discard.

## Complete a name

```python
choices = index.complete('lung ', limit=10)
for choice in choices.suggestions:
    print(choice.text, choice.key, choice.source, choice.kind)
```

`SemanticIndex.complete` finds the beginnings of whole names of exact-enabled kinds. It uses the same normalization as an exact name search. `%` and `_` are literal, and trailing whitespace is dropped: `lung ` can suggest `Lungs`. One visible normalized character is enough; blank input gives no suggestions on a supported build. The limit defaults to 10 and must be an integer from 1 through 100.

The result includes the serving `manifest`. Suggestions give the original text, ordered by normalized name, key and source in Unicode code-point order. When a record holds the same normalized name more than once, the first kind in the profile wins, then the first text in that kind. A `condition` filters records before the limit, and a `pin` chooses the build as for a search. The build must be admitted, but completion needs no embedding provider or separate evaluation. Only offer completion where the caller may see the original texts.

SQLite can complete names from existing builds. A PostgreSQL or OpenSearch build without completion data raises `missing_capability` with advice to build again. A custom store may also report `missing_capability` if it does not support completion.

### Suggest names while typing

On SQLite and PostgreSQL, `index.complete('carc ren', match='word_starts')` can suggest `Renal Cell Carcinoma`.
Each typed word must begin a word in **one** original name, in any order. Only kinds enabled for both exact and word
search count. One name word can match more than one beginning, and there is no plural expansion. At least one word
must have two characters; digits count. Before then, there are no suggestions and `too_short` is true. More than 64
words or 10,000 characters is an `invalid_query`.

The result has one suggestion per record. Names beginning with the whole typed text come first, then the kind in
profile order, the shorter original text, the original text, the key, and the source. Text ties use Unicode code-point
order. The same rule chooses the text shown for a record. The result names the rule as `order='word_starts_v1'` and sets
`more` if more records matched than the limit. There is no total. The default `match='name_start'` keeps the whole-name
behavior above and reports `order='name_start_v1'` and `more=None`, meaning it did not check whether there are more.

Word-start completion uses the existing word index, including on 1.0.0 builds. When the build has an index for whole
names, the store can use it first and stop if it finds enough distinct records whose names also match by words.
OpenSearch and custom stores without the optional `store.WordStartCompletion` ability raise `missing_capability`.

In a prototype with 213,992 records and 931,725 texts, PostgreSQL 19 with four sessions gave `re` in 66 ms p95 and
unfiltered `a in` in 189 ms p95. At p95, 95 of 100 answers came within this time. On SQLite with four threads, `re` took
144 ms and `in` 127 ms in a short trial, and `a in` 450 ms. These figures are for a local test with empty record
payloads, not an application timing.
Several threads of one process on SQLite can be slower than several processes. Wait briefly after each letter before
sending another request.

## Embedding provider

The provider is where the model, the place it is loaded from and its parameters are configured.
The engine loads nothing and assumes no model, vendor or number of dimensions. It stores the
provider's identity with every build and compares it:

| Attribute | Must state | Must not state |
| --- | --- | --- |
| `name` | The kind of provider, such as `sentence-transformers` | |
| `model` | The public name of the model | A path, address or cache it was loaded from |
| `similarity` | How two vectors are compared: `cosine`, the default, or `dot` | |
| `revision` | Everything else that changes a vector: the weights, pooling, normalisation, maximum length, precision, a prefix or instruction for records or for queries | The place it was loaded from |

- **Same model from another place:** a mirror, a directory or a hub give the same identity if the
  content is the same. A provider that reports the revision of a known copy must first compare
  the content with a known hash of that copy. The engine cannot check this.
- **Other parameters:** a provider whose pooling or any other parameter in the table differs must
  report another `revision`, also when the weights are the same. Otherwise builds, searches and
  evaluation floors mix vectors that do not belong together, without an error. A default of the
  library that runs the model counts as a parameter: set it explicitly, or an upgrade can change
  the vectors under the same revision.
- **Hosted service:** if the service publishes a model version that never changes, report it as
  `revision`, together with the other parameters in the table. Otherwise leave it `None`. Such a provider can build and serve samples. It
  cannot pass an evaluation, so it cannot serve a production build.
- **Batches:** a build passes all texts of 64 records in one call. A provider whose service takes
  fewer texts splits them itself.
- **Queries:** a build passes records to `embed`, and a search passes its query to `embed_query`. By
  default that method calls `embed`. Override it for a model that needs another prefix or
  instruction for queries. A change of it is a change of `revision`, so it needs a new build and
  a new calibration.

**A provider** is a class with `EmbeddingProvider` as its base, which gives `similarity`, `embed_query` and the rest their defaults:

```python
from sentence_transformers import SentenceTransformer

from terminology_semantic_index.embeddings import EmbeddingProvider


class Encoder(EmbeddingProvider):
    name = 'sentence-transformers'
    model = 'example/medical-names'
    revision = '4f2c81d with mean pooling, 512 tokens'

    def __init__(self):
        self._loaded = SentenceTransformer(self.model, revision='4f2c81d')
        self._loaded.max_seq_length = 512

    def embed(self, texts):
        return self._loaded.encode(list(texts)).tolist()
```

`embed` returns a list with one vector for each text, and not a generator: the build does not notice one, and the first search by meaning then fails. Each vector is an array of its own: if different texts of a batch have the same vector, the build asks for one of them alone, in a second call of `embed`, and ends with an `IndexCompatibilityError` if that vector is another one. This finds most arrays that were filled again, not all.

**Long texts.** A model takes a text only up to a limit, and the provider shortens a longer one, so only its first part can be
found by meaning. The package neither cuts nor refuses such a text. A provider that can tell overrides two things:

- **`shortened(texts)`** returns for each text whether the model takes only a part of it. A build asks with exactly the texts that it embeds.
  The answers are booleans of Python or NumPy, and everything else is refused; call `.tolist()` on a tensor of another library. If you cannot tell for each of them, return `None` instead of a list.
- **`longest_input`** names the limit in your words, such as `512 tokens`.

```python
class TellingEncoder(Encoder):
    longest_input = '512 tokens'

    def shortened(self, texts):
        return [len(self._loaded.tokenizer.encode(text)) > 512 for text in texts]
```

The manifest then says for each embedded kind how many texts were shortened: `{"limit": "512 tokens", "kinds": {"name": 0, "definition": 41}}`. Many shortened names
are a reason for another model; a few long definitions may not matter. `shortened` is `null` if the provider cannot tell, which does not mean 0. If a text was
shortened, the index reports `index_texts_shortened` at the end of the build. Queries are not counted, although a model shortens a long one too.

The index changes no vector. A model that needs vectors of the length 1 for `dot` has to give such vectors. A vector whose length is
neither 0 nor from 1e-15 to 1e+15 is refused, because the databases could not compare it correctly, and so is one of more than 65,536 numbers.

A search with another name, model, similarity or revision than the build's is refused in every mode, and so is a
query vector with another number of dimensions. A build that stores no revision is served, and the index reports
`index_model_revision_unknown` once. `name`, `model` and `revision` are read for every text that is embedded, so compute them once and keep them, for example if the revision is the hash of a file. A provider that knows its revision only after it has loaded the model has to load it before the first search. To change the model, build again, or `rebuild` with an index that has the new
provider, and activate the result.

## Vectors for other programs

Embedding a terminology takes long, so another program can take the vectors of a build instead of making them again:

- **`index.read_vectors(build_id)`** gives every embedded text in the order of key and source: `key`, `source`, `kind`, `text` and `vector`, an
  array of 32-bit numbers. It raises at its end if something was lost meanwhile, so wait for the end. It does not notice a text
  that somebody changed in the database. **Read to the end or call `close()` before discarding the build or activating a build that removes it:** in PostgreSQL the removal waits for the unfinished reader, even on the same thread.
- **`index.export_vectors(build_id, folder)`** and `tsi export` write three files into a new folder. They appear all at once, but on Linux and macOS
  the folder is there a moment earlier, and empty. **So another program has to wait for `manifest.json`,** not for the folder:

| File | Holds |
| --- | --- |
| `vectors.npy` | Row i is the vector of line i in the other file: 32-bit little-endian numbers in NumPy's file format |
| `texts.jsonl` | One line of JSON for each vector, in the order of key and source: `key`, `source`, `kind` and `text` |
| `manifest.json` | `format`, `rows`, `dimensions`, `numbers`, `similarity`, `normalised`, `profile` (the digest of the profile), `sha256` of the two files, and the `manifest` of the build with the model, its revision, the text policies and the releases |

A new destination that looks like the address of a server is refused before making any folder. Python raises
`FileNotFoundError` with `ENOENT`; `tsi export --to` reports `invalid_call` and exits with code 2. Neither quotes the address.

- **Read it** with `numpy.load(path, mmap_mode='r', allow_pickle=False)`, which does not load all of it and runs no code out of the file. Compare
  the digests first.
- **Text:** a line holds the text as the model was given it. A text that a record repeats has one line, unless a later kind has a use that
  the first copy does not have, such as the search for words; then it has a line for each kind that is embedded.
- **Length:** if the similarity of the model is `cosine`, every vector has the length 1 and `normalised` is `true`, whatever the store. A vector of
  zeros stays one. For `dot` the vectors are as the model gave them. Two stores agree to the precision of 32-bit numbers, not to the last bit.
- **Use them only with the same model:** a query, or a text of the other program, needs the model, revision and parameters that the manifest names.
- **Size:** 930,000 vectors of 768 numbers take 2.9 GB. A killed export can leave partial files in `.tsi-…/begun/` beside the target. Delete only the directory left by that export, not one in use.
  If that happens in the moment before the files appear, the target stays too, empty, and the next export to it is refused with a `FileExistsError`. Delete the empty folder, and export again.

It needs NumPy, but not the model.

## Where a store can live

**SQLite:** a local file system of the host or container. On AWS that is EBS, instance store
or the ephemeral storage of a Fargate task. Network file systems such as EFS or NFS are not
supported, because SQLite's write-ahead log does not work over them; the store does not detect
them. The process must be able to write to the directory of a store, also if it only
searches, because SQLite keeps files beside the database. The exception is a copy
made for read-only storage: see [Run a store safely](operations.md).

**PostgreSQL:** the primary server, not a replica. The extension `vector` must be installed, and the database must use UTF8,
as well as the connection (`client_encoding`). The
[design page](design.md#postgresql-format-1) lists the rights that a reader and a builder need.

**Do not drop the extension `vector` with `CASCADE`:** PostgreSQL then deletes the vectors of every build. Installing it again does not bring them back, so build again from the source, and restart the programs that have the index open. Until then
`verify_active()` fails with the code `storage`, and after it every search of the same `SemanticIndex`, also one by words.

**OpenSearch:** tested on single servers of versions 2.19.0 and 3.10.1, and on two nodes of 3.10.1 with the security plugin.
Amazon OpenSearch Service has not been tested yet. Its instances that use segment replication (OR1, OR2, OM2, OI2) are refused, and
Serverless is not supported. Only the first 1,000 records of a search can be paged. The [design page](design.md#opensearch-format-1) lists the
rights, and what `send` has to do:

```python
import http.client


def send(method: str, path: str, body: bytes | None) -> tuple[int, bytes]:
    connection = http.client.HTTPSConnection('search.example.org', timeout=120)
    try:
        connection.request(method, path, body, {'Content-Type': 'application/json', 'Authorization': authorization()})
        answer = connection.getresponse()
        return answer.status, answer.read()
    except http.client.HTTPException as error:  # such as an answer that breaks off
        raise ConnectionError(type(error).__name__) from None
    finally:
        connection.close()
```

**Send with one user that sees every document whole:** no document-level security, no field-level security and no masked field on the indexes of the collection. Otherwise records can be missing from an answer without an error or, with 1.0.0, be shown although a filter leaves them out. A rule that hides no document does harm too: it changes the scores, and so the hits and their order. The store refuses a reader with such a rule when it counts the records of a build, with an `IndexCapabilityError` or an `IndexStorageError`, but does not notice a rule that comes later before the next `verify_active`. **A masked field** makes the server find nothing by this field, or something else, without an error. From version 1.1.0 on, the store notices this: `verify_active`, `activate` and `rollback` look each time, and a search looks once for each `SemanticIndex`, and all of them then raise an `IndexCapabilityError` that names the field. Only for vectors that OpenSearch 2.19.0 masks `verify_active` names `lexical` alone instead. A search with a filter looks each time whether the server finds a record by its attribute, so it notices a mask on the attributes, and field-level security that hides them, also if the rule comes later. [What is noticed, and how to find out with 1.0.0](operations.md#masked-fields). A builder with such a rule is refused with another error: `build_state`, "was discarded while it began", or `storage`, "has lost its catalog". The unfinished build stays in the list until a user without the rule discards it. Who may see what belongs in a [filter](#search) that your service sets itself, or in one collection for each group. Which setups fit is on the page for adopters, under [OpenSearch](adopting.md#what-the-application-supplies).

Each call has to return the answer to its own request and never that of another one, for example from a cache or from a connection that several threads share. The store
cannot notice every exchange, and then a page can be wrong.

The example opens a connection for each request, which is simple and safe. A busy service keeps one connection for each thread, or a
pool that gives a connection to one thread at a time: otherwise its computer can run out of ports. Close a kept connection after every error and interrupt (`except BaseException`), and the next
request opens it again:

```python
import http.client
import threading

kept = threading.local()  # each thread sees only its own connection


def send(method: str, path: str, body: bytes | None) -> tuple[int, bytes]:
    if not hasattr(kept, 'connection'):
        kept.connection = http.client.HTTPSConnection('search.example.org', timeout=120)
    try:
        kept.connection.request(
            method, path, body, {'Content-Type': 'application/json', 'Authorization': authorization()}
        )
        answer = kept.connection.getresponse()
        return answer.status, answer.read()
    except BaseException as error:  # also an interrupt: the rest of an answer must not reach the next request
        kept.connection.close()
        if isinstance(error, http.client.HTTPException):
            raise ConnectionError(type(error).__name__) from None
        raise
```

If the server or a load balancer closed connections while nobody used them, one search fails for each such connection with the code `storage`, and the next one on that thread succeeds.

`authorization` is yours, and so is a signature that AWS needs instead. An `OSError` means that no
complete answer came, and every other error counts as a defect of the function.

## Checks and errors

Before a handle first reads a build, and at each activation and rollback, the index counts its rows and compares them with what was
written. A build that has lost rows is refused with `IndexStorageError`. **Not found:** a value that changed while the rows
stayed, such as a letter of a text. To exclude that in SQLite, [publish a copy](operations.md#publish-a-store) and compare
its SHA-256.

An `IndexStorageError` shows no password, and neither does its traceback. If you give the address of a server where the path of a `SqliteStore` or the `role` of a `PostgresStore` belongs, a `ValueError` refuses it and does not show it. The errors about the path for `load_deployment`, `load_set`, `load_questions`, `load_source` or `export_vectors` leave out what looks like the address of a server, unless a file of this name is there. The errors of `tsi` [quote only ordinary names, numbers and paths](command.md#output-and-exit-codes). **Do not pass passwords as arguments.** The version in `--release` becomes the name of the release and is kept in the index. After the connection was made, an `IndexStorageError` quotes the first line of what PostgreSQL says about a statement. The error of the driver, of a file or of your `send`, or what did not fit in an answer of the server, stays in `__context__`, where a tool that dumps objects can find what they hold. If the message begins with `No connection` or `The connection cannot begin a transaction`, the reason, such as a wrong password, is only there. With `ConnectionPool` of psycopg_pool it is not there either, but only in the log of `psycopg.pool`: the store then sees `PoolTimeout` and raises `store_timeout`, so that code can also mean a wrong password. Look at it with `print(repr(error.__context__))`, or with `--show-errors` of `tsi`, but only on your own screen and never in a log: it can hold the address with the password.

What the index refuses or cannot do is a `SemanticIndexError` with a `code` that does not change, and `details` as plain
data:

| Error | Meaning |
| --- | --- |
| `IndexQueryError` | The search cannot be answered as it is asked. Also a `ValueError` |
| `IndexCapabilityError` | Something is missing here: the provider, NumPy, a NumPy that computes right, a newer SQLite, or what the server needs to compare vectors |
| `NoActiveIndexError` | No build is active. If there is no collection at this place, such as before the first build, it is an `IndexStorageError` with the code `no_collection`. If this index has read the collection before and it is gone now, the code is `storage` |
| `IndexReleaseError`, `IndexCursorError` | The pinned release is not kept, or the pinned build is not served: it was removed, was never activated, or never existed. To page, start again without the pin. The details name what is served |
| `IndexCompatibilityError`, `IndexModelRevisionError` | The model is not the one of the build, the file has another schema, or a document is not the answer that `from_dict` was asked to read |
| `IndexEvaluationError` | The build has not passed an evaluation, a sample would replace a production build, or a set was not measured for this build. From a comparison: too few questions, or two reports that do not fit together |
| `EvaluationSetError` | The file of an evaluation set or of questions is wrong. Also a `ValueError` |
| `ConfigurationError` | A source file is wrong, or lacks what a step needs. Also a `ValueError` |
| `IngestError` | A record or a page of a source does not fit. Also a `ValueError` |
| `IndexBuildError`, `IndexStateError` | Wrong records, or a step that the state of a build does not allow |
| `StoreRoleError` | PostgreSQL does not work with the `role` of the store. An `IndexStorageError`; nothing was answered |
| `StoreLockedError` | Another connection locks the store. An `IndexStorageError`; the same call can succeed when the lock is gone |
| `StoreTimeoutError` | A time limit or a person stopped the store before its end. An `IndexStorageError`. A search may be repeated once, after a pause; after a step that writes, [look at the builds first](adopting.md#what-the-application-supplies) |
| `IndexStorageError` | The store cannot be used or is damaged. `location` names it; `public_message` has no path |

Other errors are not of this class: those of your provider and of your records arrive unchanged, a wrong value in your code, such
as a profile without kinds, is a plain `ValueError`, and a missing temporary directory for the files of Python is an `OSError`.

`on_event` gets what an operator should know, as a name and plain data: `index_activated`, `index_embedding_progress`, `index_texts_shortened`, `index_kinds_without_texts`,
`index_build_unfinished` (PostgreSQL and OpenSearch: an earlier build has not ended: it still runs, or its process was killed), `index_store_at_risk` (at the start of each build: the version of SQLite can [damage the file](operations.md#sqlite-version)), `index_build_not_compacted`, `index_build_removal_pending`, `index_evaluation_regressed` and `index_model_revision_unknown`.

`index_activated` includes `superseded_build_ids`: the IDs newly superseded by this switch, in catalog order, or `[]`. These builds
no longer serve. The event comes before their rows are deleted, so the list is not a deletion receipt.

`index_sources_without_records` names any declared `sources` with no records in the `build_id`. The build can still complete.

**`on_event` must not raise.** Its error ends the operation and arrives in your code unchanged. A build that has not ended is then lost. After `index_activated` the new build serves already, although `activate` raised, and the rows of the
builds it replaced stay in the store until a later step removes them. Catch and log errors inside your function.

**Give a user of a service only the `code`** and, for an `IndexStorageError`, the `public_message`. Every other message, the `details` and the data of an event are for the operator: they can hold a path, the
name of a schema, the text of another error, or the name and revision of the model as your provider states them.

**At the start of a service** call `verify_active()`. `SemanticIndex(...)` alone reads nothing, so a store that cannot be used would show only at the first search. Call it again regularly, and after every change of rights: [when, and what it costs](operations.md#probe-a-service).

A damaged store is not repaired. Restore it from a copy, or build again from the source.
