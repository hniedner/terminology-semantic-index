# Contract of `compare` (issue #85, step 2), for the tests

## Questions file
JSON object with exactly the keys `format` (1), `version` (text), `sources` (list of source names, not empty, none twice), `queries`
(as in an evaluation set: exactly `query`, `category`, `expected`, with all checks of `read_set` for them; `expected` entries are key texts
if there is one source, else `{"source", "key"}`).
In `terminology_semantic_index.evaluation_sets`: frozen dataclass `Questions(version, digest, judgments)`; `digest` = SHA-256 hex of the bytes;
`load_questions(path)`, `read_questions(content: bytes) -> Questions`; errors are `EvaluationSetError`.

## `SemanticIndex.compare(build_id: str, questions: Questions, *, final: bool = False) -> dict[str, object]`
Measures several rankings on one complete build, stores nothing, changes nothing, sends no event. JSON-ready result:

- `build_id`, `set` = `{"version", "digest"}`, `releases` (as in an evaluation report), `model`, `profile`, `ranking` (as `evaluation_binding`).
- `missing` = `{"count", "records"}` of expected records that the build lacks, at most 100 named (as in an evaluation report). A question none
  of whose expected records is in the build is not measured at all; one that still has some is measured.
- `skipped`: number of questions that are not measured for that reason.
- `exact`: number of measured questions whose text equals an exact name of the build (they have exact matches).
- `questions` = `{"chosen_on": n, "set_aside": m}`, numbers of measured questions in each part.
- `rankings`: list, one object per ranking, on the first part only: `{"name", "all": M, "categories": {category: M}}`, with
  M = `{"questions", "hit_at_1", "hit_at_5", "mrr_at_10"}` as in an evaluation report. Names in this order: `lexical`, `vector`,
  `weighted-0.1` … `weighted-0.9` (the lexical weight; the vector weight is the rest), `index` (the weights of the index), `reciprocal-rank`.
- `chosen`: name of the ranking with the highest `mrr_at_10` over all questions of the first part. On a tie: `index` if it is among them;
  otherwise the weighted one whose lexical weight is nearest to that of the index (lower weight first); otherwise the first in the order above.
- `final`: `null` without `final=True`. Otherwise, on the second part only: `{"rankings": [...]}` for `index`, `chosen` (under its own name,
  not twice if it is `index`, `lexical` or `vector`), `lexical`, `vector`, each `{"name", "all": M, "categories": {...},
  "difference": {"mrr_at_10": d, "low": l, "high": h}}`; `difference` is this ranking minus `index` with a 95 % interval (null for `index`);
  and `"better": bool`, true only if `chosen` is not `index` and its `low` is above 0.

**Parts.** A question belongs to the second part if the first byte of SHA-256 of `source + "\0" + key` (UTF-8) of its smallest expected record
(order of `RecordId`: key, then source) is odd, else to the first. If one part that has to be scored has no question: `IndexEvaluationError`, code `too_few_questions`,
details `chosen_on`, `set_aside`. (The second part has to be scored only with `final=True`.)

**What each ranking gives.** `lexical` and `vector`: exactly the first 10 hits of `search_build(..., mode=...)`. `index`: exactly those of
`mode='hybrid'`. `weighted-w`: those of an index opened with `Ranking(lexical_weight=w, vector_weight=1-w)` on the same store.
`reciprocal-rank`: exact matches first in the order of `RecordId`; then records by the sum of 1/(60+r) over the two lists in which they are,
where a list ranks records by their best field score (words, similarity), 1 is the first, equal scores share the best rank (competition
ranking 1,1,3); a record that is in no list is not a hit; equal sums in the order of `RecordId`.
A question is searched without the blanks around it. The query is embedded once, and `candidates` is called at most twice for each question.

**Interval.** Paired bootstrap that draws records with replacement (the smallest expected record of a question names its group; all questions
of a group are drawn together; mean over the drawn questions), 2,000 draws, fixed seed: the same call gives the same report. `low` and `high` are the 2.5 and 97.5 percentiles.

**Errors** as in `evaluate`: no provider or no NumPy -> `IndexCapabilityError`; another model -> `IndexCompatibilityError`; build not
complete or absent -> as `evaluate`; a ranking identity of the store that changes during the comparison -> `IndexStateError`.

## Command
`tsi compare FILE BUILD --questions PATH [--final]` prints the report, exit code 0. `--questions` is relative to the working directory.
A missing or wrong questions file ends with exit code 2.

# Amendments, 23 December 2026, 12:50 PST. They win over the text above.

1. **Questions that equal an exact name are not measured** in any ranking, part or number. `exact` counts them, `skipped` counts those without an expected
   record in the build (such a question counts as `skipped` only). `questions` counts what is left.
2. **Nothing of the second part is computed without `final`**: no embedding, no store search with those queries (except what finds exact names; the
   scan below may read their expected records). The parts are halves by the hash rule above.
3. `window`: the window of the store (`null` for an exact one), at the top level.
4. **Shared words.** Each ranking object, in the first part and in `final`, has besides `all` and `categories` also `shared_words` and `other_words`, both M or null if they
   have no question: `shared_words` are questions with at least one word whose words (rule of the package, `split_words`) all occur in one single
   text of one expected record; `other_words` the rest.
5. **Ranks.** `answers`: a list in the order of the file with one object per measured question of a scored part: `{"query", "category", "expected",
   "part": "chosen_on" | "set_aside", "ranks": {ranking name: rank or null}}`, for all rankings that were scored on that part. Without `final` it holds the first part only.
6. **Two reports.** New module `terminology_semantic_index.comparison` with
   `difference(one: Mapping[str, object], other: Mapping[str, object], *, ranking: str = 'index', other_ranking: str = 'index', part: str = 'set_aside') -> dict[str, object]`,
   pure, for two reports of the same questions on two builds (another model, store or profile): `{"questions", "left_out", "mrr_at_10", "low", "high"}`,
   where the numbers are `one` minus `other` over the questions that both reports measured in that part, with the same bootstrap; `left_out` counts questions of that part
   that only one of them has. `ranking` belongs to `one`. The name `chosen` stands for the chosen ranking of the report. Works on reports read back from JSON.
   `IndexEvaluationError` with the code `reports_differ` if the digests of the sets differ, `not_scored` if a part or ranking was not scored in one of them,
   and `too_few_questions` if they have no question in common.
