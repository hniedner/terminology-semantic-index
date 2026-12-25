# Changelog

Notable changes are recorded here in the [Keep a Changelog](https://keepachangelog.com/) format.

Each release section uses `## [X.Y.Z] - YYYY-MM-DD`, with a short summary followed by
`**Upgrade impact:**` and `**Security:**` lines before the grouped changes.

## [Unreleased]

## [1.0.0rc2] - 2026-12-25

A second candidate for 1.0.0, with repairs of what the tests of 1.0.0rc1 found. **Do not stay on 1.0.0rc1:** it can give wrong answers in the cases below. Pin 1.0.0 in an application as soon as it is there. The documentation site comes with 1.0.0; until then the
[overview](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc2/docs/index.md) is in the repository.

**Upgrade impact:** an index of 1.0.0rc1 stays readable, and searches give the same results, except with the similarity `dot` on OpenSearch, as said below. These are refused now, where they passed before or failed later with an unclear error:

- **A search:** a `limit` or `offset` that is no whole number, a query that is no text, a condition that is no `Filter` or has values that are no texts, a pin that is no `Pin` or has no mapping of `releases`, a key that is no text, and a filter with more than 500 attributes, with values that can be read only once, such as a generator, or that names an attribute twice.
- **A build:** a payload that is no dictionary, a value of an attribute that is no text, values that can be read only once, an attribute that is named twice, `fields` that are no pairs of a kind and a text, attributes that are no mapping, what is no `SourceRecord` or `SourceRelease`, a release that is no text, a `kind` that does not exist, and kinds, policies or attributes of a `Profile` of a wrong type (the last two are a `ValueError`).
- **A model:** a `name`, `model`, `revision` or `longest_input` that is no text before the first `embed`, an array from `embed_query` that is not one row, such as one of shape `(1, n)`, a vector of complex numbers, dates or bytes, or given as a dictionary or a set, and a vector whose length is neither 0 nor from 1e-15 to 1e+15 or that has more than 65,536 numbers.
- **Files of `tsi`:** a `pages.size` above 1,000,000, a source address with a blank, a line break or a placeholder in its host, and an address in place of a path (`store.path`, `sources`, `evaluation`), unless a file of this name is there.
- **PostgreSQL:** a connection that does not give its rows as sequences, and one whose `client_encoding` is not UTF8.
- **Pages of a source:** a release with the name `.` or `..`, which would change the address.
- **Others:** a `keep` that is no whole number, weights of a `Ranking` that are no numbers, and a `fetch` that returns no bytes.
- **Damage:** `rebuild`, `upsert_records` and `compare` refuse a build that lost records or texts, or that holds a text or the name of an attribute that no build writes.

A program that handles errors by their code: vectors that the server cannot compare now have the code `missing_capability` and no longer `storage`, and a search that OpenSearch refuses because it has too much to do has `store_overloaded`.

**Security:** a filter or an attribute that the calling program changes during a call is copied before it is checked, so the answer always belongs to the filter that was given. The same holds for a text whose class shows itself as another one, such as a member of `class Status(str, Enum)`: its content counts now in every store. **If you gave such members to 1.0.0rc1 as keys or values, build the index again.** A model that changes while it embeds a query or a build, also between two vectors of one batch, ends that call with an error, and a provider that fills one array again for each text gives each text its own vector. Texts with very many accents in disorder no longer take a time that grows with the square of their length on Python 3.12.

### Fixed

- `verify_active()` and `tsi check` name a search mode only if the store can do it now. They named search by meaning although PostgreSQL did not find the type `vector`, or OpenSearch refused scripts.
- Damage in a store is an `IndexStorageError` in every case that the tests found, takes no memory beyond the size of the store, and says in `location` which store it is. A time limit while the driver connects is one too.
- OpenSearch: with `dot`, records whose vectors are much shorter than 1 are ranked in the right order. Before, small products became equal or lost their last digits. Scores of longer vectors change by rounding only.
- PostgreSQL: a search works, and gives the same scores, whatever `bytea_output` and `extra_float_digits` of the connection are.
- OpenSearch: an answer in another form, such as that of a proxy, is always an `IndexStorageError`, and so is a `send` that returns no status and bytes.
- SQLite: a read or a change of the catalog no longer fails when many processes open and close the file at the same moment.
- A dictionary as the values of an attribute in a filter counts with its keys. Before, `any_of` found nothing with it, and `none_of` let the records through that it names.
- An error about a refused record shows at most 200 characters of a name or key.
- `tsi`: a provider that fills one row again for each text gives each text its own vector.
- `tsi` keeps its result and its exit code if nobody reads standard error, and does not end with 0 if standard output is closed.
- A readiness that a newer version wrote, with a search mode that this one does not know, can be read.

### Changed

- The documentation says that `connect` has to commit what it sets, such as `statement_timeout` or `search_path`, with an example. The store rolls back first, so a `SET` that is not committed has no effect. **Check your `connect`.**
- The [promises for 1.x](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc2/docs/adopting.md#what-stays-the-same-after-100) say more exactly what can change, and when.
- New in the documentation: how to write a store of your own, and [who can send what, and what must never happen](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc2/docs/trust.md).

## [1.0.0rc1] - 2026-12-24

A candidate for 1.0.0, for tests before the first release: a search index for versioned records of any terminology, ontology or registry, with any embedding model. Pin 1.0.0 in an application,
not this version. The documentation site comes with 1.0.0; until then the [overview](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc1/docs/index.md) is in the repository.

**Upgrade impact:** none from PyPI, where no version was before. The interface and the stored formats are those planned for 1.0.0. If the tests find a fault in them, they can still change, and an index
is then built again.

**Security:** none; this version fixes no known vulnerability.
