# Changelog

Notable changes are recorded here in the [Keep a Changelog](https://keepachangelog.com/) format.

Each release section uses `## [X.Y.Z] - YYYY-MM-DD`, with a short summary followed by
`**Upgrade impact:**` and `**Security:**` lines before the grouped changes.

## [Unreleased]

## [1.0.0] - 2026-12-27

The first release: a search index for versioned records of any terminology, ontology or registry, with any embedding model. It
finds records by words, by meaning or by both, and every answer names the release that it comes from.

**Upgrade impact:** nothing for a new user. What changes for you depends on where you come from:

| You come from | What changes for you | What to do |
| --- | --- | --- |
| **Nothing,** this is your first version | | Read [before you rely on it](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/README.md#before-you-rely-on-it) and the page [for adopters](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md) |
| **1.0.0rc2** | Nothing in the code. What a candidate wrote is not covered by the promises for 1.x | Build your indexes again, so plan the time to embed. Pin 1.0.0 |
| **1.0.0rc1** | More is refused, and some searches give other results | Read the table of [1.0.0rc2](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/CHANGELOG.md#100rc2---2026-12-25), and build your indexes again |
| **The repository,** before there was a version | Most calls have other names. SQLite files of schema 6 and lower, and those with a number above 1000, are refused. The default weights are 0.3 for words and 0.7 for the vector, where they were 0.55 and 0.45 | Follow the comments on [issue 53](https://github.com/hniedner/terminology-semantic-index/issues/53), and build again from the source |

**Known limits:**

- The package knows no users. A filter is a condition of a search and no protection, and a pin reaches every older build that is kept. [Who can send what](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/trust.md) says what your service has to do.
- Each search compares every vector that passes the filter, so its time grows with the index. See [size and time](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md#size-and-time).
- A build is made whole. A record cannot be added, changed or removed later, except in a sample, which is written anew for that.
- A value that somebody changed in the database while the rows stayed is not noticed.
- The size of a page, the number of values in a filter and the number of searches at once are not limited. Your service limits them.
- OpenSearch: only the first 1,000 records of a search compete and can be paged.
- All known limits are on the page for adopters: [what fits, and what does not](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md#what-fits-and-what-does-not).

**What you can count on:** [what stays the same in 1.x](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/adopting.md#what-stays-the-same-after-100) names the public calls, codes, formats and rules that no 1.x changes. A later 1.x can write a newer format, so upgrade first what reads, then what builds.

**Security:** none; this release fixes no known vulnerability. The [design](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0/docs/design.md) names the rights that each store needs, and what belongs on the search path of PostgreSQL.

### Added

- **Three stores:** one SQLite file, a schema in PostgreSQL 15 or later with pgvector 0.8 or later, or indexes in OpenSearch 2.19.0 or later. One conformance suite holds all of them.
- **Your model:** a provider of yours turns texts into vectors. A build stores the identity of the model, and a search with another one is refused.
- **Safe releases:** a build is complete or not visible. A production build is served only after an evaluation, and `rollback` goes back to the build before.
- **Search** by words, by meaning or both, with filters, pages and pins to a build or release. All vectors are compared, and the same query on the same build gives the same page.
- **Evaluation and comparison:** floors that a build has to reach, and `compare` for other weights with questions of your own.
- **Source files and the command `tsi`,** which read, build, evaluate, activate, compare and export without a program of your own.
- **Export** of the vectors for NumPy.

## [1.0.0rc2] - 2026-12-25

A second candidate for 1.0.0, with repairs of what the tests of 1.0.0rc1 found. **Do not stay on 1.0.0rc1:** it can give wrong answers in the cases below. Pin 1.0.0 in an application as soon as it is there. The documentation site comes with 1.0.0; until then the
[overview](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc2/docs/index.md) is in the repository.

**Upgrade impact:** an index of 1.0.0rc1 stays readable in this version. **For 1.0.0 build your indexes again:** what a candidate wrote is not covered by the promises for 1.x, so plan the time to embed. More is refused than before, and some searches give other results. If you come from 1.0.0rc1, read this table first:

| | Before, in 1.0.0rc1 | Now | What to do |
| --- | --- | --- | --- |
| **Damaged store** | `rebuild`, `upsert_records` and `compare` could take over a record that no build writes, such as one with a blank text, a NUL character or no embedded text | `IndexStorageError` with the `location` | Restore the store from a copy, or build again from the source |
| **Model that changes** | A provider that learns its `revision` only while it embeds could change it within a batch, and the build named the last one | `IndexCompatibilityError`: the model changed while it was used | Load the model before the first call, and keep one model for a build. Then repeat the call. `name`, `model` and `revision` are read for every text now, so compute them once and keep them |
| **Encoding of PostgreSQL** | A connection with any `client_encoding` was accepted | Only UTF8 is accepted | Set `client_encoding` to UTF8 in `connect`, and commit it |
| **Limits of size** | No limit of its own | At most 500 attributes in a filter, 65,536 numbers in a vector, and 1,000,000 for `pages.size`. The length of a vector is 0 or from 1e-15 to 1e+15 | Put a combination of many attributes into one attribute of the records, and build again. Do not split the filter: each part finds more records. Bring the vectors to the length 1 |
| **Values that can be read once** | Accepted in some places | A generator as values of a filter or a record is refused | Give a list, a tuple or a set |
| **Dictionary as values in a filter** | `any_of` found nothing, and `none_of` let the records through that it names | Its keys count | Check the filters that you give this way: their results change |
| **Texts of a class, such as `(str, Enum)`** | Could be stored under another text than their content | Their content counts | If you gave such keys or values to 1.0.0rc1, build the index again |
| **`dot` on OpenSearch** | Records with vectors much shorter than 1 could come in a wrong order | The right order. Other scores change by rounding only | Expect another order for short vectors |

**Known limits**, which stay in 1.0.0:

- The package knows no users. A filter is a condition of a search and no protection, and a pin reaches every older build that is kept. [Who can send what](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc2/docs/trust.md) says what your service has to do.
- A value that somebody changed in the database while the rows stayed is not noticed.
- Each search compares every vector that passes the filter, so its time grows with the store. See [size and time](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc2/docs/adopting.md#size-and-time).
- The size of a page, the number of values in a filter and the number of searches at once are not limited. Your service limits them.
- More is on the page for adopters: [what fits, and what does not](https://github.com/hniedner/terminology-semantic-index/blob/v1.0.0rc2/docs/adopting.md#what-fits-and-what-does-not).

Everything that is refused now, where it passed before or failed later with an unclear error:

- **A search:** a `limit` or `offset` that is no whole number, a query that is no text, a condition that is no `Filter` or has values that are no texts, a pin that is no `Pin` or has no mapping of `releases`, a key that is no text, and a filter with more than 500 attributes, with values that can be read only once, such as a generator, or that names an attribute twice.
- **A build:** a payload that is no dictionary, a value of an attribute that is no text, values that can be read only once, an attribute that is named twice, `fields` that are no pairs of a kind and a text, attributes that are no mapping, what is no `SourceRecord` or `SourceRelease`, a release that is no text, a `kind` that does not exist, and kinds, policies or attributes of a `Profile` of a wrong type.
- **A model:** a `name` or `model` that is no text, and a `revision` or `longest_input` that is neither a text nor `None`, before the first `embed`, an array from `embed_query` that is not one row, such as one of shape `(1, n)`, a vector of complex numbers, dates or bytes, or given as a dictionary or a set, and a vector whose length is neither 0 nor from 1e-15 to 1e+15 or that has more than 65,536 numbers.
- **Files of `tsi`:** a `pages.size` above 1,000,000, a source address with a blank, a line break or a placeholder in its host, and an address in place of a path (`store.path`, `sources`, `evaluation`), unless a file of this name is there.
- **PostgreSQL:** a connection that does not give its rows as sequences, and one whose `client_encoding` is not UTF8.
- **Pages of a source:** a release with the name `.` or `..`, which would change the address.
- **Wrong types, now refused where they are given:** a single `TextKind` as `kinds`, such as with a forgotten comma, a flag of a `TextKind` that is not `True` or `False`, a digest of a `TextPolicy` that is neither a text nor `None`, records that are no collection, a `profile` that is no `Profile`, a `ranking` that is no `Ranking`, and a pin whose sources or versions are no texts.
- **Others:** releases that are no list, a `keep` that is no whole number, weights of a `Ranking` that are no numbers, and a `fetch` that returns no bytes.
- **Damage:** `rebuild`, `upsert_records` and `compare` refuse a build that loses records or texts while it is read, that holds a record twice, or one that no build writes. An emptied vector in SQLite and a kind that is no number are damage too.

A program that handles errors by their code: vectors that the server cannot compare now have the code `missing_capability` and no longer `storage`, and a search that OpenSearch refuses because it has too much to do has `store_overloaded`.

**Security:** a filter or an attribute that the calling program changes during a call is copied before it is checked, so the answer always belongs to the filter that was given. The same holds for a text whose class shows itself as another one, such as a member of `class Status(str, Enum)`: its content counts now in every store. A model that changes while it embeds a query or a build, also between two vectors of one batch, ends that call with an error. If its `revision` is unknown at first, the first one that it states counts, because the package cannot tell a change from a late answer, and a provider that fills one array again for each text gives each text its own vector. Texts with very many accents in disorder no longer take a time that grows with the square of their length on Python 3.12.

### Fixed

- `verify_active()` and `tsi check` name a search mode only if the store can do it now. They named search by meaning although PostgreSQL did not find the type `vector`, or OpenSearch refused scripts.
- Damage in a store is an `IndexStorageError` in every case that the tests found, takes no memory beyond the size of the store, and says in `location` which store it is. A time limit while the driver connects is one too.
- OpenSearch: with `dot`, records whose vectors are much shorter than 1 are ranked in the right order. Before, small products became equal or lost their last digits. Scores of longer vectors change by rounding only.
- In mode `vector`, records whose similarities differ but give the same score are ordered by their similarity in every store. Before, they were ordered by key. It takes similarities of very different sizes to see it.
- PostgreSQL: a search works, and gives the same scores, whatever `bytea_output` and `extra_float_digits` of the connection are.
- OpenSearch: an answer in another form, such as that of a proxy, is always an `IndexStorageError`, and so are a `send` that returns no status and bytes, and an answer for fewer documents than were asked for.
- SQLite: a read or a change of the catalog no longer fails when many processes open and close the file at the same moment.
- A dictionary as the values of an attribute in a filter counts with its keys. Before, `any_of` found nothing with it, and `none_of` let the records through that it names.
- A provider may change the list of texts that it gets. The count of shortened texts stays right.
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
