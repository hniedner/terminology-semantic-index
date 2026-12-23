# The command `tsi`

`tsi` runs one step on the index that a deployment file describes: `tsi build deployment.toml`. It comes with the package, and
`python -P -m terminology_semantic_index` does the same. Each step is one operation of the
[overview](index.md#builds), so an application and an operator can work on the same collection.

## A release from its source to its users

```bash
tsi build deployment.toml                 # prints the manifest of the new build, with its build_id
tsi evaluate deployment.toml 4f0c...      # ends with 5 if the build did not pass
tsi activate deployment.toml 4f0c...      # serves it, and keeps the build before it
tsi check deployment.toml --mode hybrid   # ends with 5 if hybrid search is not possible

tsi rollback deployment.toml 4f0c...      # if something is wrong: back to the build before it
```

If the application serves a copy of a SQLite store, [publish the copy](operations.md#publish-a-store) after `activate` and after
`rollback`.

## Deployment file

```toml
format = 1
sources = ["colours.toml"]             # all sources of the collection
evaluation = "colours-set.json"
provider = "colour_index.model:provider"
request = "colour_index.http:request"
keep = 1                               # earlier builds that an activation keeps

[store]
kind = "sqlite"
path = "index.sqlite3"

[ranking]
lexical_weight = 0.55
vector_weight = 0.45
```

- **Required** are `format` and `[store]`. Everything else is needed only by the steps that use it, and the ranking shown is the
  default.
- **Paths** are relative to this file. `sources` are [source files](index.md#source-files), `evaluation` is an
  [evaluation set](index.md#evaluation).
- **Functions** are written `package.module:function`, called without arguments, and must be installed. `provider` returns the
  [embedding provider](index.md#embedding-provider), `request` a function that takes an address and returns bytes, and `connection`
  one that returns a database connection.
- **PostgreSQL:** `kind = "postgresql"`, `schema = "..."` and `connection = "package.module:function"`, without `path`.
- **No secrets:** the functions get their own credentials. An unknown key is refused by its name, without its value.
- **The model stays out of an incident:** only `check`, `build`, `sample`, `rebuild` and `evaluate` import the module of the provider.
  So it needs a module of its own, with no other function of the file in it or below it, and the module of the connection
  must not import the model.
- **The file is as trusted as code**, because it names functions that are run.

## Steps

| Step | Arguments after the file | Result |
| --- | --- | --- |
| `list` | | All builds, and whether each is admitted under the ranking of the file |
| `check` | `--mode MODE`, `--without-provider` | The active build and the modes that can be served. Word search is enough unless `--mode` names another one |
| `build` | `--sample`, and the records as below | The new build, which is not active |
| `binding` | build id | The model, profile and ranking that an evaluation set for the build has to name |
| `evaluate` | build id | The report |
| `activate` | build id, `--keep N` | The active build, and builds that are not yet removed |
| `rollback` | build id of the build to leave | The same |
| `discard` | build id | `null` |
| `rebuild` | build id | The new build, with the same records and the model of the file |
| `sample` | the records as below | The sample, which is active |

**Records** come over HTTPS if the source file has `[pages]`: the newest release, or the one of `--release SOURCE=VERSION`. To read a
file of JSON lines instead, give `--records SOURCE=FILE` and `--release SOURCE=VERSION`, and `--retrieved SOURCE=TIME` if you know
when it was retrieved. `SOURCE=` can be left out if there is only one source and the value has no `=`.

## Output and exit codes

The result is one JSON document on standard output. What your functions print goes to standard error, but a process that they
start must not write to standard output. Standard error gets one line of JSON for each event, such as the progress of a
build. A failure prints no result, and its last line is `{"event": "error", "code": ..., "message": ..., "details": ...}`.

| Exit code | Meaning |
| --- | --- |
| 0 | Success, also if superseded builds are not yet removed |
| 1 | An unexpected error, with a traceback before the last line |
| 2 | A wrong call, deployment file, source file or evaluation set |
| 3 | A store that is missing, locked, damaged or of an unsupported schema, or a change that lost the race ten times |
| 4 | A failure in a function of yours. The message names the function and its error; for a connection only the type of the error, because its text can hold a password |
| 5 | A refusal by a rule: no build is active, a build is not admitted, a record does not fit, and so on |
| 130 | An interrupt from the keyboard |

- **5 with a result** means that the step was done and the result is not good enough: the evaluation did not pass, or the mode of
  `check` cannot be served.
- **The `code` of the error** says more than the exit code. A lock and an unsupported schema both end with 3, and only the
  first is worth another try.
- **An interrupted `build`** leaves no build that is served. Repeat it.
