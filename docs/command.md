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
fetch = "colour_index.http:fetch"
keep = 1                               # earlier builds that activate and sample keep

[store]
kind = "sqlite"
path = "index.sqlite3"

[ranking]
lexical_weight = 0.3
vector_weight = 0.7
```

- **Required** are `format` and `[store]`. Everything else is needed only by the steps that use it, and the ranking shown is the
  default.
- **Plurals:** set `plurals = "english_v1"` in `[ranking]` to select the English rule for lexical searches. Omit both
  weights to keep the default weights. The default for `plurals` is `"off"`.
- **Preferred name first:** set `preferred_name_first = true` in `[ranking]` to order exact-name matches by their
  kind in the profile before key and source. It defaults to `false`; you may omit both weights.
- **Paths** in this file are relative to it, and paths in arguments, such as those of `--records`, `--questions` and `--to`, to the current directory. In this file, a text that looks like the address of a server, including `password=`, `passwd=` or `pwd=`, is refused unless a file of this name is there. `export --to` likewise refuses an address as a new folder, before opening the store or making the folder. Other path arguments treat it as a path that is not there. `sources` are [source files](index.md#source-files), `evaluation` is an
  [evaluation set](index.md#evaluation).
- **PostgreSQL:** `kind = "postgresql"`, `schema = "..."`, `role = "..."` and `connect = "package.module:function"`, without `path`. `role` is the role with whose rights
  every step works: the login of the connection, or one that was granted to it ([rights and time limits](adopting.md#what-the-application-supplies)). `statement_timeout = 5.0` is optional, in seconds, for each statement. **Without it `tsi` promises no time limit.**
- **OpenSearch:** `kind = "opensearch"`, `prefix = "..."` and `send = "package.module:function"`, without `path`.
- **No secrets:** the functions get their own credentials. An unknown key is refused by its name, without its value.
- **The model stays out of an incident:** only `check`, `build`, `sample`, `rebuild`, `evaluate` and `compare` import the module of the provider.
  So it needs a module of its own, with no other function of the file in it or below it, and the module of `connect` or
  `send` must not import the model.
- **The file is as trusted as code**, because it names functions that are run.

**Your functions** are written `package.module:function`, and their module must be installed:

| Key | Called with | How often | Returns |
| --- | --- | --- | --- |
| `provider` | Nothing | Once in a step that needs the model | The [embedding provider](index.md#embedding-provider) |
| `fetch` | The address of a page or of the newest release | Once for each address | The answer as `bytes` |
| `connect`, in `[store]` | Nothing | Once for each transaction. The store closes the connection at the end. A pool can lend it only if `close()` gives it back, as in `ConnectionPool` of psycopg_pool with `close_returns=True`. Connections of SQLAlchemy and DBUtils are refused | A DB-API connection to PostgreSQL that is not in the middle of a transaction ([time limits, roles and pools](adopting.md#what-the-application-supplies)) |
| `send`, in `[store]` | A method, a path and a body, which is `bytes` or `None` | Once for each request | The status and the body as `bytes`, also of a refusal such as 404. It raises an `OSError` if there is no answer, and a `TimeoutError` if it stopped waiting. So a missing file of a key also looks like a server that does not answer; the message names the type, such as `FileNotFoundError` |

`provider` makes something that the step then uses, because loading a model takes long and happens once. `fetch`, `connect` and `send` are
used as they are, like the arguments of the same name in Python.

## Steps

| Step | Arguments after the file | Result |
| --- | --- | --- |
| `list` | | All builds, and whether each is admitted under the ranking of the file |
| `check` | `--mode MODE`, `--without-provider` | The active build and the modes that can be served. Word search is enough unless `--mode` names another one |
| `build` | `--sample`, and the records as below | The new build, which is not active |
| `binding` | build id | The model, profile and ranking that an evaluation set for the build has to name |
| `evaluate` | build id | The report |
| `compare` | build id, `--questions FILE`, `--final` | Other rankings on the build, [measured with your questions](index.md#comparing-rankings) |
| `activate` | build id, `--keep N` | The active build, and builds that are not yet removed |
| `rollback` | build id of the build to leave | The same |
| `discard` | build id | `null` |
| `export` | build id, `--to FOLDER` | The folder with [the embedded texts and their vectors](index.md#vectors-for-other-programs), and the manifest |
| `rebuild` | build id | The new build, with the same records and the model of the file |
| `sample` | the records as below; of several with one key in a file of `--records` the last one counts | The sample, which is active |

**Activating a sample keeps finished production builds that have never been active.** They take space until a production activation
or `discard`. A 1.0.x writer on the collection still deletes them. A production activation still deletes other finished builds that
were never active; `--keep` counts only builds that were active before. Keep samples in [a collection of their own](index.md#builds).
Once a production build is active, `sample` is refused in its collection. If any source's release differs from the active sample, whether discovered or set by `--release`, the supplied records alone become the new sample.

**Records** come over HTTPS if the source file has `[pages]`: the newest release, or the one of `--release SOURCE=VERSION`. To read a
file of JSON lines instead, give `--records SOURCE=FILE` and `--release SOURCE=VERSION`, and `--retrieved SOURCE=TIME` if you know
when it was retrieved. `SOURCE=` can be left out if there is only one source and the value has no `=`.

## Output and exit codes

The result is one JSON document on standard output. What your functions print during the step goes to standard error, but a process that they
start, a library that writes past Python, and a thread that still runs when the step ends must not write to standard output. Standard error gets one line of JSON for each event, such as the progress of a
build. A failure prints no result, and its last line is `{"event": "error", "code": ..., "message": ..., "details": ...}`.

| Exit code | Meaning |
| --- | --- |
| 0 | Success, also if superseded builds are not yet removed |
| 1 | An unexpected error, with a traceback before the last line |
| 2 | A wrong call, deployment file, source file, evaluation set or file of questions |
| 3 | A store that is missing, locked, damaged or of an unsupported schema, or a change that lost the race ten times |
| 4 | A failure in a function of yours. The message names the function and the type of its error, and the details say how the function is called. For `fetch` both also name the source, the number of the request and the address without its query |
| 5 | A refusal by a rule: no build is active, a build is not admitted, a record does not fit, and so on |
| 130 | An interrupt from the keyboard |

- **5 with a result** means that the step was done and the result is not good enough: the evaluation did not pass, or the mode of
  `check` cannot be served.
- **`--show-errors`,** after any step, prints the whole traceback of an error on standard error before the last line, with the errors of your functions and of the database driver as they are. It can hold a password, also the one of an address that was given as an argument.
  Without it only their type is told, because the text can hold a password or a key. So do not use the flag where standard error is kept in a log that others read.
  It shows the error that ends the step, not one that an event reports, such as a removal that failed.
- **What a message quotes of your arguments:** an ordinary name, number or path: letters and digits of any script, blanks, `. _ - + , ( ) / \ ~`, the disk of Windows, and what is there under any name. Beside that a time, and a web address without user, query and fragment as a release. For the id of a build only up to 32 signs `0` to `9` and `a` to `f`. Nothing that begins with a hyphen. With any other argument the message is left out: it names the option or the place of the argument, and the details keep their names but not each text. What `tsi` does not know as an argument is named by its place alone. **Do not pass passwords as arguments:** a password alone in the place of a file or of a release looks like the name of a file or of a release.
- **What is told without the flag too:** the first line of what PostgreSQL says about a statement after the connection was made; the text of an error class of this package that your
  provider raises; an error in an object that a function of yours returned, if it is not an error of the database driver; and what Python or a library prints itself, such as from a thread.
- **The `code` of the error** says more than the exit code. A lock (`store_locked`) and an unsupported schema
  (`unsupported_format`) both end with 3, and only the first is worth another try. After a time limit (`store_timeout`), also 3, a step that reads may be repeated once, after a pause. Look with `tsi list` before you repeat one that writes.
- **If nobody reads standard error any more,** the step goes on, with its result and its exit code, also if your functions print. If they write bytes to it or give it to a process, their error counts. An interrupt in the first moment, while Python still starts, ends without the last line.
- **After an interrupted `build`,** run `tsi list` first: the build may already be complete. Repeat it only if it did not complete.
