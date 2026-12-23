# Tools for work on the package that needs a server

Not part of the package; this branch is never merged. A run is started by a push to the branch `probe/opensearch`.

| File | What it does |
| --- | --- |
| `push.sh WORKFLOW FILE…` | `PROBE=<worktree of probe/opensearch> BASE=<commit>`: puts the workflow and the files (in `probe/`) on `BASE`, pushes, prints the run id |
| `get.sh RUN` | Waits at most 9 minutes and writes the log of each job to `$LOGS` |
| `ostest.yml` | The test files named in `probe/files`, on OpenSearch 2.19.0 and 3.10.1 |
| `mut5.yml`, `names.py`, `mm.toml`, `surv.py` | A mutation run in ten parts with one process per server, and the survivors without changed casts |
| `rights.yml`, `rights.py` | Which rights a reader and a builder need, with the security plugin |
| `probe2.py` | Two nodes: equal scores on both copies, and after a merge and a rebuilt replica. How the nodes start is in the workflow of the first probe, commit history of `probe/opensearch` |
| `tsi-cwait.sh PR SHA` | Waits for the checks and for a Copilot review of exactly this commit, prints the open threads |
| `tsi-50.sh` | 50 independent runs of a test file |
| `sources/` | Counts of the sources of judged queries (#85) |

Trap: with several mutmut processes on one server, mutants that change nothing counted as killed. Use
`--max-children 1`, and check that a mutant that only changes a `cast` survives.
