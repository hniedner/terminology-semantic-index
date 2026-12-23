#!/bin/bash
# push.sh WORKFLOW FILE...: runs the workflow with the committed state of ${BASE:-origin/main} and these files in probe/; prints the run id
cd "${PROBE:?the worktree of the branch probe/opensearch}" || exit 1
git fetch -q origin && git read-tree -u --reset ${BASE:-origin/main} && mkdir -p probe && cp "$1" .github/workflows/probe.yml; shift; [ $# -gt 0 ] && cp "$@" probe/; date > probe/stamp
git add -A && git commit -qm "chore: run (temporary)

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>" && git push -q origin probe/opensearch 2>&1 | grep -v remote
export SHA=$(git rev-parse HEAD); timeout 60 bash -c 'until gh run list --branch probe/opensearch --commit $SHA --json databaseId -q ".[0].databaseId" | grep .; do sleep 3; done'
