#!/bin/bash
# get.sh RUN: waits at most 9 minutes and writes the log of each job to ${LOGS:-/tmp}/try-<job>.txt
export R=$1; timeout 540 bash -c 'until [ "$(gh run view $R --json status -q .status)" = completed ]; do sleep 6; done'; sleep 3
gh run view $R --json jobs -q '.jobs[]|(.databaseId|tostring)+" "+.name+" "+.conclusion' | while read -r j rest; do gh api repos/hniedner/terminology-semantic-index/actions/jobs/$j/logs --allow-escape-sequences | sed 's/^[^ ]* //' > ${LOGS:-/tmp}/try-$j.txt; echo "=== $rest ${LOGS:-/tmp}/try-$j.txt"; done
