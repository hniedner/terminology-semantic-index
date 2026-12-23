#!/bin/bash
# tsi-runs.sh RUN...: waits at most 9.5 minutes until one of these runs is complete
export RUNS="$*"; timeout 570 bash -c 'while :; do for r in $RUNS; do s=$(gh run view $r --json status,conclusion -q ".status+\" \"+.conclusion"); case "$s" in completed*) echo "$r $s"; exit;; esac; done; sleep 20; done'; echo "end $?"
