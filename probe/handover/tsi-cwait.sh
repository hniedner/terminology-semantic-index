#!/bin/bash
# usage: tsi-cwait.sh PR SHA - bounded wait (24 min) for CI and an exact-head Copilot review; prints a compact state
export P=$1 H=$2; R=hniedner/terminology-semantic-index; export R
timeout 1440 bash -c 'until gh pr view $P -R $R --json reviews -q ".reviews[]|select(.author.login==\"copilot-pull-request-reviewer\")|.commit.oid" 2>/dev/null | grep -q $H && [ "$(gh pr checks $P -R $R --json bucket -q "(length>=19) and ([.[]|select(.bucket==\"pending\")]|length==0)" 2>/dev/null)" = true ]; do sleep 12; done'; echo "wait $?"
gh pr checks $P -R $R --json name,bucket -q '([.[]|.bucket]|group_by(.)|map([.[0],length])|tostring),(.[]|select(.bucket!="pass")|.name+" "+.bucket)' 2>/dev/null
gh pr view $P -R $R --json headRefOid,mergeStateStatus,reviews -q '.headRefOid+" "+.mergeStateStatus,([.reviews[]|select(.author.login=="copilot-pull-request-reviewer")][-1]|.commit.oid+"\n"+(.body|split("<details")[0]))' 2>/dev/null
gh api graphql -F n=$P -f query='query($n:Int!){repository(owner:"hniedner",name:"terminology-semantic-index"){pullRequest(number:$n){reviewThreads(first:100){nodes{id isResolved path line comments(first:1){nodes{body}}}}}}}' -q '.data.repository.pullRequest.reviewThreads.nodes[]|select(.isResolved|not)|.id+" "+.path+":"+(.line|tostring)+" "+.comments.nodes[0].body' 2>/dev/null
echo DONE; date
