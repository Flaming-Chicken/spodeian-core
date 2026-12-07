#!/usr/bin/env bash
# Runs this repo's checks (tools/ci-steps.sh), records pass or fail for the commit and posts
# the `local-ci` status. The same file in every repo (ecosystem plan §11.4).
#
#   bash tools/local-ci.sh
#
# Logs are in target/local-ci/. A result is recorded only for a clean working tree, because
# otherwise it would not describe the commit.
set -u
cd "$(git rev-parse --show-toplevel)" || exit 2
LOG=${LOG:-target/local-ci}
mkdir -p "$LOG"
fail=0
skipped=()

step() { # name, command...
  local name=$1 log
  shift
  log="$LOG/$(printf '%s' "$name" | tr -c 'A-Za-z0-9' '_').log"
  if "$@" >"$log" 2>&1; then echo "PASS $name"; else
    echo "FAIL $name (see $log)"
    fail=1
  fi
}
skip() { # name, reason
  echo "SKIP $1 ($2)"
  skipped+=("$1")
}

clean() { [ -z "$(git status --porcelain)" ]; }
sha=$(git rev-parse HEAD)
was_clean=0
clean && was_clean=1

. tools/ci-steps.sh

if [ $fail = 0 ]; then result=pass state=success; else result=fail state=failure; fi
if [ $was_clean = 1 ] && clean && [ "$(git rev-parse HEAD)" = "$sha" ]; then
  records="$(git rev-parse --git-common-dir)/local-ci"
  mkdir -p "$records" && echo "$result" >"$records/$sha"
  description=$result
  [ ${#skipped[@]} -gt 0 ] && description="$result; skipped: ${skipped[*]}"
  # GitHub only takes a status for a commit it has, and descriptions of 140 characters.
  gh api "repos/{owner}/{repo}/statuses/$sha" -f context=local-ci -f state=$state \
    -f description="${description:0:140}" >/dev/null 2>&1 ||
    echo "note: status not posted (push the commit, then run again)"
  echo "recorded $result for $sha"
else
  echo "not recorded: commit your changes first"
fi
exit $fail
