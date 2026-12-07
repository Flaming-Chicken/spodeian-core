#!/usr/bin/env bash
# Self-check of the runner and hook in a throwaway repository: bash tools/test-pre-push.sh
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
git init -q .
git config user.name test && git config user.email test@users.noreply.github.com
mkdir -p tools .githooks
cp "$here/tools/local-ci.sh" tools/
cp "$here/.githooks/pre-push" .githooks/
echo target/ >.gitignore
echo 'step "outcome" test ! -f broken' >tools/ci-steps.sh
commit() { git add -A && git commit -qm "$1" && git rev-parse HEAD; }
push() { echo "ref $1 refs/heads/$2 0" | bash .githooks/pre-push >/dev/null 2>&1; }
expect() { # wanted exit status, description, command...
  local want=$1 what=$2 got=0
  shift 2
  "$@" || got=1
  [ $got = "$want" ] || { echo "FAILED: $what"; exit 1; }
}
good=$(commit good)
expect 0 "a passing commit may reach main (checks run by the hook)" push "$good" main
touch broken
bad=$(commit bad)
expect 1 "a failing commit may not reach main" push "$bad" main
expect 0 "dev is never held up" push "$bad" dev
expect 0 "the passing record still counts" push "$good" main
rm broken
unchecked=$(commit fixed)
git checkout -q "$good"
expect 1 "an unchecked commit that is not checked out is refused" push "$unchecked" main
git checkout -q "$unchecked"
touch dirty
expect 1 "no record is made from a dirty tree" push "$unchecked" main
expect 1 "main may not be deleted" push 0000000000000000000000000000000000000000 main
echo "pre-push: all cases pass"
