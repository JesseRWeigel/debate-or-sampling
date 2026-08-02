#!/usr/bin/env bash
# Verification for debate-or-sampling.
#
# The claim is a comparison between reasoning methods, and a comparison is exactly the kind of
# result that can be wrong while every individual part works. The layers are aimed at that:
#
#   1  the unit suite, every assertion paired with a negative control, model replaced by a fake
#   2  scripts/check_independent.py, which imports nothing from debate/ and recomputes every
#      answer, every failure flag and every headline accuracy from the raw stored text
#   3  the budget match, checked as arithmetic on the recorded calls rather than trusted
#   4  the truncation accounting, because a call cut off before its answer is the failure this
#      whole project is about and it must never be silently scored as a wrong answer
#   5  the page rebuilt and compared byte for byte
#   6  the suite from outside the source tree
#   7  sabotages, each proved to have applied before its result counts
#   8  the README's numbers regenerated from the runs
#   9  hygiene: home paths, credentials, NUL bytes
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$PWD"
PY=python3

tilde() { printf '%s' "${1/#$HOME/\~}"; }

pass=0; fail=0
ok()  { printf '  ok    %s\n' "$1"; pass=$((pass+1)); }
bad() { printf '  FAIL  %s\n' "$1"; fail=$((fail+1)); }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "0. environment"
$PY --version | sed 's/^/        /'
ok "python present"

echo
echo "1. unit suite"
if $PY -m unittest discover -s tests >"$TMP/unit.log" 2>&1; then
  ok "$(grep -oE 'Ran [0-9]+ tests' "$TMP/unit.log" | grep -oE '[0-9]+') unit tests passed"
else
  bad "unit suite"
  grep -E 'FAIL:|Error|assert' "$TMP/unit.log" | head -20 | sed 's/^/        /'
fi

echo
echo "2. every recorded call re-derived by a checker that shares no code with the harness"
if $PY scripts/check_independent.py >"$TMP/indep.log" 2>&1; then
  sed 's/^/        /' "$TMP/indep.log"
  ok "independent re-derivation agrees with every record"
else
  bad "the independent checker disagrees with the recorded runs"
  tail -6 "$TMP/indep.log" | sed 's/^/        /'
fi

echo
echo "3. the checker really is independent"
# An independent checker that imports the thing it checks is not one. Checked by inspecting the
# import graph rather than by grepping for a string, so a re-export cannot slip past.
if $PY - <<'PY' >"$TMP/imports.log" 2>&1; then
import ast, pathlib, sys
src = pathlib.Path("scripts/check_independent.py").read_text()
tree = ast.parse(src)
bad = []
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        bad += [a.name for a in node.names if a.name.split(".")[0] == "debate"]
    elif isinstance(node, ast.ImportFrom):
        if (node.module or "").split(".")[0] == "debate":
            bad.append(node.module)
if bad:
    sys.exit(f"check_independent.py imports from debate/: {bad}")
print("check_independent.py imports nothing from debate/")
PY
  sed 's/^/        /' "$TMP/imports.log"; ok "the checker shares no code with the harness"
else
  bad "$(cat "$TMP/imports.log")"
fi

echo
echo "4. the budget match holds in the recorded calls"
# The entire comparison rests on debate and self-consistency spending the same number of calls.
# Counted from the records, not from the config that was meant to produce them.
if compgen -G "runs/compare*.jsonl" >/dev/null; then
  if $PY - <<'PY' >"$TMP/budget.log" 2>&1; then
import collections, glob, json, sys
paths = sorted(glob.glob("runs/compare*.jsonl"))
assert paths, "no comparison run"
for path in paths:
    lines = open(path, encoding="utf-8").read().splitlines()
    meta = json.loads(lines[0])["meta"]
    rows = [json.loads(l) for l in lines[1:] if l.strip()]
    per = collections.Counter(r["condition"] for r in rows)
    n = meta["n"]
    want = meta["agents"] * meta["rounds"]
    assert per["debate"] == n * want, f"{path}: debate made {per['debate']}, expected {n * want}"
    assert per["selfcon"] == n * want, f"{path}: selfcon made {per['selfcon']}, want {n * want}"
    assert per["single"] == n, f"{path}: single made {per['single']}, expected {n}"
    # The per-call budget must be identical across conditions. Matching only the call count would
    # still allow one long call to be compared against several short ones, which is the exact
    # confound this project is about.
    budgets = {c: {x["budget"] for x in rows if x["condition"] == c} for c in per}
    for cond, bs in budgets.items():
        assert bs == {meta["budget"]}, f"{path}: {cond} used {bs}, expected {meta['budget']}"
    print(f"{path}: debate {per['debate']}, selfcon {per['selfcon']}, single {per['single']}; "
          f"every call at {meta['budget']} tokens")
PY
    sed 's/^/        /' "$TMP/budget.log"; ok "debate and self-consistency spent the same budget"
  else
    bad "the budget match does not hold"; tail -4 "$TMP/budget.log" | sed 's/^/        /'
  fi
else
  bad "no runs/compare*.jsonl, so the comparison this project exists for was never run"
fi

echo
echo "5. a truncated call is never silently scored as a wrong answer"
if $PY - <<'PY' >"$TMP/trunc.log" 2>&1; then
import glob, json, sys
sys.path.insert(0, ".")
from debate.run import Call, Stats, _record
# A cut-off response with no answer line must land in `truncated`, not in `unparsed`, and must
# never be counted as an answer. This is the failure the whole project is about.
c = Call("p", "single", 10, 0, 0, None, "...still working", "length", 0.1)
s = Stats(); _record(s, c)
assert s.truncated == 1 and s.unparsed == 0 and s.empty == 0, vars(s)
# An empty response is its own category, separate from truncation.
c2 = Call("p", "single", 10, 0, 0, None, "", "length", 0.1)
s2 = Stats(); _record(s2, c2)
assert s2.empty == 1 and s2.truncated == 0, vars(s2)
# The control: a good answer lands in none of them, or the accounting is vacuous.
c3 = Call("p", "single", 100, 0, 0, "gecko", "ANSWER: gecko", "stop", 0.1)
s3 = Stats(); _record(s3, c3)
assert (s3.truncated, s3.empty, s3.unparsed) == (0, 0, 0), vars(s3)
# And in the real records, no call is marked correct while carrying no answer.
n = 0
for path in glob.glob("runs/*.jsonl"):
    for line in list(open(path, encoding="utf-8"))[1:]:
        r = json.loads(line)
        n += 1
        if r.get("answer") is None:
            assert not r.get("correct"), f"{path}: a call with no answer is marked correct"
print(f"failure accounting holds on {n} recorded calls")
PY
  sed 's/^/        /' "$TMP/trunc.log"; ok "truncated, empty and unparsed stay distinct"
else
  bad "a truncated call is being scored as an answer"; tail -5 "$TMP/trunc.log" | sed 's/^/        /'
fi

echo
echo "6. the page is rebuildable and matches its committed data"
if [ -f docs/index.html ]; then cp docs/index.html "$TMP/committed.html"; fi
if $PY scripts/build_docs.py >"$TMP/docs.log" 2>&1; then
  sed 's/^/        /' "$TMP/docs.log"
  if [ -f "$TMP/committed.html" ] && cmp -s docs/index.html "$TMP/committed.html"; then
    ok "docs/index.html is exactly what the committed runs produce"
  elif [ -f "$TMP/committed.html" ]; then
    bad "docs/index.html differs from a fresh build; run: python3 scripts/build_docs.py"
    cp "$TMP/committed.html" docs/index.html
  else
    ok "docs/index.html built (no previous copy to compare)"
  fi
else
  bad "the page could not be built"; tail -5 "$TMP/docs.log" | sed 's/^/        /'
fi

echo
echo "7. the suite passes from OUTSIDE the source tree"
OUT="$TMP/elsewhere"; mkdir -p "$OUT"
tar -cf - --exclude=.git --exclude=__pycache__ -C "$ROOT" . | tar -xf - -C "$OUT"
if ( cd / && $PY "$OUT/tests/test_debate.py" ) >"$TMP/outside.log" 2>&1; then
  n=$(grep -oE 'Ran [0-9]+ tests' "$TMP/outside.log" | grep -oE '[0-9]+')
  ok "all $n tests pass with CWD=/ against a copy at a different path"
else
  bad "the suite depends on being run from inside the source tree"
  tail -8 "$TMP/outside.log" | sed 's/^/        /'
fi

echo
echo "8. self-attack"
attack() {
  local name="$1" file="$2" old="$3" new="$4"
  local dir="$TMP/attack-$name"
  rm -rf "$dir"; mkdir -p "$dir"
  tar -cf - --exclude=.git --exclude=__pycache__ -C "$ROOT" . | tar -xf - -C "$dir"
  # Proved to have landed before its result counts. A sabotage that did not apply produces a
  # passing suite that reads as evidence the checks are weak.
  if ! $PY - "$dir/$file" "$old" "$new" <<'PY'
import sys, pathlib
path, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
p = pathlib.Path(path); t = p.read_text()
if old not in t:
    sys.exit(f"SABOTAGE DID NOT APPLY: {old!r} absent from {path}")
if old == new:
    sys.exit("SABOTAGE IS A NO-OP")
p.write_text(t.replace(old, new, 1))
PY
  then
    bad "sabotage \"$name\" did not apply, so it proves nothing"; return
  fi
  local urc irc
  set +e
  ( cd "$dir" && $PY -m unittest discover -s tests ) >"$TMP/$name-unit.log" 2>&1; urc=$?
  ( cd "$dir" && $PY scripts/check_independent.py ) >"$TMP/$name-ind.log" 2>&1; irc=$?
  set -e
  printf '        sabotage "%s": unit exit %s, independent-checker exit %s\n' "$name" "$urc" "$irc"
  if [ "$urc" -ne 0 ] || [ "$irc" -ne 0 ]; then
    ok "sabotage \"$name\" is caught"
  else
    bad "sabotage \"$name\" passed everything, so nothing tests this behaviour"
  fi
}

attack "truncation-scored-as-wrong" "debate/run.py" \
  "    elif c.truncated and c.answer is None:
        stats.truncated += 1" \
  "    elif False and c.truncated and c.answer is None:
        stats.truncated += 1"
attack "majority-returns-first" "debate/run.py" \
  "    best = max(counts.values())" "    best = min(counts.values())"
attack "debate-agents-see-their-own-answer" "debate/run.py" \
  "                    for j in range(agents) if j != a)" \
  "                    for j in range(agents))"
attack "selfcon-draws-one-sample" "debate/run.py" \
  "    for i in range(k):" "    for i in range(1):"
attack "extract-takes-the-first-answer" "debate/run.py" \
  "    return m[-1].strip().lower() if m else None" \
  "    return m[0].strip().lower() if m else None"

echo
echo "9. the README's numbers come from the runs"
if $PY - <<'PY' >"$TMP/readme.log" 2>&1; then
import pathlib, re, sys
sys.path.insert(0, "scripts")
from check_independent import check
text = pathlib.Path("README.md").read_text()
assert "TODO" not in text and "FIXME" not in text, "README contains a placeholder"
meta, sweep = check("runs/sweep.jsonl")
seen = 0
for budget, v in sweep.items():
    row = f"| `{budget}` | {v['correct']}/{v['n']} |"
    assert row in text, f"README is missing or stale for budget {budget}: expected {row!r}"
    seen += 1
assert seen == len(sweep), f"README documents {seen} budgets, the run has {len(sweep)}"
lo = min(v["accuracy"] for v in sweep.values())
hi = max(v["accuracy"] for v in sweep.values())
swing = f"{(hi - lo) * 100:.0f}"
assert swing in text, f"README does not state the measured swing of {swing} points"
print(f"README carries all {seen} sweep rows and the {swing}-point swing")
PY
  sed 's/^/        /' "$TMP/readme.log"; ok "README numbers regenerated and match"
else
  bad "README numbers are stale"; tail -5 "$TMP/readme.log" | sed 's/^/        /'
fi

echo
echo "10. no home paths, no secrets, no NUL bytes in tracked files"
if git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1; then
  hits=$(git -C "$ROOT" grep -In -e "/home/$(id -un)" -- . 2>/dev/null \
         | grep -v '^scripts/verify.sh' || true)
  if [ -z "$hits" ]; then ok "no absolute home paths in tracked files"
  else bad "absolute home paths found"; printf '%s\n' "$hits" | head -5 | sed 's/^/        /'; fi
  keys=$(git -C "$ROOT" grep -In -E 'sk-[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{36}|AKIA[0-9A-Z]{16}' \
         -- . 2>/dev/null || true)
  if [ -z "$keys" ]; then ok "no credential-shaped strings in tracked files"
  else bad "possible credential"; printf '%s\n' "$keys" | head -3 | sed 's/^/        /'; fi
  # One NUL byte makes a file binary to `git grep`, which then skips it silently and reports a
  # clean tree it never read. Done in Python because grep -P is not portable and fails open.
  if $PY - "$ROOT" <<'PY' >"$TMP/nul.log" 2>&1; then
import os, subprocess, sys
root = sys.argv[1]
files = subprocess.run(["git", "-C", root, "ls-files", "-z"], capture_output=True,
                       check=True).stdout.split(b"\0")
bad = [f.decode() for f in files if f and os.path.isfile(os.path.join(root, f.decode()))
       and b"\0" in open(os.path.join(root, f.decode()), "rb").read()]
if bad:
    sys.exit("files containing NUL, invisible to the secret scan: " + ", ".join(bad))
print(f"{sum(1 for f in files if f)} tracked files, none contain NUL")
PY
    sed 's/^/        /' "$TMP/nul.log"; ok "no tracked file is binary to the secret scan"
  else bad "$(cat "$TMP/nul.log")"; fi
else
  bad "not a git repo, cannot check tracked files"
fi

echo
printf '%d passed, %d failed\n' "$pass" "$fail"
[ "$fail" -eq 0 ] || { echo "VERIFY FAILED"; exit 1; }
echo "VERIFY OK"
