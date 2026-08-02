#!/usr/bin/env python3
"""An independent checker for the recorded runs.

Imports nothing from `debate/`. That is the point: the answer extractor, the majority vote and the
failure accounting are the things under test, and a checker built on them would agree with them
however wrong they were.

Everything here is recomputed from the raw response text stored in each record, and compared
against what the record claims. It also re-derives the per-condition accuracy from scratch, so a
headline number can never be a summary field nobody recomputed.

    python3 scripts/check_independent.py runs/sweep.jsonl runs/compare.jsonl
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

# Written independently of debate/run.py. Same intent, separate code.
ANS = re.compile(r"answer:\s*\**\s*([a-z][a-z-]*)", re.I)


def extract(text):
    hits = ANS.findall(text or "")
    return hits[-1].strip().lower() if hits else None


def load(path):
    with open(path, encoding="utf-8") as fh:
        head = json.loads(fh.readline())
        records = [json.loads(line) for line in fh if line.strip()]
    return head, records


def check(path):
    head, records = load(path)
    meta = head["meta"]
    puzzles = {p["id"]: p for p in head["puzzles"]}
    if not records:
        raise AssertionError(f"{path}: no call records")

    for i, r in enumerate(records):
        where = f"{path}:{i}"
        if r["puzzle_id"] not in puzzles:
            raise AssertionError(f"{where}: call references unknown puzzle {r['puzzle_id']}")

        # The stored answer must be what the stored raw text actually says.
        got = extract(r["raw"])
        if got != r["answer"]:
            raise AssertionError(
                f"{where}: record says answer {r['answer']!r} but the raw text yields {got!r}")

        # An empty response must be flagged empty and must carry no answer.
        if not r["raw"].strip():
            if not r["empty"]:
                raise AssertionError(f"{where}: empty response not flagged as empty")
            if r["answer"] is not None:
                raise AssertionError(f"{where}: an empty response produced an answer")

        # A truncated flag must agree with the recorded stop reason. Truncation is the failure
        # this project is about, so it cannot be inferred loosely.
        if r["truncated"] != (r["done_reason"] == "length"):
            raise AssertionError(
                f"{where}: truncated={r['truncated']} but done_reason={r['done_reason']!r}")

        if "correct" in r and r["answer"] is not None:
            want = puzzles[r["puzzle_id"]]["answer"]
            if r["correct"] != (r["answer"] == want):
                raise AssertionError(
                    f"{where}: correct={r['correct']} but answer {r['answer']!r} "
                    f"vs truth {want!r}")

    # Re-derive the headline numbers rather than reading a summary field.
    out = {}
    if meta["kind"] == "sweep":
        for budget in meta["budgets"]:
            rows = [r for r in records if r["budget"] == budget]
            n = len({r["puzzle_id"] for r in rows})
            correct = sum(1 for r in rows
                          if r["answer"] is not None
                          and r["answer"] == puzzles[r["puzzle_id"]]["answer"])
            # Two distinct ways a call fails to deliver an answer, kept apart because they look
            # different in the data and mean the same thing for the score. At a small budget this
            # model returns an EMPTY response, having spent the whole allowance on reasoning; a
            # different model returns partial text with done_reason "length". Both are calls that
            # never reached an answer, so both are reported and their sum is what drives accuracy.
            trunc = sum(1 for r in rows if r["truncated"] and r["answer"] is None
                        and r["raw"].strip())
            empty = sum(1 for r in rows if not r["raw"].strip())
            out[budget] = {"n": n, "correct": correct, "truncated": trunc, "empty": empty,
                           "no_answer": trunc + empty,
                           "accuracy": correct / n if n else 0.0}
    else:
        for cond in ("single", "selfcon", "debate"):
            rows = [r for r in records if r["condition"] == cond]
            if not rows:
                continue
            by_puzzle = {}
            for r in rows:
                # The final round is what a debate answers with; every sample counts for
                # self-consistency. Both reduce to "majority over the last round's answers".
                last_round = max(x["round"] for x in rows if x["puzzle_id"] == r["puzzle_id"])
                if r["round"] == last_round:
                    by_puzzle.setdefault(r["puzzle_id"], []).append(r["answer"])
            correct = 0
            for pid, answers in by_puzzle.items():
                counts = {}
                for a in answers:
                    if a is not None:
                        counts[a] = counts.get(a, 0) + 1
                if not counts:
                    continue
                best = max(counts.values())
                winner = next(a for a in answers if a is not None and counts.get(a) == best)
                correct += (winner == puzzles[pid]["answer"])
            trunc = sum(1 for r in rows if r["truncated"] and r["answer"] is None
                        and r["raw"].strip())
            empty = sum(1 for r in rows if not r["raw"].strip())
            out[cond] = {"n": len(by_puzzle), "correct": correct,
                         "calls": len(rows), "truncated": trunc, "empty": empty,
                         "no_answer": trunc + empty,
                         "accuracy": correct / len(by_puzzle) if by_puzzle else 0.0}
    return meta, out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        argv = [str(p) for p in sorted((pathlib.Path(__file__).resolve().parent.parent
                                        / "runs").glob("*.jsonl"))]
    if not argv:
        print("no run files to check", file=sys.stderr)
        return 2
    for path in argv:
        meta, out = check(path)
        print(f"{pathlib.Path(path).name}  ({meta['kind']}, model {meta['model']}, "
              f"n={meta['n']})")
        for key, v in out.items():
            print(f"    {str(key):>8}: {v['correct']}/{v['n']} = {v['accuracy']:.0%}  "
                  f"no-answer {v['no_answer']} (truncated {v['truncated']}, "
                  f"empty {v['empty']})"
                  + (f"  calls {v['calls']}" if "calls" in v else ""))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as e:
        print(f"MISMATCH: {e}", file=sys.stderr)
        sys.exit(1)
