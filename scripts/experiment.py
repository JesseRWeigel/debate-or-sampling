#!/usr/bin/env python3
"""Run the experiment and record every call.

Two parts, in this order for a reason.

`sweep` varies ONLY the per-call token budget, holding the model, the task, the temperature, the
seeds and the prompt fixed. It exists because the per-call budget turned out to dominate every
other factor measured here, and a reader should see that before being shown a comparison between
reasoning methods that costs less than the measurement error.

`compare` runs single, self-consistency and debate at a budget the sweep shows is adequate, with
self-consistency spending exactly the number of calls debate spends. That is the actual question.

Everything is written to runs/*.jsonl as it happens, so a killed run leaves usable data rather
than nothing, and so every number in the writeup can be recomputed from raw records.

    python3 scripts/experiment.py sweep   --n 20 --budgets 400,700,1000,1400,2000
    python3 scripts/experiment.py compare --n 30 --budget 2000 --agents 3 --rounds 3
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from debate.puzzles import make_set, verify          # noqa: E402
from debate.run import (OLLAMA, Stats, run_debate,   # noqa: E402
                        run_selfcon, run_single)

RUNS = ROOT / "runs"


def _puzzles(n, seed0):
    ps = make_set(n, seed0=seed0)
    bad = [p.id for p in ps if not verify(p)]
    if bad:
        # The ground truth is generated, so this should be impossible. If it ever fires, every
        # accuracy number below is meaningless and the run must not proceed.
        raise SystemExit(f"generated puzzles failed their own verifier: {bad}")
    return ps


def _write(path, puzzles, records, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"meta": meta,
                             "puzzles": [p.to_json() for p in puzzles]}, ensure_ascii=False) + "\n")
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def cmd_sweep(args):
    puzzles = _puzzles(args.n, args.seed0)
    budgets = [int(b) for b in args.budgets.split(",")]
    records = []
    print(f"budget sweep: {len(puzzles)} puzzles x {len(budgets)} budgets "
          f"= {len(puzzles) * len(budgets)} calls", flush=True)
    for budget in budgets:
        stats = Stats()
        calls = []
        correct = 0
        t0 = time.time()
        for i, p in enumerate(puzzles):
            got = run_single(p, args.model, budget=budget, seed=args.seed + i,
                             temperature=args.temperature, stats=stats, calls=calls,
                             host=args.host)
            correct += (got == p.answer)
        for c in calls:
            d = c.to_json()
            d["correct"] = (c.answer == next(p.answer for p in puzzles if p.id == c.puzzle_id))
            records.append(d)
        print(f"  budget {budget:5}: {correct}/{len(puzzles)} correct  "
              f"({correct / len(puzzles):.0%})  truncated {stats.truncated}  "
              f"empty {stats.empty}  unparsed {stats.unparsed}  "
              f"{time.time() - t0:.0f}s", flush=True)
    _write(RUNS / "sweep.jsonl", puzzles, records,
           {"kind": "sweep", "model": args.model, "budgets": budgets,
            "temperature": args.temperature, "n": len(puzzles), "seed": args.seed,
            "seed0": args.seed0})
    print(f"wrote {RUNS / 'sweep.jsonl'}")
    return 0


def cmd_compare(args):
    puzzles = _puzzles(args.n, args.seed0)
    k = args.agents * args.rounds
    records = []
    # Budget matched: self-consistency draws exactly as many samples as debate makes calls.
    print(f"comparison at budget {args.budget}: {len(puzzles)} puzzles, "
          f"debate {args.agents} agents x {args.rounds} rounds = {k} calls, "
          f"self-consistency k={k}, single k=1", flush=True)
    summary = {}
    for cond in ("single", "selfcon", "debate"):
        stats = Stats()
        calls = []
        correct = 0
        t0 = time.time()
        for i, p in enumerate(puzzles):
            seed = args.seed + i * 1000
            if cond == "single":
                got = run_single(p, args.model, budget=args.budget, seed=seed,
                                 temperature=args.temperature, stats=stats, calls=calls,
                                 host=args.host)
            elif cond == "selfcon":
                got = run_selfcon(p, args.model, budget=args.budget, k=k, seed=seed,
                                  temperature=args.temperature, stats=stats, calls=calls,
                                  host=args.host)
            else:
                got = run_debate(p, args.model, budget=args.budget, agents=args.agents,
                                 rounds=args.rounds, seed=seed, temperature=args.temperature,
                                 stats=stats, calls=calls, host=args.host)
            correct += (got == p.answer)
            if (i + 1) % 5 == 0:
                print(f"    {cond} {i + 1}/{len(puzzles)}: {correct} correct so far, "
                      f"{stats.calls} calls, {time.time() - t0:.0f}s", flush=True)
        answers = {}
        for c in calls:
            d = c.to_json()
            answers.setdefault(c.puzzle_id, []).append(c.answer)
            records.append(d)
        summary[cond] = {"correct": correct, "n": len(puzzles), "calls": stats.calls,
                         "truncated": stats.truncated, "empty": stats.empty,
                         "unparsed": stats.unparsed, "seconds": round(stats.seconds, 1)}
        print(f"  {cond:8}: {correct}/{len(puzzles)} ({correct / len(puzzles):.0%})  "
              f"{stats.calls} calls  truncated {stats.truncated}  empty {stats.empty}  "
              f"{time.time() - t0:.0f}s", flush=True)
    _write(RUNS / f"compare{args.tag}.jsonl", puzzles, records,
           {"kind": "compare", "model": args.model, "budget": args.budget,
            "agents": args.agents, "rounds": args.rounds, "k": k,
            "temperature": args.temperature, "n": len(puzzles), "seed": args.seed,
            "seed0": args.seed0, "summary": summary})
    print(f"wrote {RUNS / f'compare{args.tag}.jsonl'}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="experiment", description=__doc__)
    p.add_argument("-m", "--model", default="gpt-oss:20b")
    p.add_argument("--host", default=OLLAMA)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=500)
    p.add_argument("--seed0", type=int, default=4000)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sweep", help="vary only the per-call token budget")
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--budgets", default="400,700,1000,1400,2000")
    s.set_defaults(func=cmd_sweep)

    c = sub.add_parser("compare", help="single vs self-consistency vs debate, budget matched")
    c.add_argument("--n", type=int, default=30)
    c.add_argument("--budget", type=int, default=2000)
    c.add_argument("--agents", type=int, default=3)
    c.add_argument("--rounds", type=int, default=3)
    c.add_argument("--tag", default="", help="suffix for the output file")
    c.set_defaults(func=cmd_compare)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
