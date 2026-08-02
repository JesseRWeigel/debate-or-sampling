# debate-or-sampling

**[Open the live page](https://jesserweigel.github.io/debate-or-sampling/)**

Multi-agent debate is supposed to beat a single answer. It usually does, and that is not
surprising, because debate with three agents over three rounds costs nine model calls and a single
answer costs one. The honest question is whether debate beats **self-consistency at the same
budget**: nine independent samples and a majority vote.

This set out to measure that. It ran into something bigger on the way.

Catalog task RSCH-047.

## Changing one number, and nothing else, moved accuracy 83 points

Same model, same 12 puzzles, same prompt, same temperature, same seeds. The only thing that varies
between these rows is `num_predict`, the per-call token budget.

| per-call budget | correct | accuracy | no answer |
|---|---|---|---|
| `300` | 2/12 | 17% | 10 |
| `600` | 6/12 | 50% | 6 |
| `1000` | 10/12 | 83% | 2 |
| `1600` | 12/12 | 100% | 0 |
| `2400` | 12/12 | 100% | 0 |

Look at the last column against the second. They are the same number.

**Every single wrong answer was a call that produced no answer at all.** At every budget, the model
got 100% of the questions it actually finished. The accuracy curve is not a reasoning curve; it is
the completion curve.

The mechanism is specific to how this model spends its allowance. gpt-oss reasons first and answers
last, so when the budget runs out it returns an *empty* response rather than a half-written one. An
empty response is indistinguishable, downstream, from a model that could not solve the problem.
Other models return partial text with a stop reason of `length`. Both are calls that never reached
an answer, and the harness counts them separately so neither can hide.

## The answer to the question

Three methods, budget matched: self-consistency draws exactly the nine samples debate spends on
calls, every call at the same per-call budget. Run twice.

| | starved, 600 tokens/call | adequate, 1600 tokens/call |
|---|---|---|
| one sample | 7/12 = 58% | 11/12 = 92% |
| debate 3x3 | 9/12 = 75% | 12/12 = 100% |
| self-consistency k=9 | **11/12 = 92%** | 12/12 = 100% |
| spread | **34 points** | **8 points** |

**At an adequate budget, debate and plain sampling are identical.** Both reach 12/12; the 8 points
they share over a single sample is the ordinary benefit of making nine calls instead of one, which
needs no theory of debate to explain.

**At a starved budget, debate is 17 points worse than plain sampling.** And it is not losing to
truncation: debate produced *fewer* calls with no answer than self-consistency did, 50 against 67,
and still scored lower. It was converging, and some of what it converged on was wrong. Showing
agents each other's answers makes them agree; agreement is not accuracy.

So for this model and this task, debate is more sampling with a worse aggregation rule. Every bit
of its apparent advantage over a single call is the extra calls, and the one thing peer exposure
added on top was a way to lose.

The spread between methods at an adequate budget is 8 points. The spread produced by changing
nothing but the token budget is 83. If a comparison of reasoning methods does not control the
second, it is not measuring the first.

## Why this wrecks a comparison of reasoning methods

Debate spends its budget across many short calls. A single sample spends it in one long call. If
the per-call budget is not held equal, the condition whose calls are shorter gets cut off more,
scores worse, and the difference gets written up as a fact about reasoning.

The direction is not even fixed. Give debate a generous per-call budget and a single sample a
stingy one, and debate wins. Reverse it and debate loses. Neither result is about debate.

This is cheap to rule out and almost never reported. State the per-call budget, and state what
fraction of calls hit it. If that fraction is not near zero, the experiment is measuring its own
ceiling.

### One number that differs between the two tables

The sweep reports 12/12 for a single sample at 1600 tokens; the comparison reports 11/12 for the
same condition at the same budget. They use different seed schemes (`seed + i` against
`seed + i*1000`), so they are different samples at temperature 0.8. That is ordinary variance on
twelve items and it is left visible rather than reconciled, because quietly aligning the seeds
would make the two tables agree without making either more true.

## The design

Three conditions, and the second one is the whole point:

- **single**: one sample. The baseline.
- **selfcon**: K independent samples, majority vote. No sample sees another.
- **debate**: N agents over R rounds; each round every agent sees the others' latest answers.

With K = N × R, self-consistency and debate spend exactly the same number of calls at exactly the
same per-call budget. `verify.sh` counts those calls from the recorded records and fails if they
differ, so the match is checked rather than intended.

Two details that would quietly turn debate into self-consistency by construction:

Peer answers are shown in a **fixed order by agent index**, never sorted by popularity. Ordering by
frequency would build the majority-vote effect into the prompt itself.

An agent is **never shown its own previous answer** as a peer. An agent reinforced by itself would
converge faster, and the measured convergence would partly be that. Both are asserted in tests.

## The task

Constraint puzzles with a **verified-unique** solution: four people, three attributes each, a
minimal clue set. Every puzzle is brute-forced over the whole assignment space and kept only if
exactly one assignment satisfies every clue, then clues are removed one at a time for as long as
uniqueness survives. A puzzle with two consistent solutions has no correct answer, and a model
picking the other one would be marked wrong for being right.

The question is also never answered outright by a surviving clue. The first version picked a target
at random and regularly produced a puzzle whose clue 4 read *"Ines's pet is gecko"* above the
question *"What is Ines's pet?"*. Every method scores 100% on that, and it would have quietly
diluted the whole experiment toward no difference.

### Arithmetic was tried first and abandoned

Four arithmetic generators are still in `debate/problems.py` because the truncation finding was
first measured on them, and because the record of what did not work is worth keeping. This model
solves all of them at ceiling once given room to finish:

| task | result at an adequate budget |
|---|---|
| five-step word problems | 20/20 |
| eighteen-operation chains | 14/15 |
| twenty-step conditional chains | 11/12 |

Every apparent difficulty in those tasks was truncation. At 350 tokens the five-step problems
scored 1/6; at 1400 the same twenty problems scored 20/20. Arithmetic was also slow, at 24 seconds
per call, because the model shows its working.

## Use

```bash
# Vary only the per-call budget. Run this first: it decides the budget everything else uses.
python3 scripts/experiment.py sweep --n 12 --budgets 300,600,1000,1600,2400

# The comparison, run at both a starved and an adequate budget.
python3 scripts/experiment.py compare --n 12 --budget 600  --agents 3 --rounds 3 --tag=-starved
python3 scripts/experiment.py compare --n 12 --budget 1600 --agents 3 --rounds 3 --tag=-adequate

# Recompute every number from the raw records, with code that shares nothing with the harness.
python3 scripts/check_independent.py

# Rebuild the page. Every number on it comes from runs/*.jsonl at build time.
python3 scripts/build_docs.py
```

## Verify

```
$ bash scripts/verify.sh
...
VERIFY OK
```

Ten layers:

1. The unit suite, every assertion paired with a negative control, the model replaced by a
   deterministic fake so the harness itself can be tested.
2. `scripts/check_independent.py`, which **imports nothing from `debate/`** and recomputes every
   answer, every failure flag and every headline accuracy from the raw stored response text.
3. That independence checked by inspecting the import graph with `ast`, not by grepping for a
   string, so a re-export cannot slip past.
4. The budget match counted from the recorded calls, including that every call used the same
   per-call budget. A match on call count alone would not be one.
5. The failure accounting: truncated, empty and unparsed stay distinct, and no call with no answer
   is ever marked correct.
6. The page rebuilt and compared byte for byte.
7. The suite re-run from `/` against a copy of the tree.
8. Five sabotages, each proved to have applied before its result counts.
9. This README's numbers regenerated from the runs.
10. No home paths, credentials, or NUL bytes in tracked files.

The sabotages are the ways this comparison could be quietly wrong: truncation scored as a wrong
answer, the majority vote returning the least common answer, debating agents shown their own
answers, self-consistency silently drawing one sample instead of K, and the answer extractor taking
the first `ANSWER:` line instead of the last.

## Layout

```
debate/puzzles.py           puzzle generator with a verified-unique solution
debate/problems.py          the arithmetic generators, kept for the record
debate/run.py               the three conditions and the call recorder
scripts/experiment.py       sweep and compare, writing runs/*.jsonl
scripts/check_independent.py the independent checker
scripts/build_docs.py       the page, generated from the runs
scripts/verify.sh           ten layers
runs/*.jsonl                every model call, with its raw text
tests/                      unit tests, each with a negative control
```

Python 3.9+, no dependencies. Model access through ollama.

Part of [722 things to build](https://github.com/JesseRWeigel/722-things-to-build).
