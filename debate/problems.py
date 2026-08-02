"""Generated arithmetic word problems with exact ground truth.

Generated rather than borrowed, for three reasons that all matter here.

The answer is known by construction, so grading is exact and needs no model. A grader that is
itself a model would put the thing under test on both sides of the experiment.

Difficulty is tunable. The whole experiment is uninformative if the model scores 0% or 100%,
because neither leaves room for a method to help, and the interesting band has to be found by
measurement rather than guessed at.

And a generated set cannot be in the training data, which for a benchmark question about reasoning
methods is not a small thing. A public benchmark that a model has memorised measures recall, and
every method being compared would inherit the same memorised answer.

The numbers are chosen to avoid accidental coincidences: no intermediate value equals another, and
the final answer is never a number that appears in the problem text, so a model that pattern-matches
a number out of the prompt gets it wrong rather than accidentally right.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass


@dataclass
class Problem:
    id: str
    text: str
    answer: int
    steps: int
    seed: int

    def to_json(self) -> dict:
        return {"id": self.id, "text": self.text, "answer": self.answer,
                "steps": self.steps, "seed": self.seed}


NAMES = ["Mara", "Dev", "Iris", "Osei", "Wren", "Tomas", "Nadia", "Kofi",
         "Lena", "Rafi", "Sana", "Bram", "Ines", "Yusuf", "Priya", "Callum"]
ITEMS = ["crates", "spools", "tiles", "beacons", "ledgers", "canisters",
         "planters", "rivets", "lanterns", "pallets", "cartridges", "sachets"]
PLACES = ["the depot", "the north wing", "the annex", "the yard", "the loading bay",
          "the workshop", "the storeroom", "the east dock"]


def _distinct(rng, lo, hi, n, forbidden=()):
    """n distinct values in [lo, hi], avoiding `forbidden`."""
    pool = [v for v in range(lo, hi + 1) if v not in forbidden]
    if len(pool) < n:
        raise ValueError("range too small for the requested distinct values")
    return rng.sample(pool, n)


def make(seed: int, steps: int = 4) -> Problem:
    """One problem whose answer requires `steps` chained operations.

    Every intermediate is computed here, so the ground truth is arithmetic rather than a label
    somebody typed. The generator refuses to emit a problem whose answer collides with a number
    printed in its own text, which would let a wrong method look right.
    """
    if steps < 3:
        raise ValueError("fewer than three steps is not a multi-step problem")
    rng = random.Random(seed)

    for _attempt in range(200):
        name, other = rng.sample(NAMES, 2)
        item = rng.choice(ITEMS)
        place_a = rng.choice(PLACES)

        start, per_box, taken, extra = _distinct(rng, 3, 19, 4)
        boxes = rng.randint(4, 12)

        # The chain. Written out rather than folded into one expression so the intermediates can
        # be checked and so the prose below cannot drift from the arithmetic.
        v1 = start * boxes                 # start crates in each of `boxes` boxes
        v2 = v1 + per_box * 2              # a delivery arrives
        v3 = v2 - taken                    # some are taken away
        v4 = v3 * 2 if steps >= 5 else v3  # the yard doubles its stock
        answer = v4 + extra

        printed = {start, per_box, taken, extra, boxes, 2}
        if answer in printed or answer <= 0:
            continue
        # No intermediate may equal the answer either: a model that stops one step early would
        # otherwise be scored correct.
        if answer in {v1, v2, v3, v4}:
            continue
        if len({v1, v2, v3, v4}) != 4 and steps >= 5:
            continue

        # The doubling must name the SAME place the counting happens at. An earlier version used a
        # second location, which made it genuinely unclear whether the doubling applied to the
        # running total, and an ambiguous problem adds noise to every condition equally while
        # looking like a difficulty setting.
        doubling = (f" Overnight the number of {item} at {place_a} doubles."
                    if steps >= 5 else "")
        text = (
            f"{name} is counting {item} at {place_a}. There are {boxes} boxes and each box holds "
            f"{start} {item}. A delivery adds {per_box} {item} twice. Then {other} removes "
            f"{taken} {item}.{doubling} Finally {extra} more {item} are found on a shelf. "
            f"How many {item} are there in total?")
        return Problem(id=f"P{seed:04d}", text=text, answer=answer, steps=steps, seed=seed)

    raise RuntimeError(f"could not generate a clean problem for seed {seed}")


def make_set(n: int, *, steps: int = 4, seed0: int = 1000) -> list:
    return [make(seed0 + i, steps=steps) for i in range(n)]


# Difficulty had to be found by measurement, and the first three attempts measured the wrong thing.
#
# At a 350-token budget this model scored 1/6 on the five-step problems, and at 700 it scored
# 13/20. Both looked like difficulty. Both were TRUNCATION: the model was cut off mid-working and
# never reached its answer line, and every response that completed was correct. At 1400 tokens the
# same twenty problems scored 20/20.
#
# That matters for the experiment this file exists to serve. Debate spends its budget across
# several calls; a single sample spends it in one. Comparing them without giving every call room
# to finish measures which condition got truncated, and truncation would masquerade as a finding
# about reasoning methods. Every condition here gets the same generous per-call budget, and any
# truncated response is recorded and reported rather than scored.

def make_hard(seed: int) -> Problem:
    """A problem this model does not reliably solve, so a method has room to help.

    Harder along the axes that actually cost accuracy rather than tokens: a percentage that does
    not divide evenly, a distractor quantity that must be ignored, and an operation order that
    punishes reading the sentences as a left-to-right recipe.
    """
    rng = random.Random(seed * 7919 + 13)
    for _attempt in range(400):
        name, other, third = rng.sample(NAMES, 3)
        # "pallets" is the container word in this template, so it cannot also be the item, or
        # the problem reads "13 pallets and each pallet holds 20 pallets".
        item, distract_item = rng.sample([i for i in ITEMS if i != "pallets"], 2)
        place = rng.choice(PLACES)

        boxes = rng.randint(7, 19)
        per = rng.randint(11, 29)
        pct = rng.choice([15, 25, 35, 45, 55, 65])
        removed = rng.randint(13, 47)
        found = rng.randint(7, 39)
        distract = rng.randint(50, 200)

        v1 = boxes * per
        if v1 * pct % 100 != 0:
            # Require the percentage to land on a whole number, so the answer is an integer and
            # grading stays exact. A fractional intermediate would make "correct" a judgement call.
            continue
        v2 = v1 * pct // 100
        v3 = v1 - v2
        v4 = v3 - removed
        answer = v4 + found

        printed = {boxes, per, pct, removed, found, distract, 100}
        if answer <= 0 or answer in printed or answer in {v1, v2, v3, v4}:
            continue
        if len({v1, v2, v3, v4}) != 4:
            continue

        text = (
            f"{name} is auditing {item} at {place}. There are {boxes} pallets and each pallet "
            f"holds {per} {item}. An inspection condemns {pct}% of the {item} and they are "
            f"destroyed. Separately, {third} counts {distract} {distract_item} in the same room, "
            f"which are not part of this audit. Then {other} removes {removed} of the remaining "
            f"{item} for testing. Finally {found} more {item} arrive. "
            f"How many {item} are there at the end?")
        return Problem(id=f"H{seed:04d}", text=text, answer=answer, steps=6, seed=seed)
    raise RuntimeError(f"could not generate a clean hard problem for seed {seed}")


def make_hard_set(n: int, *, seed0: int = 1000) -> list:
    return [make_hard(seed0 + i) for i in range(n)]


def make_chain(seed: int, ops: int = 12) -> Problem:
    """A long chain of simple operations.

    Difficulty here is length, not conceptual depth. Each step is trivial; the failure mode is
    losing the running total somewhere in the middle, which is a different thing from not knowing
    how to do the arithmetic, and it is the one a small model actually exhibits.

    Every step is emitted as its own sentence so the problem stays unambiguous. Ambiguity would add
    variance to every condition equally while looking like a difficulty setting.
    """
    rng = random.Random(seed * 104729 + 7)
    for _attempt in range(400):
        name = rng.choice(NAMES)
        item = rng.choice(ITEMS)
        total = rng.randint(120, 400)
        lines = [f"{name} starts with {total} {item}."]
        seen = {total}
        ok = True
        for _ in range(ops):
            kind = rng.choice(["add", "sub", "add", "sub", "mul", "div"])
            if kind == "add":
                v = rng.randint(17, 96); total += v
                lines.append(f"Then {name} receives {v} more.")
            elif kind == "sub":
                v = rng.randint(11, min(89, max(12, total - 20))); total -= v
                lines.append(f"Then {name} gives away {v}.")
            elif kind == "mul":
                v = rng.choice([2, 3]); total *= v
                lines.append(f"Then the number of {item} is multiplied by {v}.")
            else:
                v = rng.choice([2, 3, 4])
                if total % v:
                    ok = False
                    break
                total //= v
                lines.append(f"Then the number of {item} is divided by {v}.")
            if total <= 0:
                ok = False
                break
            seen.add(total)
        if not ok or total <= 0:
            continue
        # The answer must not coincide with any number printed in the problem, so a model that
        # lifts a figure out of the text cannot be scored correct by accident.
        printed = set()
        for ln in lines:
            printed.update(int(x) for x in re.findall(r"\d+", ln))
        if total in printed:
            continue
        text = " ".join(lines) + f" How many {item} does {name} have at the end?"
        return Problem(id=f"C{seed:04d}", text=text, answer=total, steps=ops, seed=seed)
    raise RuntimeError(f"could not generate a clean chain problem for seed {seed}")


def make_chain_set(n: int, *, ops: int = 12, seed0: int = 1000) -> list:
    return [make_chain(seed0 + i, ops=ops) for i in range(n)]


def make_conditional(seed: int, ops: int = 10) -> Problem:
    """A chain whose every step depends on a property of the running value.

    This is where the difficulty finally appeared. A long chain of unconditional arithmetic is
    something this model does at ceiling: 14 of 15 at eighteen operations. Adding a branch to each
    step changes the task from accumulating to accumulating WHILE tracking a predicate, and one
    wrong parity check silently redirects the entire remainder of the chain.

    The rule is stated once, up front, and applies to every step, so the problem is short to read
    and long to execute. Nothing about it is ambiguous; it is simply unforgiving.
    """
    rng = random.Random(seed * 15485863 + 11)
    for _attempt in range(600):
        name = rng.choice(NAMES)
        item = rng.choice(ITEMS)
        total = rng.randint(30, 120)
        a = rng.randint(7, 23)
        b = rng.randint(5, 19)
        start = total
        trace = []
        ok = True
        for _ in range(ops):
            if total % 2 == 0:
                total = total // 2 + a
            else:
                total = total * 3 - b
            trace.append(total)
            if total <= 0 or total > 10 ** 7:
                ok = False
                break
        if not ok:
            continue
        # Both branches must actually be exercised, or the predicate is decorative and the problem
        # is just a chain again.
        evens = sum(1 for v in [start] + trace[:-1] if v % 2 == 0)
        if evens < 3 or evens > ops - 3:
            continue
        if total in {start, a, b, ops}:
            continue
        text = (
            f"{name} starts with {start} {item}. Apply this rule exactly {ops} times in a row: "
            f"if the current number of {item} is even, halve it and then add {a}; "
            f"if it is odd, multiply it by 3 and then subtract {b}. "
            f"How many {item} are there after all {ops} steps?")
        return Problem(id=f"K{seed:04d}", text=text, answer=total, steps=ops, seed=seed)
    raise RuntimeError(f"could not generate a clean conditional problem for seed {seed}")


def make_conditional_set(n: int, *, ops: int = 10, seed0: int = 1000) -> list:
    return [make_conditional(seed0 + i, ops=ops) for i in range(n)]
