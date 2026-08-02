"""Constraint puzzles with a verified-unique solution.

Arithmetic turned out to be the wrong instrument. Every arithmetic task built for this experiment
was solved at ceiling by the model under test once the token budget was large enough to let it
finish: 20 of 20 on five-step word problems, 14 of 15 on eighteen-operation chains, 11 of 12 on
twenty-step conditional chains. A comparison of reasoning methods on a saturated task can only
measure noise, because there is nothing left to improve.

Arithmetic was also slow, because the model shows its working: 24 seconds per call at twenty
steps, which makes a budget-matched three-condition experiment take hours of wall clock before a
single number exists.

Constraint puzzles fix both. They are genuinely hard for a small model, and the answer is three
words, so a call costs a fraction of the tokens.

Four people, not five. The solver is brute force over the whole assignment space, which is 24^3 =
13,824 candidates at four people and 120^3 = 1,728,000 at five, and it runs once per clue added
and once per clue removed during minimisation. Measured rather than estimated: generating twenty
five-person puzzles took 11,168 seconds, 558 seconds each, and one of the twenty still hit the
attempt limit. Four people is 0.9 seconds for five puzzles. A real constraint solver would fix
that; a second dependency and a second thing that can be subtly wrong would not obviously be an
improvement for a difficulty knob this experiment did not end up needing.

The uniqueness check is the part that matters. A puzzle with two consistent solutions has no
correct answer, and a model that picks the other one would be marked wrong for being right. Every
puzzle here is brute-forced over the whole assignment space and kept only if exactly one
assignment satisfies every clue. Clues are then removed one at a time for as long as uniqueness
survives, so what remains is a minimal set and the puzzle is as hard as its solution allows.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass


@dataclass
class Puzzle:
    id: str
    text: str
    answer: str          # the exact expected answer string, lowercased for comparison
    question: str
    solution: dict       # person -> {attr: value}, kept for the verifier
    n_clues: int
    seed: int

    def to_json(self) -> dict:
        return {"id": self.id, "text": self.text, "answer": self.answer,
                "question": self.question, "solution": self.solution,
                "n_clues": self.n_clues, "seed": self.seed}


PEOPLE = ["Ines", "Osei", "Wren", "Bram", "Nadia", "Kofi", "Lena", "Rafi"]
DRINKS = ["tea", "cocoa", "cider", "kefir", "juice"]
PETS = ["gecko", "ferret", "parrot", "axolotl", "tortoise"]
CITIES = ["Oslo", "Lima", "Perth", "Cairo", "Quito"]

ATTRS = [("drink", DRINKS), ("pet", PETS), ("city", CITIES)]


def _all_assignments(people, values):
    for perm in itertools.permutations(values, len(people)):
        yield dict(zip(people, perm))


def _solutions(people, attrs, clues):
    """Every assignment satisfying all clues. Brute force, which is fine at this size.

    Three attributes over four people is 24^3 = 13,824 candidates, checked in milliseconds. Using
    a real solver here would add a dependency and a second thing that could be wrong.
    """
    out = []
    name_a, vals_a = attrs[0]
    name_b, vals_b = attrs[1]
    name_c, vals_c = attrs[2]
    for a in _all_assignments(people, vals_a):
        for b in _all_assignments(people, vals_b):
            for c in _all_assignments(people, vals_c):
                cand = {p: {name_a: a[p], name_b: b[p], name_c: c[p]} for p in people}
                if all(fn(cand) for fn, _txt in clues):
                    out.append(cand)
                    if len(out) > 1:
                        return out
    return out


def _clue_bank(people, attrs, sol, rng):
    """Candidate clues, each a (predicate, English) pair.

    Every clue is generated FROM the true solution, so a clue is never false. Generating clues
    randomly and filtering for consistency would be the other way round, and would mostly produce
    unsatisfiable sets.
    """
    (na, _va), (nb, _vb), (nc, _vc) = attrs
    bank = []

    for p in people:
        for attr in (na, nb, nc):
            v = sol[p][attr]
            bank.append((lambda c, p=p, attr=attr, v=v: c[p][attr] == v,
                         f"{p}'s {attr} is {v}."))
            # A negative fact about somebody else, which is real information without giving the
            # pairing away.
            other = rng.choice([q for q in people if q != p])
            if sol[other][attr] != v:
                bank.append((lambda c, other=other, attr=attr, v=v: c[other][attr] != v,
                             f"{other}'s {attr} is not {v}."))

    # Links between two attributes of the same person, the clue type that actually forces
    # cross-referencing rather than direct lookup.
    for p in people:
        for x, y in ((na, nb), (nb, nc), (na, nc)):
            vx, vy = sol[p][x], sol[p][y]
            bank.append((lambda c, x=x, vx=vx, y=y, vy=vy:
                         any(v[x] == vx and v[y] == vy for v in c.values()),
                         f"Whoever has {x} {vx} also has {y} {vy}."))
            bank.append((lambda c, x=x, vx=vx, y=y, vy=vy:
                         not any(v[x] == vx and v[y] != vy for v in c.values()),
                         f"The person with {x} {vx} does not have any {y} other than {vy}."))
    rng.shuffle(bank)
    return bank


def make(seed: int, n_people: int = 4) -> Puzzle:
    """One puzzle with exactly one solution and a minimal clue set."""
    rng = random.Random(seed * 2654435761 + 17)
    for _attempt in range(60):
        people = rng.sample(PEOPLE, n_people)
        attrs = [(name, rng.sample(vals, n_people)) for name, vals in ATTRS]
        sol = {p: {} for p in people}
        for name, vals in attrs:
            shuffled = vals[:]
            rng.shuffle(shuffled)
            for p, v in zip(people, shuffled):
                sol[p][name] = v

        bank = _clue_bank(people, attrs, sol, rng)
        chosen = []
        for cand in bank:
            chosen.append(cand)
            sols = _solutions(people, attrs, chosen)
            if len(sols) == 1:
                break
        else:
            continue

        # Minimise: drop any clue the uniqueness does not depend on. A puzzle carrying redundant
        # clues is easier than its clue count suggests.
        i = 0
        while i < len(chosen):
            trial = chosen[:i] + chosen[i + 1:]
            if trial and len(_solutions(people, attrs, trial)) == 1:
                chosen = trial
            else:
                i += 1

        if not 4 <= len(chosen) <= 9:
            continue

        # The question must not be answered outright by a surviving clue. The first version picked
        # a target at random and regularly produced a puzzle whose clue 4 read "Ines's pet is
        # gecko" above the question "What is Ines's pet?". Every method scores 100% on that, and it
        # would have quietly diluted the whole experiment toward no difference.
        clue_text = " ".join(txt for _fn, txt in chosen)
        candidates = [(p_, a_) for p_ in people for a_ in (a[0] for a in attrs)
                      if f"{p_}'s {a_} is {sol[p_][a_]}." not in clue_text]
        if not candidates:
            continue
        target, attr_name = rng.choice(candidates)
        answer = sol[target][attr_name]
        question = f"What is {target}'s {attr_name}?"

        clue_lines = "\n".join(f"{i + 1}. {txt}" for i, (_fn, txt) in enumerate(chosen))
        text = (
            f"{', '.join(people[:-1])} and {people[-1]} each have a different drink, a different "
            f"pet, and live in a different city.\n"
            f"Drinks: {', '.join(sorted(attrs[0][1]))}. "
            f"Pets: {', '.join(sorted(attrs[1][1]))}. "
            f"Cities: {', '.join(sorted(attrs[2][1]))}.\n\n"
            f"Clues:\n{clue_lines}\n\n{question}")
        return Puzzle(id=f"Z{seed:04d}", text=text, answer=answer.lower(), question=question,
                      solution=sol, n_clues=len(chosen), seed=seed)
    raise RuntimeError(f"could not build a unique puzzle for seed {seed}")


def verify(p: Puzzle) -> bool:
    """Independent re-check that the stored answer follows from the stored solution."""
    target, attr = p.question.replace("What is ", "").replace("?", "").split("'s ")
    return p.solution[target][attr.strip()].lower() == p.answer


def make_set(n: int, *, n_people: int = 4, seed0: int = 1000) -> list:
    return [make(seed0 + i, n_people=n_people) for i in range(n)]
