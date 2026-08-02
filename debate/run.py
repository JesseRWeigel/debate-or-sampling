"""The experiment: three reasoning conditions at a matched budget, plus a budget sweep.

The question this project exists to answer is whether multi-agent debate beats plain sampling, or
whether it is just more samples wearing a hat. Answering it honestly needs two things that are
easy to leave out.

BUDGET MATCHING. Debate with N agents over R rounds costs N*R model calls. Self-consistency with
K = N*R independent samples costs the same. Comparing debate against a SINGLE sample and declaring
victory is comparing nine calls against one, which proves only that nine is more than one. The
`selfcon` condition exists so the comparison is between two ways of spending the same budget.

PER-CALL TOKEN BUDGET. This is the one that nearly wrecked the project, and it is the reason
`sweep` exists as a first-class condition rather than a footnote. Debate spends its budget across
several short calls; a single long sample spends it in one. If a call is cut off before it reaches
its answer, that response is scored wrong, and a condition whose calls are shorter gets truncated
more. The measured effect is then a fact about `num_predict`, not about reasoning.

On this model and task, varying only the per-call budget moved accuracy from 0/20 to 9/10 with
nothing else changed. That is a larger swing than any debate-versus-sampling effect this
experiment could plausibly detect, so it is measured directly and reported first.

Every call is recorded, and every truncated or empty response is counted and reported rather than
silently scored as a wrong answer.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

OLLAMA = "http://localhost:11434"

ANSWER_RE = re.compile(r"ANSWER:\s*\**\s*([A-Za-z][A-Za-z-]*)", re.I)

SOLO_SUFFIX = ("\n\nThink it through concisely. "
               "End with a final line exactly: ANSWER: <one word>")

DEBATE_SUFFIX = ("\n\nOther solvers proposed the answers below. Consider them, then give your own "
                 "answer. You may keep your previous answer or change it.\n{peers}\n\n"
                 "Think it through concisely. End with a final line exactly: ANSWER: <one word>")


@dataclass
class Call:
    """One model call, recorded whether or not it produced a usable answer."""
    puzzle_id: str
    condition: str
    budget: int
    agent: int
    round: int
    answer: str | None
    raw: str
    done_reason: str
    seconds: float

    @property
    def truncated(self) -> bool:
        return self.done_reason == "length"

    @property
    def empty(self) -> bool:
        return not self.raw.strip()

    def to_json(self) -> dict:
        return {"puzzle_id": self.puzzle_id, "condition": self.condition, "budget": self.budget,
                "agent": self.agent, "round": self.round, "answer": self.answer,
                "done_reason": self.done_reason, "seconds": round(self.seconds, 2),
                "truncated": self.truncated, "empty": self.empty, "raw": self.raw}


@dataclass
class Stats:
    calls: int = 0
    truncated: int = 0
    empty: int = 0
    unparsed: int = 0
    seconds: float = 0.0
    reasons: list = field(default_factory=list)


def extract(text: str):
    """The last ANSWER: line, or None.

    Deliberately the LAST match rather than the first: a model that restates the instruction
    before answering would otherwise have its own quoted template read as its answer.
    """
    m = ANSWER_RE.findall(text or "")
    return m[-1].strip().lower() if m else None


def call(model: str, prompt: str, *, budget: int, seed: int, temperature: float,
         host: str = OLLAMA, timeout: int = 400) -> tuple:
    """One /api/chat call. Returns (content, done_reason, seconds).

    /api/chat with `think: "low"` rather than /api/generate with `think: false`. The latter is
    ignored by every reasoning model tried here: the model fills the budget with reasoning and
    returns an empty `response` with done_reason "length", which downstream looks exactly like a
    model that could not answer.
    """
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": "low",
        "options": {"num_predict": budget, "temperature": temperature, "seed": seed},
    }
    req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
    except urllib.error.URLError as err:
        raise RuntimeError(f"could not reach ollama at {host}: {err}") from err
    if "error" in d:
        raise RuntimeError(f"ollama refused: {d['error']}")
    msg = d.get("message") or {}
    return (msg.get("content") or ""), d.get("done_reason", ""), time.time() - t0


def _record(stats: Stats, c: Call):
    stats.calls += 1
    stats.seconds += c.seconds
    if c.empty:
        stats.empty += 1
    elif c.truncated and c.answer is None:
        stats.truncated += 1
    elif c.answer is None:
        stats.unparsed += 1


def majority(answers: list):
    """Most common non-None answer; None if there is nothing to count.

    Ties are broken by first appearance, which is deterministic given the call order. A random
    tiebreak would add variance that looks like a difference between conditions.
    """
    counts = {}
    for a in answers:
        if a is None:
            continue
        counts[a] = counts.get(a, 0) + 1
    if not counts:
        return None
    best = max(counts.values())
    for a in answers:
        if a is not None and counts.get(a) == best:
            return a
    return None


def run_single(puzzle, model, *, budget, seed, temperature, stats, calls, host=OLLAMA):
    """One sample. The baseline every other condition has to beat."""
    raw, dr, secs = call(model, puzzle.text + SOLO_SUFFIX, budget=budget, seed=seed,
                         temperature=temperature, host=host)
    c = Call(puzzle.id, "single", budget, 0, 0, extract(raw), raw, dr, secs)
    _record(stats, c)
    calls.append(c)
    return c.answer


def run_selfcon(puzzle, model, *, budget, k, seed, temperature, stats, calls, host=OLLAMA):
    """K independent samples, majority vote. No sample sees any other.

    This is the control that makes the debate number interpretable. Give it the same K that debate
    spends and the comparison is between two ways of spending one budget.
    """
    answers = []
    for i in range(k):
        raw, dr, secs = call(model, puzzle.text + SOLO_SUFFIX, budget=budget, seed=seed + i,
                             temperature=temperature, host=host)
        c = Call(puzzle.id, "selfcon", budget, i, 0, extract(raw), raw, dr, secs)
        _record(stats, c)
        calls.append(c)
        answers.append(c.answer)
    return majority(answers)


def run_debate(puzzle, model, *, budget, agents, rounds, seed, temperature, stats, calls,
               host=OLLAMA):
    """N agents over R rounds; each round every agent sees the others' latest answers.

    Peer answers are presented in a FIXED order determined by agent index, not by frequency or
    recency. Ordering by popularity would build the majority-vote effect into the prompt itself,
    and debate would then be self-consistency with extra steps by construction rather than by
    finding.

    Only the ANSWERS are shared, not the reasoning. Sharing full transcripts multiplies the token
    cost per round, which would break the budget match this experiment depends on.
    """
    current = [None] * agents
    for rnd in range(rounds):
        nxt = []
        for a in range(agents):
            if rnd == 0:
                prompt = puzzle.text + SOLO_SUFFIX
            else:
                peers = "\n".join(
                    f"- Solver {j + 1} answered: {current[j] if current[j] else 'no answer'}"
                    for j in range(agents) if j != a)
                prompt = puzzle.text + DEBATE_SUFFIX.format(peers=peers)
            raw, dr, secs = call(model, prompt, budget=budget, seed=seed + rnd * 100 + a,
                                 temperature=temperature, host=host)
            c = Call(puzzle.id, "debate", budget, a, rnd, extract(raw), raw, dr, secs)
            _record(stats, c)
            calls.append(c)
            nxt.append(c.answer)
        current = nxt
    return majority(current)
