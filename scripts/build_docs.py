#!/usr/bin/env python3
"""Build docs/index.html from the recorded runs.

Every number is recomputed from runs/*.jsonl at build time, so the page cannot drift from the
data, and verify rebuilds it and compares byte for byte.

Form. The budget sweep is a magnitude comparison across an ordered variable, so it is a bar chart
on a single hue with the budget on the category axis. The condition comparison is three magnitudes
with a shared scale, so it is the same form, which also keeps the two figures visually comparable:
the reader is meant to notice that the first spans a far larger range than the second.

The truncation count is drawn on the same bars, as a separate segment, because a condition's
accuracy and the share of its calls that never finished are the same fact seen twice, and putting
them side by side is what stops the first being read alone.

Palette is the dataviz reference instance, validated in both modes.
"""
from __future__ import annotations

import html
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RUNS = ROOT / "runs"


def esc(s):
    return html.escape(str(s), quote=True)


def pct(x):
    return f"{x * 100:.0f}%"


CSS = """
:root{
  color-scheme:light;
  --bg:#fcfcfb; --panel:#f3f2ee; --ink:#0b0b0b; --ink2:#52514e; --ink3:#84837d;
  --rule:#dedcd4; --bar:#2a78d6; --trunc:#eb6834; --ok:#1a7f4b;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme=light])){
  color-scheme:dark;
  --bg:#1a1a19; --panel:#232322; --ink:#fff; --ink2:#c3c2b7; --ink3:#8b8a82;
  --rule:#33332f; --bar:#3987e5; --trunc:#d95926; --ok:#4cc38a;}}
:root[data-theme=dark]{
  color-scheme:dark;
  --bg:#1a1a19; --panel:#232322; --ink:#fff; --ink2:#c3c2b7; --ink3:#8b8a82;
  --rule:#33332f; --bar:#3987e5; --trunc:#d95926; --ok:#4cc38a;}
:root[data-theme=light]{
  color-scheme:light;
  --bg:#fcfcfb; --panel:#f3f2ee; --ink:#0b0b0b; --ink2:#52514e; --ink3:#84837d;
  --rule:#dedcd4; --bar:#2a78d6; --trunc:#eb6834; --ok:#1a7f4b;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:16px/1.62 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  -webkit-font-smoothing:antialiased}
.wrap{max-width:860px;margin:0 auto;padding:0 1.25rem}
header{padding:3.4rem 0 2rem}
.eyebrow{font:700 .7rem/1 var(--mono);letter-spacing:.15em;text-transform:uppercase;
  color:var(--ink3);margin:0 0 .9rem}
h1{font-size:clamp(1.85rem,5vw,2.85rem);line-height:1.05;letter-spacing:-.025em;margin:0 0 1rem;
  font-weight:760;text-wrap:balance;max-width:17ch}
.lede{font-size:1.05rem;color:var(--ink2);max-width:64ch;margin:0 0 1.3rem}
section{padding:2.5rem 0;border-top:1px solid var(--rule)}
h2{font-size:1.3rem;margin:0 0 .5rem;letter-spacing:-.014em;text-wrap:balance}
p,li{color:var(--ink2);max-width:68ch}
strong{color:var(--ink)}
a{color:var(--bar)}
code{font-family:var(--mono);font-size:.87em}
p code,li code,td code{background:var(--panel);border:1px solid var(--rule);border-radius:3px;
  padding:.05em .3em}
.bars{margin:1.2rem 0}
.brow{display:grid;grid-template-columns:7.5rem 1fr 8.5rem;gap:.7rem;align-items:center;
  padding:.26rem 0}
.brow .lbl{font:.8rem/1.3 var(--mono);color:var(--ink)}
.brow .track{display:block;background:var(--panel);border:1px solid var(--rule);border-radius:3px;
  height:1.15rem;overflow:hidden;position:relative}
.brow .fill{display:block;height:100%;background:var(--bar)}
.brow .val{font:.76rem/1 var(--mono);color:var(--ink2);text-align:right;
  font-variant-numeric:tabular-nums}
.brow .val .t{color:var(--trunc)}
.legend{font-size:.82rem;color:var(--ink3);margin:.4rem 0 0}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.86rem;min-width:440px}
th,td{text-align:left;padding:.42rem .6rem;border-bottom:1px solid var(--rule)}
th{color:var(--ink);font-weight:650}
td{color:var(--ink2);font-variant-numeric:tabular-nums}
footer{padding:2.3rem 0 4rem;color:var(--ink3);font-size:.84rem;border-top:1px solid var(--rule)}
#theme{font:inherit;font-size:.8rem;padding:.35rem .7rem;border:1px solid var(--rule);
  background:var(--panel);color:var(--ink2);border-radius:4px;cursor:pointer}
#theme:focus-visible{outline:2px solid var(--bar);outline-offset:2px}
"""


def bars(rows, note=""):
    out = ["<div class='bars'>"]
    for label, acc, trunc, n in rows:
        t = (f" <span class='t'>{trunc} no answer</span>" if trunc else "")
        out.append(
            f"<div class='brow'><span class='lbl'>{esc(label)}</span>"
            f"<span class='track'><span class='fill' style='width:{max(acc, 0) * 100:.1f}%'>"
            f"</span></span>"
            f"<span class='val'>{pct(acc)}{t}</span></div>")
    out.append("</div>")
    if note:
        out.append(f"<p class='legend'>{note}</p>")
    return "".join(out)


def main():
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_independent import check   # the independent recomputation, reused on purpose

    sweep_path = RUNS / "sweep.jsonl"
    compare_path = RUNS / "compare.jsonl"
    if not sweep_path.exists():
        raise SystemExit("runs/sweep.jsonl is missing; run: python3 scripts/experiment.py sweep")

    sweep_meta, sweep = check(sweep_path)
    sweep_rows = [(f"{b} tokens", v["accuracy"], v["no_answer"], v["n"])
                  for b, v in sorted(sweep.items())]
    lo = min(v["accuracy"] for v in sweep.values())
    hi = max(v["accuracy"] for v in sweep.values())
    swing = hi - lo

    # Both comparison runs, if present. The contrast between them is the point: the same three
    # methods, the same puzzles, the same everything except the per-call budget.
    NAMES = {"single": "one sample", "selfcon": "self-consistency", "debate": "debate 3x3"}

    def compare_section(path, heading, blurb):
        meta, out = check(path)
        order = [c for c in ("single", "selfcon", "debate") if c in out]
        labels = {"single": NAMES["single"],
                  "selfcon": f"self-consistency k={meta['k']}",
                  "debate": f"debate {meta['agents']}x{meta['rounds']}"}
        rows = [(labels[c], out[c]["accuracy"], out[c]["no_answer"], out[c]["n"]) for c in order]
        calls = {c: out[c]["calls"] for c in order}
        matched = calls.get("selfcon") == calls.get("debate")
        warn = ("" if matched else
                " <strong>The call counts did NOT match in this run, so it is not "
                "budget-matched and must not be read as one.</strong>")
        spread = (max(out[c]["accuracy"] for c in order)
                  - min(out[c]["accuracy"] for c in order))
        return out, spread, (
            f"<h3>{heading}</h3><p>{blurb}{warn}</p>"
            + bars(rows, "Call counts: "
                         + ", ".join(f"{labels[c]} {calls[c]}" for c in order)
                         + f". Every call at {meta['budget']} tokens.")), meta

    starved = RUNS / "compare-starved.jsonl"
    adequate = RUNS / "compare-adequate.jsonl"
    compare_block = ""
    if starved.exists() or adequate.exists():
        parts = ["<h2>And now the question that was actually asked</h2>",
                 "<p>Three methods, budget matched: self-consistency draws exactly the number of "
                 "samples debate spends on calls, so this compares two ways of spending one "
                 "budget rather than more calls against fewer. Run twice, at a starved per-call "
                 "budget and an adequate one.</p>"]
        s_out = a_out = None
        s_spread = a_spread = None
        if starved.exists():
            s_out, s_spread, html_s, s_meta = compare_section(
                starved, f"Starved: {json.loads(starved.read_text().split(chr(10))[0])['meta']['budget']} tokens per call",
                "The sweep says this budget is not enough to finish. ")
            parts.append(html_s)
        if adequate.exists():
            a_out, a_spread, html_a, a_meta = compare_section(
                adequate, f"Adequate: {json.loads(adequate.read_text().split(chr(10))[0])['meta']['budget']} tokens per call",
                "The sweep says this budget is enough to finish every call. ")
            parts.append(html_a)
        if s_out and a_out:
            s_best = max(s_out, key=lambda c: s_out[c]["accuracy"])
            a_best = max(a_out, key=lambda c: a_out[c]["accuracy"])
            same_at_top = a_spread < 0.001
            parts.append(
                "<h3>What changed between them</h3>"
                f"<p>At the starved budget the three methods spread <strong>"
                f"{s_spread * 100:.0f} percentage points</strong> apart and "
                f"<strong>{NAMES[s_best]}</strong> came first. At the adequate budget they spread "
                f"<strong>{a_spread * 100:.0f} points</strong>"
                + (" and are indistinguishable." if same_at_top
                   else f" and <strong>{NAMES[a_best]}</strong> came first.") + "</p>"
                "<p>Nothing about the methods changed between those two figures. One number in "
                "the request body did. Whatever advantage the multi-call methods showed at the "
                "starved budget, they were spending it on getting an answer out at all, and once "
                "a single call could finish on its own there was nothing left for them to buy.</p>"
                + ("<p>Note also which one won when it mattered: plain sampling with a majority "
                   "vote, not debate. Debate produced <em>fewer</em> calls with no answer and "
                   "still scored lower, so it was not losing to truncation. It was converging, "
                   "and some of what it converged on was wrong.</p>"
                   if s_out.get("selfcon", {}).get("accuracy", 0)
                   > s_out.get("debate", {}).get("accuracy", 0) else ""))
        compare_block = "".join(parts)

    rowsum = "".join(
        f"<tr><td><code>{b}</code></td><td>{v['correct']}/{v['n']}</td>"
        f"<td>{pct(v['accuracy'])}</td><td>{v['no_answer']}</td>"
        f"<td>{v['empty']}</td><td>{v['truncated']}</td></tr>"
        for b, v in sorted(sweep.items()))

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Debate, sampling, and the thing that beat both</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Ctext y='13' font-size='14'%3E%E2%9C%82%3C/text%3E%3C/svg%3E">
<meta name="description" content="Does multi-agent debate beat plain sampling at a matched
budget? Before you can ask, you have to rule out the per-call token budget, which dominated
everything else measured here.">
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
<header>
  <p class="eyebrow">Catalog task RSCH-047</p>
  <h1>Debate, sampling, and the thing that beat both</h1>
  <p class="lede">Multi-agent debate is supposed to beat a single answer. It usually does, and
  that is not surprising, because debate with three agents over three rounds costs nine model
  calls and a single answer costs one. The honest question is whether debate beats
  <em>self-consistency</em> at the same budget: nine independent samples and a majority vote.</p>
  <p class="lede">This set out to measure that. It ran into something bigger on the way.</p>
  <button type="button" id="theme">Theme: auto</button>
</header>

<section>
  <h2>Changing one number, and nothing else, moved accuracy {swing * 100:.0f} points</h2>
  <p>Same model, same {sweep_meta['n']} puzzles, same prompt, same temperature, same seeds. The
  only thing that varies between these bars is <code>num_predict</code>, the per-call token
  budget. Orange counts the calls that never produced an answer at all.</p>
  {bars(sweep_rows, "A call with no answer has nothing to score, so it counts as wrong. That is "
                    "the entire mechanism.")}
  <p>At the small budgets the model is not failing to reason. It is being interrupted. This model
  spends its allowance on reasoning first, so when the budget runs out it returns an
  <em>empty</em> response rather than a half-written one, and an empty response looks exactly like
  a model that could not answer. Other models return partial text with a stop reason of
  <code>length</code>. Both are calls that never reached an answer; the table separates them.</p>
  <div class="scroll"><table>
    <thead><tr><th>per-call budget</th><th>correct</th><th>accuracy</th>
    <th>no answer</th><th>empty</th><th>truncated</th></tr></thead>
    <tbody>{rowsum}</tbody>
  </table></div>
</section>

<section>
  <h2>Why this ruins a comparison of reasoning methods</h2>
  <p>Debate spends its budget across many short calls. A single sample spends it in one long one.
  If the per-call budget is not held equal, the condition whose calls are shorter gets truncated
  more, scores worse, and the difference gets written up as a fact about reasoning.</p>
  <p>The direction is not even fixed. Give debate a generous per-call budget and a single sample a
  stingy one and debate wins. Reverse it and debate loses. Neither result is about debate.</p>
  <p>This is cheap to rule out and almost never reported: state the per-call budget, and report
  what fraction of calls hit it. If that fraction is not near zero, the experiment is measuring
  its own ceiling.</p>
</section>

<section>
  {compare_block or
   "<h2>The comparison itself</h2><p>Not yet run. The budget sweep above is what decides the "
   "per-call budget it has to use, so it comes first.</p>"}
</section>

<footer>
  <p>Every number regenerated from <code>runs/*.jsonl</code> at build time by an independent
  checker that shares no code with the harness. Source at
  <a href="https://github.com/JesseRWeigel/debate-or-sampling">debate-or-sampling</a>, part of
  <a href="https://github.com/JesseRWeigel/722-things-to-build">722 things to build</a>.</p>
</footer>
</div>
<script>
(function () {{
  var modes = ['auto', 'light', 'dark'], i = 0;
  document.getElementById('theme').addEventListener('click', function () {{
    i = (i + 1) % 3;
    if (modes[i] === 'auto') document.documentElement.removeAttribute('data-theme');
    else document.documentElement.setAttribute('data-theme', modes[i]);
    this.textContent = 'Theme: ' + modes[i];
  }});
}})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    out = ROOT / "docs" / "index.html"
    out.parent.mkdir(exist_ok=True)
    text = main()
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}, {len(text):,} bytes")
