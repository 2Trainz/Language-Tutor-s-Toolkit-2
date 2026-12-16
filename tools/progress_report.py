r"""A picture of one learner's progress in one language, from the learning record. Reads only; writes one HTML file.

Sources: data/learners/<user>/<lang>/events.jsonl (written by the server from the next restart on),
backfill.jsonl beside it (tools/ledger_backfill.py, from tutor.log), and data/progress.json for where each word stands
today. Output: data/learners/<user>/<lang>/report.html.

Run:  ..\manga-japanese\pc-helper\.venv\Scripts\python.exe -I -X utf8 tools\progress_report.py
"""
import collections, datetime as dt, html, io, json, os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
esc = html.escape


def rows(fn):
    if not os.path.exists(fn):
        return []
    out = []
    for l in io.open(fn, encoding="utf-8"):
        try:
            out.append(json.loads(l))
        except Exception:
            pass
    return out


def tool_of(about):
    a = re.sub(r"^[①-⑳]\s*", "", str(about or "")).strip()
    low = a.lower()
    if " · " in a: return "A piece you asked about"
    if low.startswith("gist"): return "Gist"
    if low.startswith("check"): return "Check"
    if low.startswith("sentence"): return "Sentences"
    if low.startswith("recall"): return "Word recall"
    if low.startswith("review"): return "Review"
    if low.startswith("question"): return "Questions"
    return "Words"


def how(e):
    """first try / after work / not reached, for one question worked through"""
    if e.get("outcome") in ("got",):
        first = e.get("first")
        if first == "got_it" or (not first and int(e.get("turns", 0) or 0) <= 1): return "first"
        return "work"
    if e.get("outcome") in ("stopped", "error"): return None
    return "not"


def bar(parts, total, w=360, h=14):
    """parts: [(n, css class)]"""
    if not total: return ""
    x, out = 0, []
    for n, c in parts:
        ww = w * n / total
        if ww > 0: out.append(f'<rect x="{x:.1f}" y="0" width="{max(ww - 1, 0.5):.1f}" height="{h}" rx="3" class="{c}"/>')
        x += ww
    return f'<svg width="{w}" height="{h}" role="img">' + "".join(out) + "</svg>"


def main(user="main", lang="ja"):
    d = os.path.join(HERE, "data", "learners", user, lang)
    ev = rows(os.path.join(d, "backfill.jsonl")) + rows(os.path.join(d, "events.jsonl"))
    ev.sort(key=lambda e: e.get("at", ""))
    prog = json.load(io.open(os.path.join(HERE, "data", "progress.json"), encoding="utf-8")) if (user, lang) == ("main", "ja") else {}
    items = list((prog.get("items") or {}).values())
    today = dt.date.today().isoformat()

    circles = [(e, how(e)) for e in ev if e.get("kind") == "circle"]
    circles = [(e, h) for e, h in circles if h]
    n = len(circles); nf = sum(1 for _, h in circles if h == "first"); nw = sum(1 for _, h in circles if h == "work")
    days = sorted({e["at"][:10] for e in ev if e.get("at")})
    unsure = sum(1 for e, _ in circles if e.get("sure") is False)

    def stand(it):
        if it.get("streak", 0) <= 0: return "miss"
        return "due" if (it.get("due") or "") <= today else "ok"
    st = collections.Counter(stand(it) for it in items)

    by_day = collections.OrderedDict()
    for e, h in circles: by_day.setdefault(e["at"][:10], collections.Counter())[h] += 1
    by_tool = collections.OrderedDict((k, collections.Counter()) for k in ["Gist", "Words", "Word recall", "Sentences", "Check", "Review", "Questions", "A piece you asked about"])
    for e, h in circles: by_tool[tool_of(e.get("about"))][h] += 1
    pitch = [e for e in ev if e.get("kind") == "pitch"]
    pok = sum(1 for e in pitch if e.get("ok"))
    shadow = []
    for tid, t in (prog.get("texts") or {}).items():
        for k, v in (t.get("shadow") or {}).items(): shadow.append((t.get("title") or tid, int(k), int(v)))
    live_shadow = collections.defaultdict(list)
    for e in ev:
        if e.get("kind") == "shadow": live_shadow[(e.get("text"), e.get("sentence"))].append(int(e.get("score", 0)))

    def fig(v, label, sub=""):
        return f'<div class="fig"><div class="n">{v}</div><div class="l">{esc(label)}</div><div class="s">{esc(sub)}</div></div>'
    def line(label, c, total_w=None):
        t = c["first"] + c["work"] + c["not"]
        if not t: return ""
        return (f'<div class="row"><div class="lab">{esc(label)}</div><div>{bar([(c["first"], "a"), (c["work"], "b"), (c["not"], "c")], t)}</div>'
                f'<div class="cnt">{c["first"]} · {c["work"]} · {c["not"]} <span class="mute">of {t}</span></div></div>')
    max_day = max((sum(c.values()) for c in by_day.values()), default=1)
    day_rows = "".join(
        f'<div class="row"><div class="lab">{esc(dt.date.fromisoformat(k).strftime("%a %d %b"))}</div><div>'
        f'{bar([(c["first"], "a"), (c["work"], "b"), (c["not"], "c")], max_day)}</div>'
        f'<div class="cnt">{sum(c.values())} questions</div></div>' for k, c in by_day.items())
    order = {"miss": 0, "due": 1, "ok": 2}
    dots = "".join(f'<span class="dot {stand(it)}" title="{esc(it.get("ja", ""))} · {esc(it.get("en", ""))} · right {it.get("right", 0)}, wrong {it.get("wrong", 0)}"><span class="jp">{esc(it.get("ja", ""))}</span></span>'
                   for it in sorted(items, key=lambda it: (order[stand(it)], it.get("ja", ""))))
    sh_rows = "".join(f'<div class="row"><div class="lab">sentence {k + 1}</div><div>{bar([(v, "a" if v >= 85 else "b"), (100 - v, "z")], 100)}</div><div class="cnt">{v}%</div></div>'
                      for _, k, v in sorted(shadow, key=lambda x: x[1]))
    pct = lambda a, b: f"{round(100 * a / b)}%" if b else "–"
    page = f'''<!doctype html><meta charset="utf-8"><title>Progress · {esc(user)} · {esc(lang)}</title>
<style>
:root {{ --bg:#faf8f3; --ink:#22211f; --mute:#77736b; --line:#e3ded2; --a:#2f8f5b; --b:#d9a441; --c:#b9b4a8; --z:#ece8de; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#17181b; --ink:#e9e6df; --mute:#9a968d; --line:#303238; --a:#4fb47c; --b:#d9a441; --c:#5d5f66; --z:#26282d; }} }}
body {{ background:var(--bg); color:var(--ink); font:16px/1.5 system-ui, "Segoe UI", sans-serif; max-width:860px; margin:2rem auto; padding:0 1rem; }}
h1 {{ font-size:1.4rem; margin:0; }} h2 {{ font-size:1.05rem; margin:2rem 0 .5rem; }} .mute {{ color:var(--mute); }} .small {{ font-size:.85rem; }}
.figs {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:.6rem; margin-top:1rem; }}
.fig {{ border:1px solid var(--line); border-radius:12px; padding:.7rem .9rem; }} .fig .n {{ font-size:2.2rem; font-weight:700; line-height:1.1; }}
.fig .l {{ font-weight:600; }} .fig .s {{ font-size:.8rem; color:var(--mute); }}
.row {{ display:grid; grid-template-columns:9.5rem 370px 1fr; align-items:center; gap:.6rem; padding:.2rem 0; }} .cnt {{ font-size:.85rem; }}
.a {{ fill:var(--a); }} .b {{ fill:var(--b); }} .c {{ fill:var(--c); }} .z {{ fill:var(--z); }}
.key span {{ display:inline-block; width:.8rem; height:.8rem; border-radius:3px; vertical-align:-1px; margin:0 .3rem 0 .9rem; }}
.dots {{ display:flex; flex-wrap:wrap; gap:.35rem; }} .dot {{ border-radius:999px; padding:.15rem .6rem; font-size:.95rem; border:1px solid transparent; }}
.dot.ok {{ background:color-mix(in srgb, var(--a) 22%, transparent); border-color:var(--a); }} .dot.due {{ background:color-mix(in srgb, var(--b) 22%, transparent); border-color:var(--b); }}
.dot.miss {{ border-color:var(--c); border-style:dashed; }} .jp {{ font-family:"Yu Gothic UI","Meiryo",sans-serif; }}
</style>
<h1>Progress: Japanese <span class="mute small">learner “{esc(user)}” · language “{esc(lang)}” · {esc(days[0] if days else "–")} to {esc(days[-1] if days else "–")}</span></h1>
<div class="figs">
{fig(len(days), "days with a lesson")}
{fig(n, "questions worked through", "gist, words, sentences, checks")}
{fig(pct(nf, n), "right on the first reply", f"{nf} of {n}")}
{fig(pct(nf + nw, n), "reached in the end", f"{nf + nw} of {n}, never told")}
{fig(len(items), "words and forms met", f"{st['ok']} standing · {st['due']} due · {st['miss']} missed last")}
{fig(pct(pok, len(pitch)), "pitch checks passed", f"{pok} of {len(pitch)}")}
</div>
<div class="key small" style="margin-top:1rem">Bars: <span style="background:var(--a)"></span>right on the first reply <span style="background:var(--b)"></span>reached after some work <span style="background:var(--c)"></span>told, moved on or no answer</div>
<h2>Each day <span class="mute small">bar length = how many questions that day</span></h2>{day_rows or '<div class="mute">nothing yet</div>'}
<h2>By tool <span class="mute small">first · after work · not reached</span></h2>{"".join(line(k, c) for k, c in by_tool.items()) or '<div class="mute">nothing yet</div>'}
<h2>Words and forms, where each stands today</h2>
<div class="key small" style="margin-bottom:.5rem"><span style="background:var(--a)"></span>standing (not due yet) <span style="background:var(--b)"></span>due for review <span style="border:1px dashed var(--c)"></span>missed last time</div>
<div class="dots">{dots or '<span class="mute">none yet</span>'}</div>
<h2>Shadowing: best score per sentence <span class="mute small">85% passes</span></h2>{sh_rows or '<div class="mute">none yet</div>'}
<h2>What this can and cannot say yet</h2>
<div class="small mute">
<div>{len([e for e in ev if e.get("src") == "tutor.log"])} lines come from the old log (the record itself starts when the tutor server next restarts); {unsure} of the questions are from 7 Dec before 19:33, an afternoon that also holds test answers typed in while the tutor was being built.</div>
<div>Not counted yet: how many pieces of each sentence you showed, time spent, and how long a word stays known. The first two need the page to send them; the third needs more days.</div>
<div>Made {esc(dt.datetime.now().strftime("%Y-%m-%d %H:%M"))} by tools/progress_report.py. Run it again to refresh.</div>
</div>'''
    fn = os.path.join(d, "report.html")
    io.open(fn, "w", encoding="utf-8", newline="\n").write(page)
    print(f"{fn}\n{len(days)} days · {n} questions ({nf} first, {nw} after work, {n - nf - nw} not reached; {unsure} not sure) · {len(items)} words {dict(st)} · pitch {pok}/{len(pitch)} · shadow sentences {len(shadow)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
