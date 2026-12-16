r"""One study day, read back for whoever improves the tutor next (AGENT.md). Reads only; prints text.

  ..\manga-japanese\pc-helper\.venv\Scripts\python.exe -I -X utf8 tools\day_report.py            today's study day
  ..\manga-japanese\pc-helper\.venv\Scripts\python.exe -I -X utf8 tools\day_report.py 2026-12-11

What it shows: the blocks he did and for how long; the quick questions (right / wrong / don't know by band, the slow
and replayed ones); what he said to each warm-up sentence; each talk (what he said, the gaps, the aimed words);
drills; and from tutor.log the errors and the slowest model calls of that day. A study day runs from the profile's
day-start hour (default 04:00) to the same hour the next day.
"""
import collections, datetime as dt, json, os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
want = sys.argv[1] if len(sys.argv) > 1 else ""
sys.argv = ["x"]; sys.path.insert(0, HERE); os.chdir(HERE)
import server as S  # noqa: E402

day = want or S.day_of()
base = os.path.join(S.LEARNERS, *S.learner({}))


def rows(fn):
    out = []
    if os.path.exists(fn):
        for line in open(fn, encoding="utf-8"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def on_day(r):
    return bool(r.get("at")) and S.day_of(r["at"]) == day


print(f"=== {day}  (learner {'/'.join(S.learner({}))}, goal {S.profile({}).get('goal')}) ===")

# ---- blocks
dr = [r for r in rows(os.path.join(base, "days.jsonl")) if r.get("day") == day]
ends = [r for r in dr if r.get("phase") == "end"]
print(f"\nBLOCKS  {len(ends)} ended, {round(sum(r.get('minutes', 0) for r in ends), 1)} min in blocks")
for r in dr:
    if r.get("phase") == "end":
        left = "  (left at once: not counted as done)" if r.get("minutes", 0) < 0.5 else ""
        print(f"  {r['at'][11:16]}  {r['block']:<7} {r.get('minutes', 0):>5} min{left}" + (f"  topic {r['seed']}" if r.get("seed") else ""))
    elif r.get("seed"):
        print(f"  {r['at'][11:16]}  {r['block']:<7} topic {r['seed']}")
starts = collections.Counter(r["block"] for r in dr if r.get("phase") == "start")
done = collections.Counter(r["block"] for r in ends)
hanging = {b: n - done[b] for b, n in starts.items() if n > done[b]}
if hanging:
    print("  started but never ended:", dict(hanging))

# ---- quick questions
qs = [r for r in rows(os.path.join(base, "ear.jsonl")) if r.get("q") and on_day(r)]
if qs:
    right = sum(1 for r in qs if r.get("right")); idk = sum(1 for r in qs if r.get("ans") == "idk")
    print(f"\nQUESTIONS  {len(qs)} asked: {right} right, {len(qs) - right - idk} wrong, {idk} don't know")
    for b in range(len(S.EAR_BANDS)):
        x = [r for r in qs if r.get("band") == b]
        if x:
            lo, hi = S.EAR_BANDS[b]
            print(f"  words {lo + 1}-{hi}: " + " ".join(("✓" if r.get("right") else "?" if r.get("ans") == "idk" else "✗") + r.get("ja", "") for r in x))
    ms = sorted(r.get("ms", 0) for r in qs)
    print(f"  time to answer: median {ms[len(ms) // 2] / 1000:.1f} s, slowest {ms[-1] / 1000:.1f} s; replayed {sum(1 for r in qs if r.get('replays'))}, changed {sum(1 for r in qs if r.get('flipped'))}")
    slow = [r for r in qs if r.get("right") and r.get("ms", 0) > 2 * ms[len(ms) // 2] and r.get("ms", 0) > 6000]
    if slow:
        print("  right but slow (shaky?):", " ".join(r.get("ja", "") for r in slow))
    est = S.ear_estimate({})
    print(f"  estimate so far: ~{est['words']} of 5,000 ({est['asked']} asked in all" + ("" if est["sure"] else ", still rough") + ")")
else:
    print("\nQUESTIONS  none")

# ---- warm-up
for r in ends:
    if r["block"] == "warm":
        res = r.get("results")
        print(f"\nWARM-UP  {r['at'][11:16]}  {len(r.get('used', []))} sentences")
        for x in res or []:
            mark = "●" if x["score"] >= 80 else "◐" if x["score"] >= 50 else "○"
            print(f"  {mark} {x['score']:>3}  {x['ja']}   <- {x['said'] or '(nothing heard)'}")
        if res is None:
            print("  (no per-sentence results kept: before #98)")

# ---- talks
tk = [r for r in rows(os.path.join(base, "talk", "talk.jsonl")) if on_day(r)]
print(f"\nTALKS  {len(tk)} saved")
for r in tk:
    print(f"  {r['at'][11:16]}  {r.get('prompt', '')}  ({r.get('phase', '')})")
    for i, rd in enumerate(r.get("rounds", [])):
        st = rd.get("stats") or {}
        print(f"    round {i + 1}: {str(rd.get('ja', ''))[:160]}")
        bits = [f"{k} {st[k]}" for k in ("seconds", "morae", "rate", "pauses", "longest") if k in st]
        if rd.get("prompt_ja"):
            bits.append("asked: " + rd["prompt_ja"])
        if rd.get("aimed"):
            bits.append("aimed: " + " ".join(("✓" if a.get("used") else "–") + a.get("ja", "") for a in rd["aimed"]))
        if bits:
            print("      " + "; ".join(bits))
    for g in r.get("gaps", []):
        if not isinstance(g, dict):
            print(f"    gap {str(g)[:120]}")
            continue
        fl = g.get("fills") or []
        p = g.get("pick", 0)
        f = fl[p] if isinstance(p, int) and 0 <= p < len(fl) else (fl[0] if fl else {})
        fja = f.get("ja", "") if isinstance(f, dict) else str(f)
        print(f"    gap [{g.get('kind', '')}] {g.get('en', g.get('text', ''))} -> {fja}")
    if r.get("drill"):
        print("    drill: " + " ".join(("✓" if x.get("ok") else "✗") + str(x.get("fill", "")) for x in r["drill"]))

# ---- drills
dl = [r for r in rows(os.path.join(base, "drills.jsonl")) if on_day(r)]
if dl:
    print(f"\nDRILLS  {len(dl)} sittings")
    for r in dl:
        c = collections.Counter(x.get("hand") or x.get("verdict") for x in r.get("rows", []))
        print(f"  {r['at'][11:16]}  {r.get('drill', '')}  {round(r.get('seconds', 0) / 60, 1)} min  {dict(c)}")

# ---- lesson and review (the learning record)
ev = [r for r in rows(os.path.join(base, "events.jsonl")) if on_day(r)]
if ev:
    c = collections.Counter(r.get("kind", "") for r in ev)
    print(f"\nLESSON / REVIEW  {len(ev)} events: " + ", ".join(f"{k} {v}" for k, v in c.most_common(10)))
    met = [r for r in ev if r.get("kind") == "met"]
    if met:
        print("  words met: " + " ".join(("✓" if r.get("ok") else "✗") + str(r.get("item", r.get("ja", ""))) for r in met[:40]))

# ---- the log: errors, slow model calls, what the page reported
lo = dt.datetime.fromisoformat(day) + dt.timedelta(hours=int(S.profile({}).get("day_start_h", 4)))
hi = lo + dt.timedelta(days=1)
errs, llm, client, last_err = [], [], collections.Counter(), ""
fn = os.path.join(HERE, "tutor.log")
if os.path.exists(fn):
    for line in open(fn, encoding="utf-8", errors="replace"):
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", line)
        if not m:
            continue
        t = dt.datetime.fromisoformat(m.group(1))
        if not lo <= t < hi:
            continue
        if " ERROR " in line or '" 500 ' in line:
            errs.append(line.strip()[:170])
        m2 = re.search(r"llm (\d+\.\d)s", line)
        if m2:
            llm.append(float(m2.group(1)))
        m3 = re.search(r'client \{"ev": "([a-z_]+)"', line)
        if m3:
            client[m3.group(1)] += 1
print(f"\nLOG  {len(errs)} errors; {len(llm)} model calls" + (f", median {sorted(llm)[len(llm) // 2]} s, slowest {max(llm)} s" if llm else ""))
for e in errs[-8:]:
    print("  " + e)
bad = {k: v for k, v in client.items() if "error" in k or "fail" in k}
if bad:
    print("  page-side trouble:", bad)
