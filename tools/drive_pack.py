"""Drive pack: real lines from a show the learner knows, for a voice-only chat with a phone Claude (on a drive: no
screen). That Claude has no script or audio, so it guesses scenes and can't say whether a word is in the show. This
builds, from the captions on this PC (Japanese + the English track, which names the speaker):
  drive_pack.md   what the phone Claude carries: how to run a drive, what he works on in the tutor now, the
                  scene map, the line bank (furigana on kanji, a gloss, the words), the drive note to write at the end
  script.md       every line of the episodes in order, speaker + the subtitle English: the ground for "which scene",
                  "who said it", "is that word in the show"
  pack.json       the same, for the tutor page
Hand-kept inputs, in media/<show>/drive/: lines.json (the picked lines, glosses, words; scenes), from_tutor.md (the
Tutor chat's note on what he works on). Lines a plan still tests (a "line" step not yet answered) are held back
everywhere. The drive note comes back through the tutor's ✎ Note (it starts "DRIVE NOTE"); the latest one is quoted
at the top of the next pack.

Run: python -X utf8 -I tools/drive_pack.py [show]   (from the repo folder)
"""
import os, sys, re, json, glob, shutil, subprocess, collections, datetime as dt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE); sys.path.insert(0, HERE)
import logging; logging.disable(logging.WARNING)
import server as S

D = {}
SHOW = sys.argv[1] if len(sys.argv) > 1 else S.media_default(D)
MDIR = S.media_dir(D, SHOW)
OUT = os.path.join(MDIR, "drive")
SAY = {"明日": "あした", "日本": "にほん", "言う": "いう", "私": "わたし"}


def furi(text: str) -> str:
    """Furigana on the kanji only, as 卓球[たっきゅう] 好[す]き: plain text a phone chat can carry."""
    out = []
    ts = S.tokens(text)
    for i, t in enumerate(ts):
        r = SAY.get(t["s"], t["r"])
        if t["s"] == "何" and i + 1 < len(ts) and ts[i + 1]["s"] in ("を", "が", "も", "に", "か") or (i + 1 < len(ts) and ts[i + 1]["pos"] == "動詞"):
            r = "なに"
        out.append(t.get("ws", ""))  # the space before this token, as the caption has it
        for p in S.furi_parts(t["s"], r):
            out.append(p["t"] + (f"[{p['r']}]" if p.get("r") else ""))
    return "".join(out)


# ---- the English track: who speaks, and the subtitle's English
_N = S.load_json(os.path.join(OUT, "names.json"), {}) or {}  # the show's speakers (media/<show>/drive/names.json)
NAMES, JA_NAMES = _N.get("en") or {}, _N.get("ja") or {}
STYLES = set(_N.get("en_styles") or [])


def en_ass(ep: int) -> str:
    fn = os.path.join(MDIR, f"ep{ep:02d}.en.ass")
    if os.path.exists(fn) and os.path.getsize(fn) > 0:
        return fn
    cfg = S.media_cfg(D, SHOW)
    video = cfg["video"].format(ep=ep)
    ff = S.ffmpeg_bin()
    probe = subprocess.run([S.ffmpeg_bin("ffprobe"), "-v", "error", "-select_streams", "s", "-show_entries",
                            "stream=index,codec_name:stream_tags=language", "-of", "json", video],
                           capture_output=True, text=True, encoding="utf-8")
    st = [s for s in json.loads(probe.stdout or "{}").get("streams", [])
          if s.get("codec_name") == "ass" and (s.get("tags") or {}).get("language") == "eng"]
    if not st:
        return ""
    part = fn[:-4] + ".part.ass"  # a killed run leaves only the .part, never a half file under the real name
    subprocess.run([ff, "-v", "error", "-y", "-i", video, "-map", f"0:{st[0]['index']}", "-c", "copy", part], check=True)
    os.replace(part, fn)
    return fn


def en_events(ep: int) -> list:
    fn = en_ass(ep)
    out = []
    if not fn:
        return out
    for l in open(fn, encoding="utf-8-sig", errors="replace"):
        if not l.startswith("Dialogue:"):
            continue
        p = l.split(",", 9)
        # the release's dialogue styles (names.json "en_styles"); without them, any event that names its speaker
        if (p[3] not in STYLES) if STYLES else not p[4].strip():
            continue
        t = re.sub(r"\{[^}]*\}", "", p[9]).replace("\\N", " ").replace("\\n", " ").strip()
        if t:
            out.append({"start": S._ass_t(p[1]), "end": S._ass_t(p[2]), "name": p[4].strip().upper(), "en": t})
    return out


def script(ep: int) -> list:
    L = S.ass_lines(D, SHOW, ep)
    E = en_events(ep)
    for x in L:
        ov = [(min(x["end"], e["end"]) - max(x["start"], e["start"]), e) for e in E]
        # the English events that are this line: most of one sits inside the other
        ov = [(o, e) for o, e in ov if o > 0.15 and o >= 0.5 * min(x["end"] - x["start"], e["end"] - e["start"])]
        ov.sort(key=lambda oe: oe[1]["start"])
        x["en"] = " ".join(dict.fromkeys(e["en"] for _, e in ov))
        names = collections.Counter()
        for o, e in ov:
            if e["name"]:
                names[e["name"]] += o
        who = JA_NAMES.get(x["speaker"]) or (x["speaker"] if x["speaker"] else "")
        if not who and names:
            n = names.most_common(1)[0][0]
            who = NAMES.get(n) or ("a clubmate" if n.startswith("MEMBER") else n.title())
        x["who"] = who
        x["ep"] = ep
    return L


# ---- lines a plan still tests, and any line with a word it tests: held back everywhere
TARGETS = set()


def held() -> set:
    out = set()
    for fn in glob.glob(os.path.join(S.LEARNERS, *S.learner(D), "plans", "*.plan.json")):
        pl = S.load_json(fn, {})
        for i, st in enumerate(pl.get("steps") or []):
            if st.get("tool") != "line" or ((st.get("args") or {}).get("show") or S.media_default(D)) != SHOW:
                continue
            done = S.line_done_ids(D, pl.get("id") or os.path.basename(fn)[:-10], i)
            for it in (st.get("args") or {}).get("items") or []:
                r = S.line_resolve(D, SHOW, it)
                if r.get("error") or r.get("id") in done:
                    continue
                out.add((r["ep"], round(r["start"], 2)))
                if r.get("target"):
                    TARGETS.add(r["target"])
    return out


def clean(text: str, warn: list, where: str) -> str:
    """Hand-written text (a gloss, a Play note, a speaker label) with a word a lesson still tests: dropped, and said."""
    if text and any(t in text for t in TARGETS):
        warn.append(where)
        return ""
    return text


def is_held(x, H) -> bool:
    return any(t in x["text"] for t in TARGETS) or any(e == x["ep"] and abs(s - x["start"]) < 0.3 for e, s in H) or \
        any(e == x["ep"] and x["start"] - 0.3 <= s <= x["end"] for e, s in H)


def content_words(text: str) -> list:
    """(dictionary form, its reading) of each content word."""
    out = []
    for w in S.TAGGER(text):
        f = w.feature
        if f.pos1 in ("名詞", "動詞", "形容詞", "副詞", "形状詞", "感動詞") and f.pos2 not in ("数詞", "固有名詞") \
                and not re.fullmatch(r"[ぁ-ゖー]|[A-Za-z.]+", w.surface):
            lem = (f.lemma or w.surface).split("-")[0]
            r = S.hira(f.lForm or "") if S.KANJI.search(lem) else ""
            out.append((lem, r))
    return out


def latest_drive_note() -> dict:
    rows = [r for r in S._jsonl(S.notes_path(D)) if str(r.get("text", "")).lstrip().upper().startswith("DRIVE NOTE")]
    return rows[-1] if rows else {}


def main():
    os.makedirs(OUT, exist_ok=True)
    cur = S.load_json(os.path.join(OUT, "lines.json"), {})
    eps = cur.get("episodes") or [1, 2, 3]
    H = held()
    allL = {ep: script(ep) for ep in eps}
    byid = {(x["ep"], round(x["start"], 2)): x for ep in eps for x in allL[ep]}

    def find(ep, at):
        c = [x for x in allL[ep] if abs(x["start"] - at) < 0.3]
        return c[0] if c else None

    # the bank
    bank, skipped, warn = [], [], []
    for k, it in enumerate(cur.get("lines") or [], 1):
        x = find(it["ep"], S._secs(it["start"])) if it.get("start") is not None else \
            next((y for y in allL[it["ep"]] if it["find"] in y["text"]), None)
        if not x:
            skipped.append((it, "not found")); continue
        if is_held(x, H):
            skipped.append((it, "held for a lesson")); continue
        grp = [x] + allL[x["ep"]][x["i"] + 1:x["i"] + 1 + int(it.get("with") or 0)]  # an exchange: the replies too
        if any(is_held(y, H) for y in grp):
            skipped.append((it, "held for a lesson")); continue
        who = it.get("who") or " / ".join(dict.fromkeys(y["who"] or "?" for y in grp))
        who = clean(who, warn, f"line {k}: speaker") or "someone"
        it = dict(it, gloss=clean(it["gloss"], warn, f"line {k}: gloss"), play=clean(it.get("play") or "", warn, f"line {k}: play"),
                  words=[w for w in it.get("words") or [] if clean(" ".join(w), warn, f"line {k}: a word")])
        bank.append({"n": len(bank) + 1, "ep": x["ep"], "at": f"{int(x['start'] // 60)}:{int(x['start'] % 60):02d}",
                     "start": x["start"], "scene": it.get("scene"), "who": who,
                     "ja": " / ".join(y["text"] for y in grp), "furi": " / ".join(furi(y["text"]) for y in grp),
                     "gloss": it["gloss"], "sub_en": " ".join(y["en"] for y in grp),
                     "words": it.get("words") or [], "play": it.get("play") or ""})

    bank.sort(key=lambda b: (b["ep"], b["start"]))
    for k, b in enumerate(bank, 1):
        b["n"] = k

    # what he works on in the tutor, and where it is in the show
    prog = S.progress()["items"]
    review = []
    vis = [x for ep in eps for x in allL[ep] if not is_held(x, H)]
    lem_lines = collections.defaultdict(list)  # every token's dictionary form, any part of speech
    for x in vis:
        for t in S.tokens(x["text"]):
            lem_lines[(t["lemma"] or t["s"]).split("-")[0]].append((t["r"], x))
            lem_lines[t["s"]].append((t["r"], x))
    for key, v in prog.items():
        if v.get("kind") != "word" or not v.get("wrong"):
            continue
        w = v["ja"]
        want = S.hira(v.get("reading") or w)
        # the same word: same dictionary form (お/ご dropped) and the same first sounds (実 ざね is not 実に じつに)
        own = [t for t in S.tokens(w) if t["pos"] not in ("接頭辞", "助動詞", "助詞")]
        forms = {w} | ({w[1:]} if w[:1] in "おご" and len(w) > 2 else set()) | \
            ({(own[0]["lemma"] or own[0]["s"]).split("-")[0]} if len(own) == 1 else set())  # one word, any form
        cand = [c for f in forms for c in lem_lines.get(f, [])]
        hits = list(dict.fromkeys((x["ep"], x["i"]) for r, x in cand if not r or r[:2] == want[:2] or r[:2] == want[1:3]))
        hits = [x for x in vis if (x["ep"], x["i"]) in hits]
        review.append({"ja": w, "reading": v.get("reading") or "", "en": (v.get("en") or "").split(";")[0],
                       "in_show": [{"ep": x["ep"], "who": x["who"], "furi": furi(x["text"])} for x in hits[:2]]})
    review.sort(key=lambda r: (not r["in_show"], r["ja"]))

    # word index: every content word of the episodes, with where
    idx = collections.OrderedDict()
    for x in vis:
        for lem, r in content_words(x["text"]):
            e = idx.setdefault(lem, {"r": r, "eps": collections.Counter()})
            e["eps"][x["ep"]] += 1
    idx = sorted(idx.items(), key=lambda kv: kv[1]["r"] or kv[0])

    note = latest_drive_note()
    tutor_md = ""
    fn = os.path.join(OUT, "from_tutor.md")
    if os.path.exists(fn):
        tutor_md = open(fn, encoding="utf-8").read().strip()
    today = dt.date.today().isoformat()
    title = cur.get("title") or S.media_cfg(D, SHOW).get("title") or SHOW

    # ---- drive_pack.md
    P = [f"# Drive pack: {title}, episodes {eps[0]}–{eps[-1]} ({today})", "",
         open(os.path.join(OUT, "how.md"), encoding="utf-8").read().strip() if os.path.exists(os.path.join(OUT, "how.md")) else "", ""]
    if note:
        P += ["## Last drive (his note, as he saved it)", "", "```", note["text"].strip(), "```",
              "Start from what wouldn't come last time, before anything new.", ""]
    P += ["## From the tutor: what he's working on now", ""]
    if tutor_md:
        P += [tutor_md, ""]
    inshow = [r for r in review if r["in_show"]]
    P += ["**Words he's been missing in review** (the tutor keeps these; a drive that uses them helps):", ""]
    for r in inshow:
        s = r["in_show"][0]
        P.append(f"- {furi(r['ja'])} ({r['reading'] or ''}) {r['en']}: in the show, ep {s['ep']}, {s['who'] or 'someone'}: {s['furi']}".replace(" ()", ""))
    rest = [r for r in review if not r["in_show"]]
    if rest:
        P.append("- Not in these episodes (fine to use in his own sentences): " + ", ".join(f"{r['ja']} ({r['en']})" for r in rest))
    P += ["", "## Scenes, in order", ""]
    for sc in cur.get("scenes") or []:
        P.append(f"- **{sc['id']}** ep {sc['ep']}, {sc['at']} · {sc['who']} · {sc['what']}")
    P += ["", "## The lines", "",
          "Each: who, where, the line with furigana on the kanji, a plain gloss, the words in it, a way to play with it.", ""]
    for b in bank:
        P += [f"### {b['n']}. {b['who']} · ep {b['ep']}, {b['at']}" + (f" · scene {b['scene']}" if b["scene"] else ""), "",
              f"**{b['furi']}**", "", f"*{b['gloss']}*", ""]
        if b["words"]:
            P.append("Words: " + " · ".join(f"{w[0]} ({w[1]}) {w[2]}" if w[1] and w[1] != w[0] else f"{w[0]} {w[2]}"
                                            for w in b["words"]))
        if b["play"]:
            P.append(f"Play: {b['play']}")
        P.append("")
    P += [open(os.path.join(OUT, "note_format.md"), encoding="utf-8").read().strip() if os.path.exists(os.path.join(OUT, "note_format.md")) else "", ""]
    P += ["## Word index: is it in the show?", "",
          f"Every content word in episodes {eps[0]}–{eps[-1]} (dictionary form, reading, episodes:count). A word not here is "
          "not in these episodes' Japanese captions, or sits only in a line held back for a lesson (lines a lesson still "
          "tests, and lines with a word it tests, are left out of the whole pack until he's done it).", ""]
    P.append(" · ".join(f"{lem}({e['r']}) " + ",".join(f"{ep}:{n}" for ep, n in sorted(e["eps"].items()))
                        if e["r"] and e["r"] != lem else f"{lem} " + ",".join(f"{ep}:{n}" for ep, n in sorted(e["eps"].items()))
                        for lem, e in idx))
    open(os.path.join(OUT, "drive_pack.md"), "w", encoding="utf-8").write("\n".join(P).replace("\n\n\n", "\n\n") + "\n")

    # ---- script.md
    Sx = [f"# {title}: the script, episodes {eps[0]}–{eps[-1]}", "",
          "From the Japanese captions on his own copies; the speaker and the English are from the English subtitle track "
          "(a loose translation). The speaker is the one the English names at that moment: mostly right, but it can slip to "
          "the next speaker where two lines meet; ? = not named. [held] = kept for a lesson.", ""]
    for ep in eps:
        Sx += [f"## Episode {ep}", ""]
        near = {x["i"] + k for x in allL[ep] if is_held(x, H) for k in range(-3, 4)}  # no English around a held line
        for x in allL[ep]:
            t = f"{int(x['start'] // 60)}:{int(x['start'] % 60):02d}"
            if is_held(x, H):
                Sx.append(f"- {t} [held]"); continue
            Sx.append(f"- {t} {clean(x['who'], warn, 'script speaker') or ('someone' if x['who'] else '?')}: {x['text']}" + (f"  — {x['en']}" if x["en"] and x["i"] not in near else ""))
        Sx.append("")
    open(os.path.join(OUT, "script.md"), "w", encoding="utf-8").write("\n".join(Sx))

    json.dump({"built": today, "show": SHOW, "episodes": eps, "held": len(H), "bank": bank, "review": review,
               "scenes": cur.get("scenes") or [], "skipped": [[s[0].get("start"), s[1]] for s in skipped]},
              open(os.path.join(OUT, "pack.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"bank {len(bank)} · skipped {len(skipped)} {[s[1] for s in skipped]} · held {len(H)} · review words {len(review)} "
          f"({len(inshow)} in the show) · index {len(idx)} words · last drive note: {'yes' if note else 'none'}")
    if warn:
        print(f"held back from hand-written text ({len(warn)}): " + "; ".join(sorted(set(warn))) +
              " (a word a lesson still tests; reword it to keep it)")
    for ep in eps:
        n = len(allL[ep]); w = sum(1 for x in allL[ep] if x["who"])
        print(f"  ep {ep}: {n} lines, {w} with a speaker ({collections.Counter(x['who'] for x in allL[ep]).most_common(6)})")


if __name__ == "__main__":
    main()
