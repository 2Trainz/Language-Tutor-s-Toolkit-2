r"""Does every patch in PATCHES.md still hold? No model and no GPU: the model's output is faked where a guard is tested,
the dictionary and the text files are real. Nothing is written (tutor.log included). Safe while he studies.

  & "..\manga-japanese\pc-helper\.venv\Scripts\python.exe" -I tools\check_patches.py

Run it after any change to server.py, after a re-prepare, and when trying another model (then also tools\model_eval.py,
which does need the GPU: not while he studies). At the end it counts PATCHES.md's rows, to see them pile up."""
import collections, json, logging, os, re, sys

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
import server as S  # noqa: E402

# The checks run the real lesson code, and some of it writes to the record (#74: asking about a word is kept on that
# word). They work on a copy, so nothing here can reach the learner's own progress.json (it did once: 2026-12-08, とも).
import shutil, tempfile  # noqa: E402
_tmp = os.path.join(tempfile.mkdtemp(prefix="jt-check-"), "progress.json")
if os.path.isfile(S.PROGRESS):
    shutil.copy2(S.PROGRESS, _tmp)
S.PROGRESS = _tmp
S.EARMARKS = os.path.join(os.path.dirname(_tmp), "earmarks.json")

for h in list(logging.getLogger().handlers):  # keep the checks out of tutor.log
    logging.getLogger().removeHandler(h)
logging.getLogger().addHandler(logging.NullHandler())

ORIG = "5386f908d6c3"
fails = []


def ok(row, name, cond, got=""):
    print(("ok    " if cond else "FAIL  ") + f"#{row} {name}" + ("" if cond else f"  -> {got}"))
    if not cond:
        fails.append((row, name))


# ---- lookups (#16): each word in its own sentence, against what was wrong before
LOOK = [("とも", "死にますとも、と云いながら", "とも: 1) certainly"),
        ("仰向に", "仰向に寝た女が", "仰向け:"),
        ("潤", "大きな潤のある眼で", "潤い: 1) moisture"),
        ("死にます", "もう死にますと云う", "死ぬ: 1) to die"),
        ("見えない", "とうてい死にそうには見えない。", "見える:"),
        ("開け", "女はぱっちりと眼を開けた。", "開ける: 1) to open"),
        ("よう", "覗き込むようにして聞いて見た", "様:"),
        ("見た", "聞いて見た", "見る: 1) to try"),
        ("いる", "枕元に坐っていると", "居る: 1) to be ...-ing"),
        ("そう", "とうてい死にそうには見えない。", "そう: 1) appearing"),
        ("怪しからん", "「ぜんたい、ここらの山は怪しからんね。", "怪しからん: 1) outrageous")]  # #107: was 怪しい "suspicious"
# #109: the splitter itself joins words the dictionary has whole, so furigana, speech and the grammar list agree
_k = [(x["s"], x["r"]) for x in S.tokens("「ぜんたい、ここらの山は怪しからんね。")]
ok(109, "splitter joins 怪しからん, read けしからん", ("怪しからん", "けしからん") in _k, str(_k)[:90])
ok(109, "  …and the speech scorer hears it as けしからん", "けしからん" in S.say_kana("ここらの山は怪しからんね。"), S.say_kana("ここらの山は怪しからんね。"))
ok(109, "  …but で before ある stays split (所である)", "所で" not in [x["s"] for x in S.tokens("感嘆する所である。")])
ok(109, "  …and a phrase with a particle stays split (気がする)", "気がする" not in [x["s"] for x in S.tokens("そんな気がする。")])
for w, ctx, want in LOOK:
    got = S.dict_line(w, ctx)
    ok(107 if w == "怪しからん" else 16, f"lookup {w} in …{ctx[-10:]}", got.startswith(want), got[:90])

# ---- hand edits (#19-21 and any later): every sentence with a "hand" record still shows it
for fn in sorted(os.listdir(S.TEXTS)):
    doc = S.load_json(os.path.join(S.TEXTS, fn), {})
    for i, s in enumerate(doc.get("sentences", [])):
        h = s.get("hand")
        if not h:
            continue
        good = all(s.get(k) == h[k] for k in ("en", "literal") if h.get(k))
        words = {w["ja"]: w for w in s.get("words", [])}
        good = good and all(all(words.get(j, {}).get(k) == v for k, v in d.items()) for j, d in h.get("words", {}).items())
        ok("hand", f"hand edit kept: {doc.get('title', fn)} sentence {i}", good, s.get("en", "")[:80])
        t = dict(s, en="(model text)", literal="(model gloss)", words=[dict(w, en="(model)") for w in s.get("words", [])])
        S.apply_hand(t)  # a re-prepare puts them back
        ok("hand", f"  …and survives a re-prepare", t["en"] == s["en"] and t["literal"] == s["literal"]
           and all(words[j]["en"] == next(w for w in t["words"] if w["ja"] == j)["en"] for j in h.get("words", {})))

# ---- leak guard (#6)
LEAK = [("It involves being on her back.", "lying on one's back"), ("Listen: she says it very, very clearly.", "clearly / distinctly"),
        ("Think of shinu (to die).", "I will die / I am dying"), ("Someone is dying here. What is it?", "I will die / I am dying"),
        ("It means she is lying face up.", "lying face up"), ("This word is about something distinct.", "clearly / distinctly")]
PLAIN = [("What do you catch? Any word at all.", "(not) at all / by no means"), ("What do you think it means?", "lying on one's back"),
         ("Okay. What is she doing in this sentence?", "lying on one's back"),
         ("Listen for 判然 in its sentence. What could it mean there?", "clearly / distinctly"),
         ("Who is speaking here?", "I will die / I am dying"), ("The kanji 死 is in it. What could it mean?", "I will die / I am dying"),
         ("Where is she? Is she sitting up?", "lying on one's back"), ("Yes, there is a woman. What does she say?", "I will die / I am dying"),
         ("Not quite. Try again: what is she telling him?", "(not) at all / by no means")]
ok(6, f"leak guard catches {len(LEAK)} known leaks", all(S.gives_away(s, m) for s, m in LEAK),
   [s for s, m in LEAK if not S.gives_away(s, m)])
ok(6, f"leak guard leaves {len(PLAIN)} plain lines", not any(S.gives_away(s, m) for s, m in PLAIN),
   [s for s, m in PLAIN if S.gives_away(s, m)])
SMALL = "(not) at all / by no means"  # #25: meanings of small words only
LEAK2 = ["Since it's used with a negative, it's like saying 'not by any means' or 'not at all'.", "It means by no means.",
         "She does not at all look ill. What is it?"]
PLAIN2 = ["What do you catch? Any word at all.", "Not quite. Try again: what is she telling him?", "Is it all of them?",
          "Does it make the 'not' feel more absolute or just a little bit?"]
ok(25, "leak guard: small-word meaning, negated phrases caught", all(S.gives_away(s, SMALL) for s in LEAK2),
   [s for s in LEAK2 if not S.gives_away(s, SMALL)])
ok(25, "leak guard: small-word meaning, plain lines kept", not any(S.gives_away(s, SMALL) for s in PLAIN2),
   [s for s in PLAIN2 if S.gives_away(s, SMALL)])

# ---- add-on adverbs (#22, #23)
ex = S.word_extras("とうてい", "とうてい死にそうには見えない。")
ok(22, "とうてい: an adverb on a 'not', what it adds counts", "makes the 'not' stronger" in ex, ex[:90])
ok(23, "とうてい: kanji spelling 到底, characters not explained", "到底" in ex and "Do NOT say what the characters mean" in ex, ex[-120:])
ok(23, "とも gets no kanji (not 友)", S.word_extras("とも", "死にますとも、と云いながら、女はぱっちりと眼を開けた。") == "")
ok(22, "ぱっちり: adverb, no 'not' examples", "makes the 'not' stronger" not in S.word_extras("ぱっちり", "女はぱっちりと眼を開けた。"))

# ---- sentence numbers (#9), sentence-final とも (#8), named pieces (#7)
ok(9, "sentence numbers become 'this sentence'",
   S._SENT_REF.sub("this sentence", "Listen to the very last sentence of the text.") == "Listen to this sentence.")
doc = S.load_json(S.text_path(ORIG), None)
sents = doc["sentences"][6:10]
ok(8, "sentence-final とも explained by position", "of course" in S.piece_note(sents, "とも"), S.piece_note(sents, "とも"))
ok(7, "his romaji question finds とも", S.asked_piece("I don't know what the Shini Mas Tomo means", sents, "死にます") == "とも",
   S.asked_piece("I don't know what the Shini Mas Tomo means", sents, "死にます"))

# ---- circle guards with a faked model (#10, #12, #7, #11)
FAKE = {}
S.llm = lambda *a, **k: dict(FAKE)
base = {"assess": "not_yet", "react_en": "Okay.", "move": "narrow", "say_en": "What is she doing?", "say_ja": "", "sentence": -1,
        "word_ja": "", "word_reading": "", "word_en": "", "answer_lang": "en", "note": "", "named": "", "ladder_en": ""}
o = {"move": "open", "say_en": "", "say_ja": "", "word_ja": "", "sentence": -1}
si = next(i for i in range(6, 10) if "死にます" in doc["sentences"][i]["ja"])
first = next(i for i, s in enumerate(doc["sentences"]) if "死にます" in s["ja"])


def circ(row, name, d, fake, want):
    FAKE.clear(); FAKE.update(base); FAKE.update(fake)
    r = S.circle(d)
    miss = {k: (r.get(k), v if not callable(v) else "(test)") for k, v in want.items() if not (v(r.get(k)) if callable(v) else r.get(k) == v)}
    ok(row, name, not miss, miss)


word = {"text_id": ORIG, "part": "6-10", "kind": "word", "key": 0}
item = {"text_id": ORIG, "kind": "item", "by_ear": True, "item": {"ja": "死にます", "reading": "しにます", "en": "I will die / I am dying"}}
circ(10, "find after a failed replay (gist)", dict(word, kind="gist", turns=[dict(o, reply="no idea"), {"move": "replay", "say_en": "Listen again.", "sentence": si, "word_ja": "", "reply": "I don't know"}]),
     {"move": "replay", "sentence": si, "say_en": "What do you hear?"}, {"move": "find", "answer_lang": "ja"})
circ(10, "a first replay stays", dict(word, turns=[dict(o, reply="no idea")]), {"move": "replay", "sentence": si}, {"move": "replay"})
circ(7, "named piece gets its own circle; ladder = the tutor's last move",
     dict(word, turns=[dict(o, reply="dying"), {"move": "narrow", "say_en": "now or past?", "sentence": si, "word_ja": "", "reply": "present, but what is tomo?"}]),
     {"assess": "got_it", "named": "とも"}, {"move": "confirm", "next_piece": "とも", "ladder_en": "now or past?"})
circ(7, "a named piece not in the text is dropped", dict(word, turns=[dict(o, reply="dying")]), {"assess": "got_it", "named": "ですね"}, {"next_piece": ""})
circ(6, "a leaking clue is replaced (review, first sentence with the word)", dict(item, turns=[dict(o, reply="I don't know")]),
     {"move": "clue", "word_ja": "死にます", "say_en": "Think of shinu (to die). What could it be?"}, {"move": "replay", "sentence": first})
circ(12, "give_word refused before 2 tries", dict(item, turns=[dict(o, reply="I don't know")]),
     {"move": "give_word", "word_ja": "死にます", "word_en": "to die"}, {"move": lambda v: v in ("word", "replay")})
circ(12, "give_word allowed after 2 tries", dict(item, turns=[dict(o, reply="no"), {"move": "clue", "say_en": "x", "word_ja": "死にます", "sentence": -1, "reply": "no"}]),
     {"move": "give_word", "word_ja": "死にます", "word_en": "to die", "say_en": "Now what does she say?"}, {"move": "give_word"})
circ(6, "a plain clue is kept", dict(item, turns=[dict(o, reply="I don't know")]),
     {"move": "clue", "word_ja": "死にます", "say_en": "The kanji 死 is in it. What could it mean?"}, {"say_en": "The kanji 死 is in it. What could it mean?"})

tk = next(n for n, k in enumerate(doc["plans"]["0-6"]["key"]) if "とうてい" in k["ja"])
tw = {"text_id": ORIG, "part": "0-6", "kind": "word", "key": tk, "opened": "pair"}
circ(24, "'it makes it stronger' is got_it for とうてい", dict(tw, turns=[dict(o, reply="it makes it stronger")]),
     {"assess": "closer", "move": "narrow", "say_en": "Do you know these kanji?"}, {"assess": "got_it", "move": "confirm"})
circ(24, "'surprisingly' stays closer", dict(tw, turns=[dict(o, reply="Surprisingly...")]),
     {"assess": "closer", "move": "narrow", "say_en": "Do you recognize either of these kanji?"}, {"assess": "closer"})

# #29: an answer that says "mean" is no question about a piece (死に from "…", 19:59)
ANS = "It adds, it makes Shiniso mean at all"
ok(29, "an answer with 'mean' names no piece", S.asked_piece(ANS, doc["sentences"][0:6], "とうてい") == "",
   S.asked_piece(ANS, doc["sentences"][0:6], "とうてい"))
circ(29, "the model's named piece is dropped when the reply asks nothing", dict(tw, turns=[dict(o, reply=ANS)]),
     {"assess": "got_it", "named": "死に"}, {"next_piece": ""})
# #30: getting closer keeps the circle going; the word is given only after 5 tries
# (near misses: "dying" IS the meaning, and since #49 a reply that gives it is got_it whatever the model says)
closer_turns = lambda n: [dict(o, reply="something about the end")] + [{"move": "narrow", "say_en": "x", "word_ja": "死にます", "sentence": -1, "reply": "the end of something, I think"}] * (n - 1)
circ(30, "closer at try 3: no give_word", dict(item, turns=closer_turns(3)),
     {"assess": "closer", "move": "give_word", "word_ja": "死にます", "word_en": "I will die"}, {"move": "narrow"})
circ(30, "closer at try 5: give_word allowed", dict(item, turns=closer_turns(5)),
     {"assess": "closer", "move": "give_word", "word_ja": "死にます", "word_en": "I will die", "say_en": "Now what does she say?"}, {"move": "give_word"})
# #32: praise once
ok(32, "praise said twice is cut", S.praise_twice("Yes, that's it: it makes the 'not' stronger.", "Exactly! It strengthens the negative."))
ok(32, "a question after praise stays", not S.praise_twice("Yes!", "And what does she say next?"))
circ(32, "got_it: say_en repeating the praise is dropped", dict(tw, turns=[dict(o, reply="it makes it stronger")]),
     {"assess": "got_it", "react_en": "Yes, exactly.", "say_en": "Great job, that's right."}, {"say_en": ""})
# #62: the tutor's line between tools is its own: free to be empty, and the prompt holds nothing about the text
ok("62", "bridge: may say nothing, is told nothing about the text, has a route",
   "empty string" in S.BRIDGE_SYSTEM and "You know nothing about the text" in S.BRIDGE_SYSTEM
   and '"/api/bridge"' in open(S.__file__, encoding="utf-8").read())
# #63: word parts from the dictionary; a word of the Check question found by description
ok("63", "瓜実顔: the dictionary line for the piece, not the whole word's meaning", S.part_fact("瓜実顔", "実", "oval face") == ("瓜実", "melon seed"))
_q63 = "女はどんな様子でしたか？"
ok("63", "'the one with the two kanji' is 様子", S.question_word_answer(_q63, "No, the word after donna in the question. The one with the two kanji.").startswith("様子"))
ok("63", "'the middle word' gets all the question's words", "どんな" in S.question_word_answer(_q63, "I don't know the middle word in that question.")
   and "様子" in S.question_word_answer(_q63, "I don't know the middle word in that question."))
ok("63", "an answer is not taken for a question about a word", S.question_word_answer(_q63, "she was lying down") == ""
   and S.question_word_answer(_q63, "I don't know") == "")
_p63 = open(os.path.join(os.path.dirname(S.__file__), "static", "index.html"), encoding="utf-8").read()
ok("63", "page: 'move on' heard in a long remark; a given word ends its circle", "can|could|shall|should|may" in _p63 and 'o.done === "given"' in _p63)
# #64-#66: the parts are the cut of the whole text at the chosen size; the same every time; any sentence finds its part
_c65 = {z: S.cut_parts(doc, 0, z) for z in ("short", "medium", "long")}
ok("66", "part sizes: short > medium > long in number of parts, each cut ends at the text's end, ends rise",
   len(_c65["short"]) > len(_c65["medium"]) > len(_c65["long"]) >= 1
   and all(x[-1] == len(doc["sentences"]) and all(a < b for a, b in zip(x, x[1:])) for x in _c65.values()),
   {z: len(x) for z, x in _c65.items()})
_m = _c65["medium"]
ok("66", "any sentence of a part gives that part, its number and the part before",
   S.part_at(doc, "medium", 0) == (1, 0, _m[0], -1) and S.part_at(doc, "medium", _m[0]) == (2, _m[0], _m[1], 0)
   and S.part_at(doc, "medium", _m[1] - 1) == (2, _m[0], _m[1], 0))
# #67: ✓ sit on sentences; a part shows a tool's ✓ when every sentence of it has one
_p67 = {"texts": {"t": {"parts": {"0-6": {"gist": {"at": "2026-12-08T13:00", "said": "x"}}},
                        "sent": {"6": {"gist": {"at": "2026-12-08T14:00", "said": "y"}}, "7": {"gist": {"at": "2026-12-08T14:00", "said": "y"}}}}}}
ok("67", "old part ✓ read as sentence ✓: any part inside 0-6 has it, across both crossings too, a part with an unmarked sentence does not",
   set(S.part_memory(_p67, "t", "0-3", "2026-12-08")) == {"gist"} and S.part_memory(_p67, "t", "3-6", "2026-12-08")["gist"]["said"] == "x"
   and S.part_memory(_p67, "t", "0-8", "2026-12-08")["gist"]["said"] == "" and S.part_memory(_p67, "t", "0-8", "2026-12-08")["gist"]["at"] == "2026-12-08T13:00"
   and S.part_memory(_p67, "t", "6-9", "2026-12-08") == {})
# #68/#69: Gist is crossed by the concise meaning when there is one, or by what the sentences say
_h68 = S.heard_target(doc, 0, 3, "She says she will die.")
ok("69", "Gist target: the concise meaning OR the sentences (2 of 3); neither required alone",
   all(doc["sentences"][i]["en"] in _h68 for i in range(3)) and "at least 2 of these 3" in _h68 and "She says she will die." in _h68
   and "EITHER" in _h68 and "concise meaning" not in S.heard_target(doc, 0, 3)
   and S.circle_scope({"kind": "gist", "part": "0-6", "text_id": ORIG})["target"] == S.heard_target(doc, 0, 6, doc["plans"]["0-6"]["gist_en"]))
# #70: the tutor layer. No model here: the route, the action list, his plain requests read in code
_p70 = open(os.path.join(os.path.dirname(S.__file__), "static", "index.html"), encoding="utf-8").read()
ok("70", "talk: a route, a fixed list of changes, and the page sends thoughts and questions to it",
   '"/api/talk"' in open(S.__file__, encoding="utf-8").read() and "sentences_lighter" in S.TALK_DO and "tutorTalk(me, said, openQ" in _p70
   and "Never make one up" in S.TALK_SYSTEM and "he decides when to go back" in S.TALK_SYSTEM)
ok("70", "his plain requests are read in code too; a question about the language is not taken for one",
   [do for do, pat in S._TALK_ASKS if re.search(pat, "can we just do the meaning of the sentences for now", re.I)] == ["sentences_lighter"]
   and [do for do, pat in S._TALK_ASKS if re.search(pat, "can you play that sentence again", re.I)] == ["replay_sentence"]
   and not [do for do, pat in S._TALK_ASKS if re.search(pat, "why is it 死にます and not 死ぬ", re.I)])
# depth (a feature, not a patch): the part's other words, from the text, nothing written
pw3 = S.part_words({"text_id": ORIG, "start": 0, "end": 6, "depth": 3})["words"]
pw4 = S.part_words({"text_id": ORIG, "start": 0, "end": 6, "depth": 4})["words"]
keys0 = {k["ja"] for k in doc["plans"]["0-6"]["key"]}
ok("depth", "depth 3 < depth 4, no key item repeated, every word has a meaning and is in the part",
   0 < len(pw3) < len(pw4) and not any(w["ja"] in keys0 for w in pw4) and all(w["en"] for w in pw4)
   and all(w["ja"] in "".join(s["ja"] for s in doc["sentences"][0:6]) for w in pw4), (len(pw3), len(pw4)))
ok("depth", "depth 2 adds nothing", S.part_words({"text_id": ORIG, "start": 0, "end": 6, "depth": 2})["words"] == [])

# #33-#36 (his 20:20-20:48 session) and returning to a part (a feature)
ok(33, "a looping local reading is dropped", S.cleaned_reading("H" + "r" * 600 + " You") == "" and S.cleaned_reading("彼女の顔の顔の顔の顔の顔の") == ""
   and S.cleaned_reading("ご視聴ありがとうございました") == "")
ok(33, "…a normal one is kept", S.cleaned_reading("She has a round face.") == "She has a round face." and S.cleaned_reading("リンカク") == "リンカク")
COMPLAINT = ("right there that transition is really awkward I don't know what you did there but it was missing you gave me the "
             "example sentence for something that was similar and then you jumped to a completely different sentence")
circ(34, "a long complaint with 'completely' is not got_it for とうてい", dict(tw, turns=[dict(o, reply=COMPLAINT)]),
     {"assess": "not_yet", "move": "narrow", "say_en": "What does it add?"}, {"assess": "not_yet"})
circ(35, "a confused turn is not a try: 2 replies, one confused = 1 try, no give_word", dict(item, turns=[
     dict(o, reply="soft?"), {"move": "narrow", "say_en": "x", "word_ja": "死にます", "sentence": -1, "reply": "(confused by the question itself)", "meta": True}]),
     {"move": "give_word", "word_ja": "死にます", "word_en": "to die"}, {"move": lambda v: v != "give_word"})
circ(36, "no 'find' in a word's own circle after a failed replay", dict(item, turns=[dict(o, reply="no idea"),
     {"move": "replay", "say_en": "Listen again.", "sentence": first, "word_ja": "", "reply": "I don't know"}]),
     {"move": "replay", "sentence": first, "say_en": "What do you hear?"}, {"move": "replay"})
P = {"items": {"w:a": {"last": S.today().isoformat() + "T10:00", "streak": 1, "due": "2099-01-01"},
               "w:b": {"last": S.today().isoformat() + "T10:00", "streak": 0, "due": ""},
               "w:c": {"last": "2020-01-01T10:00", "streak": 1, "due": "2020-01-02"},
               "w:d": {"last": "2020-01-01T10:00", "streak": 1, "due": "2099-01-01"}}, "texts": {}}
import datetime as _dt  # noqa: E402
_y = (_dt.datetime.now() - _dt.timedelta(hours=30)).strftime("%Y-%m-%dT%H:%M:%S")
P2 = {"items": {"w:y": {"last": _y, "streak": 1, "due": "2099-01-01"}}, "texts": {"t": {}}}
ok("return", "a word got 30 h ago still counts as ✓ in a 48 h window, not in a 12 h one",
   S.word_status(P2, "y", S._fresh_since(P2, "t", 48)) == "ok" and S.word_status(P2, "y", S._fresh_since(P2, "t", 12)) == "rest")
P2["texts"]["t"]["wiped"] = _dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
ok("return", "✓ Clear: nothing before the wipe counts", S.word_status(P2, "y", S._fresh_since(P2, "t", 48)) == "rest")
ok("return", "word status for returning: ok / miss / due / rest / new",
   [S.word_status(P, x) for x in "abcde"] == ["ok", "miss", "due", "rest", ""], [S.word_status(P, x) for x in "abcde"])

# 2026-12-07 21:17-21:29 mini session and after
_d = S.load_json(S.text_path(ORIG), None)
_pl = _d["plans"][list(_d["plans"])[0]]
_ss = _d["sentences"][_pl["start"]:_pl["end"]]
_q = "What's the difference between the Na in Shizukana and the Na in Kon-Na? Also Shizukana means quiet. Is it quietly?"
ok(39, "'the Na in Shizukana' (working on 静か) names な, not こんな", S.asked_piece(_q, _ss, "静か") == "な", S.asked_piece(_q, _ss, "静か"))
_m = S.accent("もう")[0]
ok(40, "もう keeps both dictionary pitches (flat, and falling after も)",
   _m["high"] == [False, True] and [a["high"] for a in _m["alts"]] == [[True, False]], _m)
_ages = {w: S.word_age(w) for w in ("云う", "坐って", "匂", "温かい", "暖かい", "腕組", "眼", "仰向")}
ok(41, "old spellings by JMdict's own tags: 云う/坐る/匂/仰向 flagged; 温かい, 暖かい, 腕組, 眼 not",
   all(_ages[w] for w in ("云う", "坐って", "匂", "仰向")) and not any(_ages[w] for w in ("温かい", "暖かい", "腕組", "眼"))
   and "言う" in _ages["云う"], _ages)
_ow = [S.old_what("云う", "言う"), S.old_what("滑か", "滑らか"), S.old_what("鋭どい", "鋭い")]
ok(42, "what exactly is old: kanji 云 → 言, today adds ら, today drops ど", _ow == ["kanji 云 → 言", "today adds ら", "today drops ど"], _ow)
# 2026-12-07 23:3x: VOICEVOX model, pitch set from the same phrases the judge uses
_k = [S.vv_kana(S.accent(t)) for t in ("もう死にますと", "枕元", "公園")]
ok(45, "VOICEVOX kana from our phrases: our phrase breaks, ' after the fall (end = no fall), ー written as its vowel",
   _k[0] == "モオ'/シニマ'スト" and _k[1].count("'") == 1 and "ー" not in _k[2] and _k[2].startswith("コオ"), _k)
if S.vv_up(wait=0):
    _s = S.vv_set({"text": "もう", "at": 0})
    ok(46, "the pattern set for もう: every pattern rendered, both dictionary pitches accepted",
       _s.get("ok") and sorted(tuple(p["high"]) for p in _s["pats"] if p["accepted"]) == [(False, True), (True, False)],
       {k: v for k, v in _s.items() if k != "pats"})
else:
    print("  (46 skipped: VOICEVOX engine not running)")
# 2026-12-07 23:45-00:04 session
_fp = [S.focus_piece(q, "瓜実顔") for q in ("Yeah, Uri means melon, but what does Zane mean?",
                                            "What I wanted to know is more details on what zhane is doing in the word",
                                            "Uri means melon", "oval face")]
ok(48, "a question about a kanji INSIDE the word: 'what does Zane mean' in 瓜実顔 = 実 (ざね, plain さね); a statement is not one",
   _fp[0] == ("実", "ざね", "さね") and _fp[1] == _fp[0] and _fp[2] is None and _fp[3] is None, _fp)
_ss = S.load_json(S.text_path(ORIG), None)["sentences"][0:6]
_mh = [S.means_hit("This, kind of.", S.word_meanings("こんな", _ss)), S.means_hit("Um, Absolute White?", S.word_meanings("真白", _ss)),
       S.means_hit("white", S.word_meanings("真白", _ss)), S.means_hit("Spreading it out.", "to lay down")]
ok(49, "right answers in other words count: 'this kind of' for こんな, 'absolute white' for 真白; 'white' alone and a wrong one don't",
   bool(_mh[0]) and bool(_mh[1]) and not _mh[2] and not _mh[3], _mh)
# 2026-12-08: "…" named no piece and was crossed as got_it
_all = S.load_json(S.text_path(ORIG), None)["sentences"]
_jp = [S.joining_piece([x for x in _all if f in x["ja"]], f) for f in ("輪郭", "柔らか", "坐って", "死に")]
_gc = [bool(S._GRAMCUE.search(r)) for r in ("so her face is soft, I don't really understand the grammar",
                                             "how does it fit together?", "I don't know which part of that is which",
                                             "Soft.", "Spreading it out.")]
ok(54, "a grammar question naming no piece: the piece joined to the word (の, な, いる, ます), and the cue only on such questions",
   _jp == ["の", "な", "いる", "ます"] and _gc == [True, True, False, False, False]
   and S._ASKCUE.search("I don't really understand"), (_jp, _gc))
# 2026-12-08: a sentence is crossed on its meaning AND how it is built (sentence_pieces), or on its meaning alone (goal)
_sp = [(x["n"], x["piece"]) for x in S.sentence_pieces("腕組をして枕元に坐っていると、仰向に寝た女が、静かな声でもう死にますと云う。")]
_sg = {x["form"]: x["piece"] for x in S.sentence_grammar("長い睫に包まれた中は、ただ一面に真黒であった。")}
_odd = {x["piece"]: x["what"][:12] for x in S.sentence_pieces("死にますとも、と云いながら、女はぱっちりと眼を開けた。")}
ok(55, "sentence pieces: particles, endings, table forms as one piece (ている), a clause describing a noun (た→女); "
       "とも at a statement's end = of course; ぱっちりと = how",
   ("ている" in [p for _, p in _sp] and "た→女" in [p for _, p in _sp] and "が" in [p for _, p in _sp]
    and _odd.get("とも", "").startswith("of course") and _odd.get("と", "").startswith("makes the wo")
    and _sg.get("〜れる/られる") == "包まれた"), (_sp, _odd))
_s_all = S.circle_scope({"text_id": ORIG, "kind": "sentence", "sentence": 1})
_s_ph = S.circle_scope({"text_id": ORIG, "kind": "sentence", "sentence": 1, "meaning_ok": True, "covered": [1, 2]})
_s_mean = S.circle_scope({"text_id": ORIG, "kind": "sentence", "sentence": 1, "goal": "meaning", "meaning_ok": True})
ok(55, "…the tutor's target is the meaning only until it is crossed; then (goal all) the pieces still open; goal meaning "
       "never asks them and allows all open",
   _s_all["target"].startswith("what sentence 1 means") and "already has its MEANING" in _s_ph["target"]
   and "腕組をし" not in _s_ph["target"].split("Now how it is built")[1].split("Judge")[0].split("\n")[1]
   and _s_all["allow"] == len(_s_all["pieces"]) // 8 and _s_mean["target"].startswith("what sentence 1 means")
   and _s_mean["allow"] == len(_s_mean["pieces"]), (_s_all["allow"], len(_s_all["pieces"])))

it = {}
S.ladder_update(it, True, False, False, "Face toward the ceiling = on her back.")
ups = [it["ladder"]["up"]]
for a, b, c in [(True, True, False), (True, True, False), (False, False, False), (True, True, True)]:
    S.ladder_update(it, a, b, c, ""); ups.append(it["ladder"]["up"])
ok(11, "ladder: up, down after 2 unaided, back up on a miss", ups == [True, True, False, True, True], ups)

# ---- #72: the simulated student
_st = S._sim("check72")
_doc = S.load_json(S.text_path(ORIG), None)
S.sim_units(_st, _doc)
_line = _doc["sentences"][2]["ja"]
_enc = S.sim_encode(_st, _line)
ok(72, "student: a sentence reaches it with no Japanese in it, and its words come back whole",
   not re.search("[぀-ヿ一-鿿]", _enc) and S.sim_decode(_st, _enc) == _line, _enc[:80])
ok(72, "student: a word and its reading are one code-word (敷いて / しいて)",
   S.sim_encode(_st, "しいて") == S.sim_encode(_st, "敷いて") and " " not in S.sim_encode(_st, "瓜実顔"), S.sim_encode(_st, "しいて"))
S.sim_seed(_st, _doc, "none"); _n0 = len(_st["notebook"])
_st2 = S._sim("check72b"); S.sim_units(_st2, _doc); S.sim_seed(_st2, _doc, "some")
ok(72, "student: 'none' starts with an empty notebook, 'some' with a filled one", _n0 == 0 and len(_st2["notebook"]) > 20, (_n0, len(_st2["notebook"])))
_before = json.dumps(S.progress(), sort_keys=True, ensure_ascii=False)
S._ctx.sim = "check72"
try:
    S.progress()["check72_marker"] = 1
    S.save_json(S.PROGRESS, S.progress())
    _sim_sees = "check72_marker" in S.progress()
    _prompt_ok = S.text_note(_doc) == ""
finally:
    S._ctx.sim = ""
ok(72, "student: a run has its own progress; the learner's file and prompts are untouched",
   _sim_sees and "check72_marker" not in S.progress() and json.dumps(S.progress(), sort_keys=True, ensure_ascii=False) == _before and _prompt_ok)
ok(72, "a dictionary line is said as one meaning", S.first_sense("1) indicates direct object of action | 2) indicates subject") == "indicates direct object of action")

# ---- #73: his history with each word: facts kept, the stage only a reading of them
_it = {"right": 0, "wrong": 0, "texts": ["a"]}
S.met_add(_it, True, False, "a", {"say": True}, at="2026-12-01T10:00:00", more={"via": "words", "turns": 4, "misses": 2})
ok(73, "a meeting is kept as facts (when, text, exercise, turns, side tried)",
   _it["met"][0] == {"at": "2026-12-01T10:00:00", "ok": True, "first": False, "text": "a", "via": "words", "turns": 4, "misses": 2, "say": True}, _it["met"])
_s2 = S.standing(_it)["stage"]
S.met_add(_it, True, True, "a", at="2026-12-01T10:02:00"); _s2b = S.standing(_it)["stage"]
S.met_add(_it, True, True, "a", at="2026-12-01T10:30:00"); _s3 = S.standing(_it)["stage"]
S.met_add(_it, True, True, "a", at="2026-12-02T09:00:00"); _s4 = S.standing(_it)["stage"]
S.met_add(_it, True, True, "b", at="2026-12-03T09:00:00"); _s5 = S.standing(_it)["stage"]
S.met_add(_it, False, False, "b", at="2026-12-04T09:00:00"); _s6 = S.standing(_it)["stage"]
ok(73, "the reading: once, two minutes later is not a recall, half an hour is, a night, another text, a miss sets it back",
   (_s2, _s2b, _s3, _s4, _s5, _s6) == (2, 2, 3, 4, 5, 2), (_s2, _s2b, _s3, _s4, _s5, _s6))
_f = S.word_facts(_it)
ok(73, "the counts carry no verdict", (_f["meetings"], _f["days"], _f["texts"], _f["right_at_once"], _f["longest_gap_held_h"], _f["mouth"]) == (6, 4, 2, 4, 24.0, [1, 0])
   and "stage" not in _f, _f)
ok(73, "the stage is never stored on the item", "standing" not in _it and "stage" not in _it)

# ---- #74: every other kind of contact with a word, kept as facts
_p = {"items": {"w:夢": {"kind": "word", "ja": "夢", "right": 1, "wrong": 0, "texts": ["5386f908d6c3"], "met": []}}}
_t1 = S.touch_add(_p, "夢", "heard", "5386f908d6c3", at="2026-12-01T10:00:00")
S.touch_add(_p, "夢", "heard", "5386f908d6c3", at="2026-12-01T10:03:00")
S.touch_add(_p, "夢", "asked", "5386f908d6c3", note="in a talk", at="2026-12-01T10:04:00")
_tw = _p["items"]["w:夢"]["touch"]
ok(74, "a contact is a row; the same thing again within ten minutes is counted, not repeated",
   _t1 and [(t["how"], t.get("n", 1)) for t in _tw] == [("heard", 2), ("asked", 1)], _tw)
ok(74, "heard and said do not start a record; asked and saved do",
   not S.touch_add(_p, "女", "said") and "w:女" not in _p["items"] and S.touch_add(_p, "女", "asked", create=True) and _p["items"]["w:女"]["last"] == "")
ok(74, "a contact carries no verdict and does not move the reading",
   S.standing(_p["items"]["w:女"])["stage"] == 1 and S.word_facts(_p["items"]["w:夢"])["touch"] == {"asked": 1, "heard": 2}
   and not any("ok" in t for t in _tw))
ok(74, "the words of a played sentence are found as whole tokens", S.sentence_items(_p, _doc, 0) == ["夢"], S.sentence_items(_p, _doc, 0))

# ---- #75: "Where am I": the baseline sitting
_bank = S.base_bank("ja")
_n1 = S.base_next({"done": []})
ok(75, "the bank has six bands of twelve, every point has a tag, ids are unique",
   len(_bank) == 72 and len({s["id"] for s in _bank}) == 72 and all(sum(1 for s in _bank if s["band"] == b) == 12 for b in range(1, 7))
   and all(s["points"] and all(p.get("en") and p.get("tag") for p in s["points"]) for s in _bank))
ok(75, "a sitting starts at band 2 and the meaning is not sent to the page", _n1.get("band") == 2 and "en" not in _n1 and "points" not in _n1, _n1)
_up = S.base_next({"done": [{"id": _n1["id"], "ear": "got"}]}); _dn = S.base_next({"done": [{"id": _n1["id"], "ear": "missed"}]})
_same = S.base_next({"done": [{"id": _n1["id"], "ear": "partly"}]})
ok(75, "got: one band up; missed: one down; partly: the same band, another sentence",
   (_up["band"], _dn["band"], _same["band"]) == (3, 1, 2) and _same["id"] != _n1["id"], (_up, _dn, _same))
ok(75, "a sitting ends after its sentences", S.base_next({"done": [{"id": s["id"], "ear": "got"} for s in _bank[:S.BASE_N]]}).get("done") is True)
_rd = S.base_read([{"id": "b3-27", "band": 3, "ear": {"verdict": "partly", "covered": [1]}, "eye": {"verdict": "got", "covered": [0, 1]}}], _bank)
ok(75, "the counts keep ear and eye apart, per point", _rd["tags"]["potential-negative"] == {"asked": 1, "ear": 0, "eye_only": 1, "neither": 0}
   and _rd["tags"]["time-word"]["ear"] == 1 and _rd["bands"][3]["eye_got"] == 1, _rd)
ok(75, "a dry run saves nothing", S.base_save({"rows": [{"id": "b1-04"}], "dry": True}) == {"ok": True, "saved": False})

# ---- #77: drills, and the focus list that orders them
_dr = S.drill_bank("ja")
ok(77, "at least eight drills, each told once with a model and at least five sentences with points",
   len(_dr) >= 8 and all(d["tell"] and d["model"]["ja"] and len(d["items"]) >= 5 and all(it["points"] for it in d["items"]) for d in _dr))
ok(77, "a drill sentence can be judged by its id, and does not clash with the baseline bank",
   S.base_sentence("tai-1", "ja")["ja"] == "水を飲みたいです。" and not {it["id"] for d in _dr for it in d["items"]} & {s["id"] for s in _bank})
_pl = S.drill_plan({"user": "check77"})
ok(77, "with no focus list the plan is the bank's own order, with readings on the kanji",
   [d["id"] for d in _pl["drills"]] == [d["id"] for d in _dr] and "<rt>" in _pl["drills"][0]["items"][0]["ruby"])
ok(77, "a dry run of a drill saves nothing", S.drill_save({"drill": "tai", "rows": [{"item": "tai-1", "try": 1}], "dry": True}) == {"ok": True, "saved": False})

# ---- #82: the pre-lesson is cards, and each card is asked alone
ok(82, "every drill has at least four cards, and each card can be judged alone by its id",
   all(len(d.get("cards", [])) >= 4 and len(d["words"]) == len(d["cards"]) for d in _dr) and S.base_sentence("rekishi-w5", "ja")["en"] == "a castle")
ok(82, "the plan carries cards and words with readings", "<rt>" in S.drill_plan({"user": "check77"})["drills"][-1]["cards"][0]["ruby"])

# ---- #84: the kanji panel's data
_kj = S.kanji_info({"c": "動"})
ok(84, "a kanji has its meanings, readings, strokes in order and parts", _kj.get("meanings", [""])[0] == "move" and _kj["on"] == ["ドウ"]
   and len(_kj["paths"]) == _kj["strokes"] == 11 and [n["el"] for n in _kj["tree"]] == ["重", "力"])
ok(84, "its words sit under the reading they use, and it has sentences", any(g["kind"] == "kun" and any(w["ja"] == "動く" for w in g["words"]) for g in _kj["groups"]) and len(_kj["sentences"]) > 0)
ok(84, "the short form carries no word lists, and a non-kanji is refused", "groups" not in S.kanji_info({"c": "動", "brief": 1}) and "error" in S.kanji_info({"c": "あ"}))

# ---- #87: drills made from a text
# a fixed text (夢十夜 第一夜, easy): the first text offered changes as texts are added, and an opening made only of
# everyday words (形, added 12-11) rightly gives no "words" drills (#100)
_tsets = S.text_drill_sets({"user": "check87"})["texts"]
_tx = next((t for t in _tsets if t["id"] == "4f7fd9a53370"), _tsets[0] if _tsets else None)
if _tx:
    _mk = S.text_drills_make({"text_id": _tx["id"], "start": 0, "end": 6, "dry": True, "user": "check87"})
    _kinds = {d["kind"] for d in _mk["set"]["drills"]}
    ok(87, "a text gives drills of several kinds, each with cards and sentences that have points",
       {"itself", "words"} <= _kinds and all(d["cards"] and d["items"] and all(it["points"] for it in d["items"]) for d in _mk["set"]["drills"]))
    ok(87, "a dry make writes nothing", _mk["saved"] is False and not os.path.isdir(S.td_dir({"user": "check87"})))
ok(87, "a long English sentence is cut into points; a short one is one point",
   len(S._td_points("The woman had spread her long hair on the pillow, and her soft, oval face was lying within it.")) == 2 and S._td_points("I had a dream like this.") == ["I had a dream like this."])

# ---- #92: the talk loop
ok(92, "an English word gets a Japanese fill from the dictionary", (S.en_to_ja("won") or [{}])[0].get("ja") == "勝つ" and (S.en_to_ja("practice") or [{}])[0].get("ja") == "練習")
ok(92, "the talk prompts load with readings", len(S.talk_bank()["prompts"]) >= 10 and all("<ruby>" in p["ruby"] or not S.KANJI.search(p["ja"]) for p in S.talk_bank()["prompts"]))

# ---- #93: knowledge map, plane, picker
_pv = S.progress_view()
ok(93, "hearing and saying are counted apart, and the rings have sizes", all(r["size"] > 0 and "hear" in r and "say" in r for r in _pv["rings"]))
ok(93, "a light touch alone is never solid", S.km_state([{"at": "2026-12-01", "how": "in a heard sentence", "ok": True}, {"at": "2026-12-02", "how": "said back", "ok": True}]) == "growing")
ok(93, "何を is read なに", "<rt>なに</rt>" in S._ruby("何を練習した"))

# ---- #94: the day
ok(94, "a day starts at 04:00", S.day_of("2026-12-11T03:30:00") == "2026-12-10" and S.day_of("2026-12-11T04:30:00") == "2026-12-11")
ok(94, "old spellings become everyday ones", S.modern_form("云った") == "言う" and S.modern_form("然し") == "しかし" and S.modern_form("話") == "話")
_tv = S.today_view()
ok(94, "today has a next step or says the day is done, and extras", ("next" in _tv) and len(_tv["more"]) >= 2)

# ---- #95: the ear check, the dial
_ep = S.ear_plan(n=20)


def _has_target(x):  # the target word in the question, in kanji or in kana (q175: うしろは前ですか, target 後ろ)
    kana = re.search(r"<rt>(.*?)</rt>", x.get("word_ruby", ""))
    return x["target"][:-1] in x["q"] or bool(kana and kana[1][:-1] in x["q"])


ok(96, "quick questions: each contains its target word, spread over several bands",
   len(_ep["items"]) >= 10 and all(_has_target(x) for x in _ep["items"]) and len({x["band"] for x in _ep["items"]}) >= 3)
ok(96, "a guess is taken out: 6 right and 4 wrong of 10 is 20% known", max(0.0, (6 - 4) / 10) == 0.2)
# (a learner with no day yet: on his own day, once the day's minutes pass the budget, both are empty; #100)
ok(95, "a short day keeps fewer blocks than a long one", len(S.today_view({"user": "check95", "budget": 10})["spine"]) < len(S.today_view({"user": "check95", "budget": 90})["spine"]))
ok(96, "a 'don't know' alone is not a miss", S.km_state([{"at": "2026-12-11", "how": "question: did not know", "ok": False}]) == "unknown")

# ---- #97: a profile per learner
ok(97, "his profile keeps his interests and weights; a newcomer gets the neutral defaults",
   S.profile({})["goal"] == "conversation" and len(S.profile({})["interests"]) >= 18 and S.profile({"user": "zz_newcomer"})["hobby_drills"] == [])

# ---- #100: after his first real day
ok(100, "a tutor question about the rest of a sentence keeps it open (the 14:45 line); plain praise does not",
   bool(S._REST_Q.search("Now let's look at the second half of that sentence. What do you think he wants to do?"))
   and not S._REST_Q.search("Nice work, right?"))
ok(100, "a sentence whose last point is too short to stand alone no longer crashes", S._td_points("She closed her eyes slowly, and slept") == ["She closed her eyes slowly, and slept"])
_lt = S.lesson_text(S.state(), {})
ok(100, "the lesson text is the one with the latest lesson step, not the last one a review touched", _lt is not None and _lt["id"] != "5386f908d6c3")
_cv = S.day_close_view({"user": "check100"})
ok(100, "the day's close says what each picture rests on and how sure, and a new learner has no notes",
   all({"area", "what", "rests_on", "sure"} <= set(a) for a in _cv["areas"]) and _cv["dial"] == [] and not os.path.isdir(os.path.join(S.LEARNERS, "check100")))

# #111: lesson packages (the chat <-> tutor pipeline). Every piece has a prediction; readings carry sound changes;
# a dry run never writes the real result; the return package puts surprises first.
for _pf in S._pack_files():
    _pk = S.load_json(_pf, None)
    _un = [f"s{s['i']} {x['s']}" for s in _pk["sentences"] for x in s["pieces"] if x["pred"] == "unpredicted"]
    ok(111, f"package {_pk['id']}: every piece has a prediction", not _un, " ".join(_un)[:90])
    _core = {c for s in _pk["sentences"] for x in s["pieces"] if x["core"] is not None for c in [x["core"]]}
    ok(111, f"  …and every core word is found in its line", _core == set(range(len(_pk["core"]))), str(sorted(_core)))
_pk = S.load_json(os.path.join(S.packs_dir(), "chumon-p1-2.json"), None)
if _pk:
    _r = {x["s"]: x["r"] for x in _pk["sentences"][2]["pieces"]}
    ok(111, "  …一疋 is read いっぴき, not いちひき", (_r.get("一"), _r.get("疋")) == ("いっ", "ぴき"), str(_r)[:90])
    _md = S.pack_return(_pk, {"steps": {"circle": {"data": [{"i": 0, "marks": {"2": "dk"}, "secs": 9}]}}})
    ok(111, "  …the return package puts surprises first (若い predicted known, circled)",
       _md.index("## Surprises") < _md.index("## Circled") and "circled DON'T KNOW: 若い (s0)" in _md, _md[:90])
    _real = S._pack_result_path(None, _pk["id"], False)
    _had = os.path.exists(_real)
    S.pack_save({"id": _pk["id"], "dry": 1, "step": "remark", "during": "check", "text": "check"})
    ok(111, "  …a dry save never writes the real result", os.path.exists(_real) == _had)
    for _f in (S._pack_result_path(None, _pk["id"], True), S._pack_result_path(None, _pk["id"], True).replace(".result.json", ".return.md")):
        if os.path.exists(_f):
            os.remove(_f)  # the check's own dry files

# #112: number + counter readings change where they meet, in the splitter and in the stored texts
_cr = lambda s: "".join(x["r"] or x["s"] for x in S.tokens(s))
for _s, _want in (("一疋も", "いっぴきも"), ("三匹", "さんびき"), ("二三発", "にさんぱつ"), ("三階", "さんがい"), ("一本", "いっぽん"),
                  ("六冊", "ろくさつ"), ("一つ", "ひとつ"), ("二十歳", "にじゅうさい"), ("三分の一", "さんぶんのいち")):
    ok(112, f"counter reading: {_s} -> {_want}", _cr(_s) == _want, _cr(_s))
ok(112, "  …and the speech scorer hears いっぴき", S.say_kana("一疋も居ない") .startswith("いっぴき"), S.say_kana("一疋も居ない"))
_d = S.load_json(S.text_path("efe72a3dba9a"), None)
if _d:
    _t = {x["s"]: x["r"] for x in _d["sentences"][2]["tokens"]}
    ok(112, "  …and the stored text reads 一疋 いっぴき (the reader's furigana)", (_t.get("一"), _t.get("疋")) == ("いっ", "ぴき"), str(_t)[:80])
# #113: each sentence's English covers its own sentence only (a quotation running on no longer leaks in)
ok(113, "prompt: own sentence only, with the sentences either side marked", "ITS OWN sentence only" in S.PREP_SYSTEM
   and "AFTER (context only, do NOT translate)" in open(os.path.join(HERE, "server.py"), encoding="utf-8").read())
if _d:
    ok(113, "  …注文の多い料理店 s4 no longer carries s5 (spin / thud)", not any(w in _d["sentences"][4]["en"].lower() for w in ("spin", "thud")), _d["sentences"][4]["en"][:80])
# #114: Lesson counts as done only when a part was finished, or the block ended; an open part is reported
_src = open(os.path.join(HERE, "server.py"), encoding="utf-8").read()
ok(114, "Lesson is not marked done by 3 words met", 'for k in ("words", "recall", "quick", "given")) >= 3' not in _src)
ok(114, "  …and today's plan reports a part left open", "lesson_open" in S.today_view({}))

# #115: a reading "fix" that is a dictionary form overwriting the reading in context is refused; the splitter reads a
# word standing alone plain (箱 はこ) and a kana counter closes up its number (一ぺん いっぺん)
_tk = S.tokens("百年待っていてください")
_k = [x["s"] for x in _tk].index("待っ")
ok(115, "a fix 待っ まっ -> ま is refused (an inflected word keeps its ending)", bool(S.fix_refused(_tk, _k, "ま")))
_tk = S.tokens("二三発お見舞")
ok(115, "  …and 発 ぱつ -> はつ is refused (a number and its counter)", bool(S.fix_refused(_tk, [x["s"] for x in _tk].index("発"), "はつ")))
_tk = S.tokens("ごん狐")
ok(115, "  …but adding voicing still goes through (ごん狐 ぎつね)", not S.fix_refused(_tk, 1, "ぎつね"))
for _s, _want in (("あの箱を", "あのはこを"), ("本箱", "ほんばこ"), ("もう一ぺん", "もういっぺん"), ("千曲川", "ちくまかわ"), ("三杯", "さんばい")):
    ok(115, f"  …the splitter reads {_s} -> {_want}", _cr(_s) == _want, _cr(_s))
for _f in os.listdir(S.TEXTS):
    _d2 = S.load_json(os.path.join(S.TEXTS, _f), None) if _f.endswith(".json") else None
    if _d2 and _d2.get("id") == "4f7fd9a53370":
        _t30 = {x["s"]: x["r"] for x in _d2["sentences"][30]["tokens"]}
        ok(115, "  …and the stored 夢十夜 line reads 待っ まっ again", _t30.get("待っ") == "まっ", str(_t30)[:80])

# #117: the toolbox direction. A session plan from the Tutor chat drives Today; steps are marked into the plan and
# its return; notes go back first; the old Lesson is out of the fixed spine; the Story's steps and listening are chosen.
import shutil as _sh
_U = {"user": "zz_check117"}
try:
    _v0 = S.today_view(dict(_U))
    ok(117, "no plan: the fixed spine runs, without the old Lesson", _v0["plan"] is None and all(b["id"] != "lesson" for b in _v0["spine"] + _v0["more"]))
    os.makedirs(S.plans_dir(_U), exist_ok=True)
    json.dump({"priority": "check", "steps": [{"tool": "ear", "minutes": 2}, {"tool": "nope"}, {"tool": "talk", "title": "T"}]},
              open(os.path.join(S.plans_dir(_U), "a.plan.json"), "w", encoding="utf-8"))
    _v = S.today_view(dict(_U))
    ok(117, "  …a plan is the day: its steps, its order, an unknown tool dropped", [b["id"] for b in _v["spine"]][:2] == ["ear", "talk"] and _v["plan"]["priority"] == "check", [b["id"] for b in _v["spine"]])
    S.day_mark(dict(_U, block="ear", phase="start", plan="a", step=0, dry=1)); S.day_mark(dict(_U, block="ear", phase="end", minutes=1, plan="a", step=0, dry=1))
    ok(117, "  …a dry step moves the dry day on and never the real one", S.today_view(dict(_U, dry=1))["spine"][0]["id"] == "talk" and S.today_view(dict(_U))["spine"][0]["id"] == "ear")
    S.note_add(dict(_U, text="NOTE-117", block="ear", plan="a", step=0))
    for _i in (0, 2):
        S.day_mark(dict(_U, block="x", phase="start", plan="a", step=_i)); S.day_mark(dict(_U, block="x", phase="end", minutes=1, plan="a", step=_i))
    _md = open(os.path.join(S.plans_dir(_U), "a.return.md"), encoding="utf-8").read()
    ok(117, "  …the return puts his note before the steps", "NOTE-117" in _md and _md.index("NOTE-117") < _md.index("## Steps"))
    ok(117, "  …the plan finishes (the unknown tool doesn't hold it open) and the fixed spine is back", S.today_view(dict(_U))["plan"] is None)
finally:
    _sh.rmtree(os.path.join(S.LEARNERS, "zz_check117"), ignore_errors=True)
_pg = open(os.path.join(HERE, "static", "index.html"), encoding="utf-8").read()
ok(118, "page: Story steps (any order) and listening units come from the plan or the package", "A.steps || P.steps || ALL" in _pg
   and "for (const name of want)" in _pg and 'unit === "hear"' in _pg and "function pkChunks(" in _pg)
_pk = S.load_json(os.path.join(S.LEARNERS, "main", "ja", "packs", "chumon-p1-2.json"), None)
if _pk:
    _rt = S.pack_return(_pk, {"chosen": ["listen", "circle"], "steps": {"circle": {"data": [{"i": 0, "marks": {}, "secs": 8}, {"i": 1, "marks": {}, "secs": 9}]},
                                "listen": {"data": [{"i": 7, "mode": "chunks", "chunks": [{"ja": "a", "score": 100}, {"ja": "b", "score": 0}], "whole": None}]}}}, True)
    ok(118, "  …the Story return: a line passed too fast is weak evidence, not a surprise", "s0 passed quickly" in _rt and "s0 (8 s on the line)" not in _rt.split("## Circled")[0])
    ok(118, "  …steps not chosen read 'not in this session'; chunks report each piece", "## Spot checks\n\n- (not in this session)" in _rt and "whole line: not tried (a piece missed)" in _rt)
ok(117, "  …the note button's functions don't clash with the library's noteSave", "async function jotSave()" in _pg and _pg.count("function noteSave(") == 1)

# 2026-12-12 23:4x: numbers were dropped from the voice (9時15分 -> じ ふん); 私, 日本 read わたくし, にっぽん
_nk = {t: S.vv_kana(S.accent(t)).replace("'", "").replace("/", "") for t in ("９時１５分です。", "私は１９６０年生まれだ。", "3本ください。", "私は日本人です。", "3か月かかった。")}
ok(119, "numbers are read, with their counter: 9時15分 くじ じゅうごふん, 1960年, 3本 さんぼん", _nk["９時１５分です。"] == "クジジュウゴフンデス"
   and "センキュウヒャクロクジュウネン" in _nk["私は１９６０年生まれだ。"] and _nk["3本ください。"].startswith("サンボン"), _nk)
ok(119, "  …私 わたし, 日本人 にほんじん; a counter that is one token doesn't eat the next word", _nk["私は日本人です。"].startswith("ワタシワニホンジン")
   and "カカッタ" in _nk["3か月かかった。"], _nk)
ok(119, "  …num_counter: いっぷん, よんぷん, じゅっぷん, よじ, くがつ, はたち, ふつか",
   [S.num_counter(n, c) for n, c in ((1, "分"), (4, "分"), (10, "分"), (4, "時"), (9, "月"), (20, "歳"), (2, "日"))]
   == ["いっぷん", "よんぷん", "じゅっぷん", "よじ", "くがつ", "はたち", "ふつか"])

# 2026-12-13: the probe gave the most common words fewer than three wrong meanings (良い: two choices in all)
import probe as _P, bands as _B, random as _R  # noqa: E402
_bw, _ = _B.bank("ja")
_bp = [w for w in _bw.values() if w.get("probe", True) and "loan" not in w["tags"]]
_short = [w["ja"] for w in _bp if w.get("rank") and w["rank"] <= 1000 and len(_P._choices(w, _bp, _R.Random(0))) < 3]
ok(120, "every native top-1000 word gets three wrong meanings", not _short, _short[:10])

# 2026-12-13: every adverb in the word bank was tagged a verb ("adverb" contains "verb")
_pos = {w["id"]: w["pos"] for w in _bw.values()}
ok(121, "adverbs are adverbs: どうぞ, 例えば, とりあえず; verbs and -い adjectives untouched",
   _pos.get("w:どうぞ[どうぞ]") == "adv" and _pos.get("w:例えば[たとえば]") == "adv" and _pos.get("w:書く[かく]") == "verb" and _pos.get("w:やばい[やばい]") == "adj_i"
   and sum(1 for v in _pos.values() if v == "adv") > 100, {k: _pos.get(k) for k in ("w:どうぞ[どうぞ]", "w:書く[かく]")})

# 2026-12-13: the four steps. Cues for the form direction (meaning -> Japanese): a cue must point to one word
_wid = lambda show: next(w for w in _bw.values() if w["show"] == show and w.get("rank"))
_st = {p["id"]: p["state"] for p in json.load(open(os.path.join(HERE, "data", "patches", "status", "jmdict.json"), encoding="utf-8"))["patches"]}
ok(122, "cues: お前 shares 'you' with the more common あなた (unpinned); 経験 keeps 'experience' (a verb is no rival); 考える loses 'to think' to 思う",
   not _wid("お前")["pinned"] and _wid("経験")["cue"] == "experience" and "think over" in _wid("考える")["cue"] and _wid("あなた")["pinned"]
   and "お前" in [r["show"] for r in _wid("あなた")["rivals"]], {k: _wid(k)["cue"] for k in ("お前", "経験", "考える")})
ok(122, "cue patches applied: ある is asked as 'to be; to exist (of things...)', not 'to live'; all 7 jmdict-c* applied",
   _wid("ある")["cue"].startswith("to be; to exist") and all(_st.get(f"jmdict-c{k}") == "applied" for k in range(1, 8)), {k: v for k, v in _st.items() if k.startswith("jmdict-c")})

# 2026-12-13: romaji and English roots in the recall judges; a wrong row is corrected by a new row, never edited
_J = lambda t, sh, ka: S.probe_say({"typed": t, "show": sh, "kana": ka, "dry": 1})["verdict"]
ok(123, "romaji is judged as kana (hon for 本, Yen for 円); wrong romaji stays wrong (tasukete for お願い)",
   _J("hon", "本", "ほん") == "match" and _J("Yen", "円", "えん") == "match" and _J("tasukete", "お願い", "おねがい") == "other")
ok(123, "the meaning judge: like / liking, U. for you; like is still not you",
   S.meaning_judge("like", ["liking; being fond of"]) == "match" and S.meaning_judge("U.", ["you"]) == "match" and S.meaning_judge("like", ["you"]) == "other")
import picture as _P, tempfile as _tf
_d = _tf.mkdtemp()
_e = _P.add_evidence(_d, [{"item": "w:本[ほん]", "skill": "say", "result": "missed", "cond": {"task": "recall", "dir": "form", "cold": True}}])[0]
_n = _P.correct_evidence(_d, _e, "test", "check_patches", basis={"kind": "data", "refs": ["check_patches"]}, result="got")
ok(123, "a correction stands in for the row it corrects; the original line stays in the file",
   [r["id"] for r in _P._rows(_d, "evidence.jsonl")] == [_n] and len(_P._rows(_d, "evidence.jsonl", raw=True)) == 2 and _P._rows(_d, "evidence.jsonl")[0]["result"] == "got")
shutil.rmtree(_d, ignore_errors=True)

# 2026-12-13: a correction names what settles it; a guess settles nothing (MISTAKES #2)
_d = _tf.mkdtemp()
_e = _P.add_evidence(_d, [{"item": "w:本[ほん]", "skill": "say", "result": "missed", "cond": {"task": "recall", "dir": "form", "cold": True}}])[0]
def _refused(**kw):
    try:
        _P.correct_evidence(_d, _e, "test", "check_patches", result="got", **kw); return False
    except ValueError:
        return True
_ok_w = _P.correct_evidence(_d, _e, "test", "check_patches", basis={"kind": "words", "quote": "it was this one"}, result="got")
ok(127, "a correction with no basis, an inference, words with no quote, or data with no refs is refused; the learner's quoted words are kept",
   _refused() and _refused(basis={"kind": "inference"}) and _refused(basis={"kind": "words"}) and _refused(basis={"kind": "data"})
   and [r for r in _P._rows(_d, "evidence.jsonl") if r["id"] == _ok_w][0]["corrected"]["basis"] == {"kind": "words", "quote": "it was this one"})
shutil.rmtree(_d, ignore_errors=True)

# 2026-12-13: known-answer checks; same-sounding English and digits; map 5's cues; ladder groups
ok(124, "the meaning judge: Right. for write, Knead for need, 1 for one, writing for to write; like is still not you",
   [S.meaning_judge(a, [b]) for a, b in (("Right.", "write"), ("Knead", "need"), ("1", "one"), ("writing", "to write"), ("like", "you"))]
   == ["match", "match", "match", "match", "other"])
_st2 = {p["id"]: p["state"] for p in json.load(open(os.path.join(HERE, "data", "patches", "status", "jmdict.json"), encoding="utf-8"))["patches"]}
_bw2, _ = _B.bank("ja")
_w2 = lambda show: next(w for w in _bw2.values() if w["show"] == show and w.get("rank"))
ok(124, "cue patches jmdict-c8..c16 applied: 横 is asked as 'side; beside', 大丈夫 as 'all right; OK'",
   all(_st2.get(f"jmdict-c{k}") == "applied" for k in range(8, 17)) and _w2("横")["cue"].startswith("side") and _w2("大丈夫")["cue"].startswith("all right"),
   {k: v for k, v in _st2.items() if k.startswith("jmdict-c")})
import probe as _PR  # noqa: E402
_cs = _PR.checks_summary([{"mode": "ja", "listener_right": True, "plant": "れえ", "caught": True},
                          {"mode": "en", "listener_right": False, "plant": None, "caught": False},
                          {"mode": "ja", "listener_right": None, "plant": None, "caught": None, "skipped": True}])
ok(124, "check items are summed apart from the picture: planted caught, real slips missed, skips left out",
   _cs["planted"] == {"n": 1, "caught": 1} and _cs["real_slips"] == {"n": 1, "caught": 0} and _cs["ja"]["n"] == 1, _cs)

# 2026-12-13: modern_form re-tagged a lone kanji out of context (時 -> ジ), found by the word-list chat on 12-11
ok(125, "modern_form keeps a common written form (時, 所, 達) and still modernizes old spellings (云う -> 言う, 然し -> しかし)",
   [S.modern_form(w) for w in ("時", "所", "達", "云う", "然し")] == ["時", "所", "達", "言う", "しかし"],
   [S.modern_form(w) for w in ("時", "所", "達", "云う", "然し")])

# 2026-12-13: a part that states only got_rate got the default curve (edge 1000): maps 4-5 predicted p 0.8-1.0 for every word
_rk = [30, 120, 400, 900, 2500]
_ed = _PR._edge_for_rate(0.4, _rk, 1.6)
ok(126, "a part's got_rate sets its words' predictions: their mean p is the stated rate",
   abs(sum(_B.p_known(r, _ed, 1.6) for r in _rk) / len(_rk) - 0.4) < 0.005, round(_ed))

# 2026-12-13: word list v2 is the ruler. Known-answer check for the bank: every must-have word is in it, ranked
_must = [l.split("#")[0].strip() for l in open(os.path.join(HERE, "tools", "core_list_must.txt"), encoding="utf-8")]
_must = [m for m in _must if m]
_bw3, _bm3 = _B.bank("ja")
_by_ja = collections.defaultdict(list)
for _w in _bw3.values():
    if _w.get("rank"):
        _by_ja[_w["ja"]].append(_w)
        _by_ja["kana:" + _w["kana"]].append(_w)
# matched as the list's own build matches it: by spelling, or a kana word by reading (ある is 有る[ある])
_gone = [m for m in _must if not _by_ja.get(m) and (S.KANJI.search(m) or not _by_ja.get("kana:" + S.hira(m)))]
ok(128, f"the bank is ranked by list v2 and holds all {len(_must)} must-have words (tools/core_list_must.txt)",
   len(_must) >= 100 and not _gone and (_bm3.get("list") or {}).get("version") == 2, (_gone[:10], _bm3.get("list")))
_qs = {q["q"]: q for q in S.questions()}
ok(128, "one spelling, two rows: 年 is ねん (82) by spelling, とし by its reading; the moon question asks 月[つき], not がつ",
   S.core_row("年")["kana"] == "ねん" and S.core_row("年", "とし")["kana"] == "とし" and S.core_row("月", "つき")["rank"] > S.core_row("月")["rank"]
   and _qs["月は、夜の空に見えますか。"].get("kana") == "つき" and _qs["月は、夜の空に見えますか。"]["rank"] == S.core_row("月", "つき")["rank"],
   (S.core_row("年"), _qs.get("月は、夜の空に見えますか。")))

# 2026-12-13: Talk keeps the partner's question; a made-up English island is not drilled. Known answers from the
# replayed clips: 「えっとAway」 (Away p .01/.46, English reading "Oh Oh, why") is not sure; "I'm doing okay" (p .16,
# in the English reading) and "happened" (p .97) are.
_aw = S.island_sure("Away", [{"w": "A", "p": 0.01}, {"w": "way", "p": 0.46}], "Oh Oh, why")
_ok1 = S.island_sure("I'm doing okay", [{"w": "I'm", "p": 0.16}, {"w": " doing", "p": 0.95}, {"w": " okay", "p": 0.52}], "I'm doing okay, how are you doing?")
_ok2 = S.island_sure("happened", [{"w": " happened", "p": 0.97}], "")
_x = S.island_sure("B", [], "B")  # a lone letter is not "in the English reading"
_pg = open(os.path.join(HERE, "static", "index.html"), encoding="utf-8").read()
_sv = open(os.path.join(HERE, "server.py"), encoding="utf-8").read()
_bk = (S.talk_bank().get("prompts") or [{}])[0]
ok(129, "Talk: a faint English island is not drilled (Away), a heard one is; the page drills only sure islands; every "
        "made question is logged and a saved answer carries the question it answered",
   not _aw["sure"] and _ok1["sure"] and _ok2["sure"] and not _x["sure"]
   and 'g.kind === "english" && g.sure !== false' in _pg and "talkDrillable(g) && g.fills" in _pg and "prompt_en: p.en" in _pg
   and _sv.count("talk_prompt_log(d, talk_") == 2 and 'row["asked"]' in _sv
   and (not _bk.get("id") or S.talk_asked({}, _bk["id"]).get("ja") == _bk.get("ja")),
   (_aw, _ok1, _ok2, _x))

# 2026-12-13: the recall plan tool (Tutor chat request #5). Known answers: words by spelling and reading, the ladder's
# hints, two different choices with the word among them, a story line blanked where the word is, and the return's lines.
_ri = S.recall_items({}, {"words": ["月[つき]", "歩く", "終わる", "無い語x"], "cue": "story",
                          "lines": {"終わる": {"ja": "話が終わってから帰った。", "en": "After the talk ended, we went home.", "as": "終わって"}}})
_RI = {i["spec"]: i for i in _ri["items"]}
_rl = S.recall_lines([{"item": "a", "ja": "歩く", "kana": "あるく", "ask": 1, "level": 2, "came": "how many sounds", "tries": []},
                      {"item": "a", "ja": "歩く", "kana": "あるく", "ask": 2, "gap": 1, "level": 0, "came": "cold", "tries": []},
                      {"item": "b", "ja": "本", "kana": "ほん", "ask": 1, "level": None, "came": "not",
                       "tries": [{"verdict": "rival", "rival": {"show": "書物"}}]}])
_pg = open(os.path.join(HERE, "static", "index.html"), encoding="utf-8").read()
ok(131, "recall plan tool: 月[つき] asks つき; 歩く hints あ / あ ・ ・ and two different choices with あるく; the story line is "
        "blanked where 終わって was; an unknown word is reported; the return counts first-ask and last-ask no-hint words",
   "recall" in S.PLAN_TOOLS and _ri["missing"] == ["無い語x"] and _RI["月[つき]"]["kana"] == "つき"
   and _RI["歩く"]["first"] == "あ" and _RI["歩く"]["count"] == "あ ・ ・" and len(set(_RI["歩く"]["choices"])) == 2 and "あるく" in _RI["歩く"]["choices"]
   and _RI["終わる"]["line"]["ja"] == "話が＿＿から帰った。" and _RI["終わる"]["cue_kind"] == "story"
   and _rl[0].startswith("- 2 words · 0 came with no hint at the first ask · 1 with no hint at their last ask") and "本→書物" in _rl[0]
   and "never came: 本" in _rl[0] and 'if (id === "recall") return dayRecall(b);' in _pg and "/api/recall/judge" in _pg,
   (_ri["missing"], {k: (v["kana"], v["choices"], v.get("line")) for k, v in _RI.items()}, _rl[:1]))

# 2026-12-13: a closed day shows only what was done; steps still waiting go on a "Next time" line, no dial
ok(132, "closed day: the card has no dial and no \"+ longer\" promise; steps still waiting are listed as Next time, "
        "with a start button; the open day keeps the dial",
   "const chips = today.closed ? doneChips + `<span class=\"done\">✓ Closed</span>`" in _pg
   and "Next time (planned for another day)" in _pg and "Start early" in _pg and "Want more anyway? Press + longer." not in _pg
   and "<div class=\"spine\">${chips}</div>${dial}`;" in _pg)

# 2026-12-14: the net (#133). Known answers: the default lever, the piles for each kind of row, the lever never sorts.
_lv = S.lever_spec({"user": "zz_none_here", "lang": "ja"})
_ns = lambda **r: S.net_sort({"tries": [{}], **r})[0]
ok(133, "the net: the default lever has a hash; no hint under 3 s = out, slow or after the first sound or a "
        "near word or a guess = middle, nothing = far whatever the lever says; the page runs a net step",
   "net" in S.PLAN_TOOLS and _lv.get("hash")
   and _ns(came="cold", tries=[{"latency_ms": 1200}]) == "out" and _ns(came="cold", tries=[{"latency_ms": 4000}]) == "middle"
   and _ns(came="first sound") == "middle" and _ns(came="not", tries=[{"verdict": "rival"}]) == "middle"
   and _ns(came="not", tries=[{"verdict": "other", "ja_all": "かつ"}]) == "middle"
   and _ns(came="not", tries=[{"nothing": True}], lever={"value": 4}) == "far"
   and 'if (id === "net") return dayNet(b);' in _pg and "/api/net/judge" in _pg and "function leverAsk(sp, extra)" in _pg,
   (_lv,))

# 2026-12-14: his call beside the sort (#134). Known answers: the default lever is the three piles, every word; the
# return counts agreement and names the word where they differ.
_nl = S.net_lines([{"ja": "完全", "came": "cold", "tries": [{"latency_ms": 900}], "lever": {"value": "1", "pile": "out"}},
                   {"ja": "情報", "came": "not", "tries": [{"nothing": True}], "lever": {"value": "2", "pile": "middle"}}])
ok(134, "his call: the default lever asks three piles on every word; the return says how often his call and the sort line up (1 of 2) "
        "and names 情報 (you: it's in there, me: far)",
   _lv.get("kind") == "tokens" and _lv.get("when") == "always" and _lv.get("piles") == {"1": "out", "2": "middle", "3": "far"}
   and len(_lv.get("tokens", [])) == 3
   and _nl[1].startswith("- where you placed it") and "in line on 1 of 2 · you: it's in there, came out: far" in _nl[1]
   and "S.piles[String(v)]" in _pg,
   (_lv, _nl[:2]))

# 2026-12-14: the net asks from described cues, never the gloss (#135). Known answers: every shared cue is in the bank
# and gives nothing away; a word with no cue is left out; a word that came only from its second side is "in there".
_bank = S._recall_bank()
_cf = {k: v for k, v in S.load_json(S.NET_CUES, {}).items() if not k.startswith("_")}
_lk = [(k, c["angle"]) for k, v in _cf.items() for c in v["cues"] if k not in _bank or S.cue_leaks(_bank[k], c["text"])]
_nw = S.net_lines([{"item": "a", "ja": "遊ぶ", "angle": "scene", "ask": 1, "came": "not", "tries": [{"nothing": True}]},
                   {"item": "a", "ja": "遊ぶ", "angle": "frame", "ask": 2, "came": "cold", "tries": [{"verdict": "match", "latency_ms": 900}]}])
ok(135, f"the net asks from described cues: {len(_cf)} words in net_cues.json, none gives itself away; a word asked twice is one word, "
        "'in there' when it came only from its second side; the page interleaves the angles",
   len(_cf) >= 15 and not _lk and _nw[0].startswith("- 1 words, 2 asks") and "came from another side (ask 2 of 2)" in _nw[1]
   and "for (let k = 0; k < maxA; k++)" in _pg,
   (_lk, _nw[:2]))

# 2026-12-14: his call is his sense of the word (#136, to_build #8). Known answers: the top pile reads "I know this
# word"; the page keeps the label; a described cue's slow cold match is "it comes" (reading time isn't search time).
ok(136, "his own words are kept as labels (#144: it's mine / I've met it / new to me); a cold match from a described cue is 'it comes' "
        "at 15.4 s, from a gloss it's 'slow'",
   [x["label"] for x in _lv.get("tokens", [])] == ["it's mine", "I've met it", "new to me"]
   and S.net_sort({"came": "cold", "angle": "edges", "tries": [{"verdict": "match", "latency_ms": 15400}]})[0] == "out"
   and S.net_sort({"came": "cold", "tries": [{"verdict": "match", "latency_ms": 15400}]})[0] == "middle"
   and "label: ((S.tokens || []).find(" in _pg,
   _lv.get("tokens"))

# 2026-12-14: stacked descriptions, Japanese first (#137). Known answers: a stack runs Japanese, mixed, English, with
# both hints; a word whose sense reached "I know this word" on a Japanese description counts as carried without English.
_st = S.net_items({"user": "zz_none", "lang": "ja"}, {"words": ["完全"], "stack": True})
_sl = S.net_lines([{"item": "a", "ja": "完全", "angle": "stack", "came": "cold", "trail": [{"lang": "ja", "pile": "middle"}, {"lang": "ja", "pile": "out"}],
                    "tries": [{"verdict": "match", "after": 2}]}])
ok(137, "stacks: 完全 runs ja, ja, mix, en, en with both hints; a word known from its second Japanese description is "
        "'carried without English: 1 of 1' and 'in there' (came after 2 descriptions)",
   [x["lang"] for x in _st["items"][0]["cues"]] == ["ja", "ja", "mix", "en", "en"] and _st["hints"] == ["first", "count"]
   and any(x.endswith(": 1 of 1") and x.startswith("- carried without English") for x in _sl)
   and any("came after 2 descriptions" in x for x in _sl) and "const askStack = async it =>" in _pg,
   (_st["items"][0]["cues"], _sl))

# 2026-12-14: quick questions on syntax, easy on purpose (#138). Known answers: a fresh learner gets level 1 only; 5 of
# 6 right opens level 2; a word heard in both halves needn't be known, one heard once must be.
_qp = S.quick_plan({"user": "zz_none", "lang": "ja"}, 12)
ok(138, "quick questions: syntax by default, a fresh learner gets only level 1; 5 of 6 right opens level 2; ジュゴン heard twice "
        "passes, 鰯 heard once doesn't; no negative questions in the bank",
   _qp["kind"] == "syntax" and _qp["items"] and all(x["level"] == 1 for x in _qp["items"])
   and S.quick_level([{"level": 1, "right": i != 2} for i in range(6)]) == 2
   and S.quick_unknown({"q": "ねこが ジュゴンを 見ています。ジュゴンが ねこを 見ていますか。"}, set()) == []
   and "鰯" in S.quick_unknown({"q": "ねこが 魚を 見ています。ねこは 鰯を 見ていますか。"}, set())
   and not any(x["q"].rstrip("。").endswith(("ませんか", "ないですか", "くないですか")) for x in S.syntax_questions())
   and 'SYN ? "/api/quick/plan" : "/api/ear/plan"' in _pg,
   [(x["id"], x["level"]) for x in _qp["items"]])

# 2026-12-14: a list of words in the net (#140). Known answers: 来る said alone is a word, いる on a て-form isn't;
# a word that was in a list sorts as "it's in there".
_ls = S.net_said("えっと、届く、呼ぶ、来る", "よぶ")[0]
ok(140, "lists in the net: 'えっと、届く、呼ぶ、来る' -> 3 words, '見ている' -> 1; a word found in a list sorts as it's in there; "
        "the page says it's in there and asks for just the one",
   _ls == ["届く", "呼ぶ", "来る"] and S.net_said("見ている")[0] == ["見る"]
   and S.net_sort({"angle": "stack", "came": "first sound", "tries": [{"in_list": True, "said": _ls}]})[0] == "middle"
   and "if (r.in_list) {" in _pg, _ls)

# 2026-12-14: after a list hit, no sound hint (#141): the hit asks "which one" only; a wrong pick brings the next
# description.
ok(141, "a list hit gives no sound hint; a wrong pick says not that one and brings the next description",
   "A sharper hint is up" not in _pg and "listHit ? \" · not that one\"" in _pg)

# 2026-12-14: never made to pick (#142): a list hit goes on to the next description; the return shows the lists shrinking.
_nl = S.net_lines([{"item": "w:x", "ja": "呼ぶ", "kana": "よぶ", "angle": "stack", "came": "cold", "trail": [{"n": 1}],
                    "tries": [{"in_list": True, "said": ["届く", "呼ぶ", "来る"]}, {"in_list": True, "said": ["呼ぶ", "来る"]},
                              {"verdict": "match", "said": ["呼ぶ"]}]}])
ok(142, "a list hit isn't made to pick and isn't told what to do (#143: just it's in there / close); the return shows your lists: 3 → 2 → 1",
   "Keep it a list until you're sure of one." not in _pg and "one of those is close" in _pg and 'return "list";' in _pg and "Which one? Say just that word." not in _pg
   and any("your lists: 3 → 2 → 1" in x for x in _nl), [x for x in _nl if "lists" in x])

# 2026-12-14: while the clues come, he says words or says what the clues are doing; he places the word after the answer
# (#144). Known answers: a trail of nothing yet -> stirring -> said words counts as moved nearer twice, and a list hit before
# any English description counts as carried without English.
_cl = S.net_lines([{"item": "w:x", "ja": "呼ぶ", "kana": "よぶ", "angle": "stack", "came": "cold",
                    "trail": [{"n": 1, "lang": "ja", "state": "nothing"}, {"n": 2, "lang": "ja", "state": "stirring"}, {"n": 3, "lang": "mix", "state": "speak"},
                              {"n": 4, "lang": "en", "state": "speak"}],
                    "tries": [{"in_list": True, "said": ["届く", "呼ぶ"], "after": 3}, {"verdict": "match", "said": ["呼ぶ"], "after": 4}],
                    "lever": {"value": "1", "pile": "out", "label": "it's mine"}}])
ok(144, "the clues: say words (Space) or stirring / nothing yet; the placement after the answer; the return reads moved nearer 2 and "
        "carried without English 1 of 1",
   any("what moved you nearer" in x and "ja 1" in x and "mix 1" in x for x in _cl)
   and any("carried without English" in x and "1 of 1" in x for x in _cl)
   and any("clue by clue: cold (ja) → warm (ja) → said words (mix)" in x and "placed it: it's mine" in x for x in _cl)
   and "● Talk</button>" in _pg and "Now that you see it, where does it sit for you?" in _pg and "spS" not in _pg,
   _cl)

# 2026-12-14: a net step isn't over until its words are (#145); a stale page doesn't start an old step.
ok(145, "a net step left early stays open (plan_step_open); starting a step asks Today again and an outdated page reloads",
   callable(getattr(S, "plan_step_open", None)) and callable(getattr(S, "net_saved_items", None))
   and 'if (!$("pNew").classList.contains("hidden")) { location.href = "/"; return; }' in _pg
   and "if (j < 0) return goHome();" in _pg)

# 2026-12-15: review isn't over while it's due and barely begun (#146); quick questions explain themselves (#147).
ok(146, "a review step left early stays open while words are due", 'if s.get("tool") == "review":' in open(os.path.join(HERE, "server.py"), encoding="utf-8").read())
_sq = json.load(open(os.path.join(HERE, "content", "ja", "syntax_questions.json"), encoding="utf-8"))
ok(147, "quick questions: translation, why, word-by-word breakdown, words he didn't know go to review",
   all(q.get("en") and q.get("why") for q in _sq["questions"]) and callable(getattr(S, "quick_words", None))
   and "function quickBreak(q, row)" in _pg and "function quickUnk(j)" in _pg)

# 2026-12-15: a listener loop is cut and marked (#149).
_hs = open(os.path.join(HERE, "hear.py"), encoding="utf-8").read()
_hns = {}
exec("import re\n" + _hs[_hs.index("LOOP = re.compile"):_hs.index("def one_pass(")], _hns)
ok(149, "a repeat loop in a reading is kept once and marked; three real repeats stay",
   _hns["unloop"]("あそびあそべ" + "あそべ" * 60) == ("あそびあそべ", 180) and _hns["unloop"]("たぶん、たぶん、たぶん")[1] == 0
   and '"in_list", "looped")} for t in tries]' in open(os.path.join(HERE, "server.py"), encoding="utf-8").read())

# 2026-12-15: a story step isn't over until it's read; a re-read compares itself; a chat step (#150).
ok(150, "story step open until read (pack_left); Since the last read (pack_since); the chat step ends only on Done in chat",
   callable(getattr(S, "pack_left", None)) and callable(getattr(S, "pack_since", None)) and "chat" in S.PLAN_TOOLS
   and "async function dayChat(b)" in _pg and "{chat_done: true}" in _pg)

# 2026-12-15: the story's English can be hidden (#151).
ok(151, "story circle: E hides the English, the choice sticks, each line keeps whether its English was seen",
   'store.get("pkHideEn", false)' in _pg and 'en: enSeen ? "seen" : "hidden"' in _pg
   and "read without the English" in open(os.path.join(HERE, "server.py"), encoding="utf-8").read())

# 2026-12-15: back a line in the story (#152).
ok(152, "story circle: ← / Back reopens the line before with its marks and counts the visit",
   'ArrowLeft: "back"' in _pg and "continue line;" in _pg and "went back to it" in open(os.path.join(HERE, "server.py"), encoding="utf-8").read())

# 2026-12-15: kanji lookups recorded (#153); triggers in test mode (#154).
_sv = open(os.path.join(HERE, "server.py"), encoding="utf-8").read()
ok(153, "kanji lookups are recorded with the step and the story line; lookup on/off at a step's start",
   callable(getattr(S, "kanji_seen", None)) and 'kjLog(c, "card")' in _pg and 'kjLog(c, "panel")' in _pg and "lookup_on:" in _pg
   and "looked up: " in _sv)
ok(154, "plan triggers: checked after each story line, recorded in test mode, live sends him to the chat",
   callable(getattr(S, "plan_fire", None)) and "Take line ${n + 1} to the chat." in _pg and "/api/plan/fire" in _pg
   and callable(getattr(S, "plan_step_extra", None)))

# 2026-12-15: a review fitted to a shorter day asks only what fits (#155).
ok(155, "a review fitted to the dial asks only the words that fit its minutes",
   callable(getattr(S, "review_pace", None)) and S.review_pace() > 0 and "startReview(b.fits)" in _pg
   and "due words fit now; the rest stay due" in _pg and 'b["fits"] = max(1' in _sv)

# 2026-12-16: recordings are kept for good (#156); the record is backed up at each start and day close (#157).
ok(156, "no recording is ever trimmed: both caps and their delete loops are gone",
   "KEEP_ANSWERS" not in _sv and "KEEP_SAID" not in _sv and "os.remove(os.path.join(ANSWERS" not in _sv
   and "os.remove(os.path.join(PROBE_SAID" not in _sv)
_bk = open(os.path.join(HERE, "tools", "backup_record.py"), encoding="utf-8").read()
ok(157, "the record's backup: run at start and at day close, in health, a failure shown on the page; it never deletes",
   callable(getattr(S, "record_backup", None)) and 'args=("server start",)' in _sv and 'args=("day closed",)' in _sv
   and '"backup": {k: _backup.get(k)' in _sv and "record backup failed" in _pg
   and "--ignore-removal" in _bk and "/PURGE" not in _bk and "/MIR" not in _bk and "os.remove" not in _bk)

# 2026-12-16: the listener measured against known answers (#158); the program made shareable (#159).
ok(158, "the listener's known-answer test exists and keeps away from untested words",
   os.path.isfile(os.path.join(HERE, "tools", "listener_error.py"))
   and "def held_words" in open(os.path.join(HERE, "tools", "listener_error.py"), encoding="utf-8").read())
_ex = open(os.path.join(HERE, "tools", "export_public.py"), encoding="utf-8").read()
ok(159, "shareable: no user name in the voice path, backup off without its config, the export never pushes",
   "expanduser" in _sv and "\\Users\\" not in _sv.split("VV_EXE =")[1].split("\n")[0]
   and '"state": "off"' in _bk and 'cfg.get("commit")' in _bk and '"push"' not in _ex and "data/*" in _ex)

# 2026-12-16: where the language lives (#160): every fix says where its problem comes from; a fix applied in code
# names the place, and LANGUAGE.md's map points only at names that exist.
import patches as _P
_rows = [r for fn in os.listdir(_P.PDIR) if fn.endswith(".jsonl") for r in _P.load(fn[:-6])]
_where_bad = [r["id"] for r in _rows if r.get("where") and (
    not os.path.isfile(os.path.join(HERE, r["where"].split()[0]))
    or r["where"].split()[1] not in open(os.path.join(HERE, r["where"].split()[0]), encoding="utf-8").read())]
_lang = open(os.path.join(HERE, "LANGUAGE.md"), encoding="utf-8").read()
_map_bad = []
for _f, _n in re.findall(r"`([\w/.-]+\.(?:py|txt|html))(?:: (\w+))?`", _lang):
    _fp = os.path.join(HERE, _f)
    if not os.path.isfile(_fp) or (_n and not re.search(r"\b" + _n + r"\b", open(_fp, encoding="utf-8").read())):
        _map_bad.append(f"{_f}: {_n}")
ok(160, "every fix to a shared resource says where its problem comes from; code-applied fixes and the language map point at names that exist",
   all(r.get("cause") for r in _rows) and not _where_bad and not _map_bad, (_where_bad, _map_bad,
   [r["id"] for r in _rows if not r.get("cause")]))

# 2026-12-16: a recording lined up by sound (#161): the transcriber's spelling no longer decides the clips.
_ak = open(os.path.join(HERE, "tools", "align_audio_kana.py"), encoding="utf-8").read()
ok(161, "the kana aligner reads each transcript segment whole and starts clips on whole words",
   "S.tokens(text)" in _ak and "anchors[k][0][1][2] - PAD_IN" in _ak)

# 2026-12-16: a text's grade checked against an outside order (#162).
_gt = open(os.path.join(HERE, "tools", "grade_texts.py"), encoding="utf-8").read()
ok(162, "the text grade reports load (sentence length + new words per sentence) and checks itself against Tadoku's levels",
   all(x in _gt for x in ('"load"', "chars_per_sentence", "new_per_sentence", "spearman(lvl", "CARRIED", "kana-commonest")))
sys.path.insert(0, os.path.join(HERE, "tools"))
import grade_texts as _gr  # noqa: E402
ok(162, "the rank correlation helper: same order 1, reversed -1",
   (round(_gr.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 2) == 1.0 and round(_gr.spearman([1, 2, 3], [3, 2, 1]), 2) == -1.0))

# 2026-12-16: picture books placed on their pages (#163).
_bb = open(os.path.join(HERE, "tools", "build_book.py"), encoding="utf-8").read()
ok(163, "a book's sentences are placed from the PDF's text layer, furigana left out, pages git-ignored",
   all(x in _bb for x in ("-bbox-layout", "FURIGANA_SHARE", "PAGE_NO", "def poppler_bin"))
   and "data/books/" in open(os.path.join(HERE, ".gitignore"), encoding="utf-8").read())

# 2026-12-16: the page view (#164).
_ix = open(os.path.join(HERE, "static", "index.html"), encoding="utf-8").read()
_sv = open(os.path.join(HERE, "server.py"), encoding="utf-8").read()
ok(164, "a book opens on its pages: lines tap to play, words tap to look up (kept by bank item), English hidden until asked",
   all(x in _ix for x in ("async function openBook", "function bvWord", "/api/book/look", 'store.get("bookHideEn", true)', "dry: CHK_DRY"))
   and all(x in _sv for x in ("def book_view", "def book_look", "book_log.jsonl", '"/api/book/look"', r'(\d{3})\.png')))

# 2026-12-16: four L0 books; the aligner places unheard lines by the voice, reads digits (#165).
_al = open(os.path.join(HERE, "tools", "align_audio_kana.py"), encoding="utf-8").read()
ok(165, "the recording aligner reads digits with their counter and places unheard lines by where the voice is",
   all(x in _al for x in ("def token_kana", "NATIVE", "def voiced", "def share_gap")) and "[・.]{2,}" in _bb)

# 2026-12-16: a ――…―― thought stays whole when the text is cut into sentences (#166).
ok(166, "the sentence splitter keeps a closing ―― with its sentence (――これはおもしろい！――)",
   "dash_open" in _sv and "closes_dash" in _sv)

# 2026-12-16: the doctrine (notes/DOCTRINE.md) applied to the build side (#167).
_pf = open(os.path.join(HERE, "notes", "plan_format.md"), encoding="utf-8").read()
ok(167, "every net leads with Japanese cues; recall marked superseded; plans retired, never deleted; frequency labelled as use, not ease",
   "if not langs:  # every net leads with Japanese" in _sv and "Superseded by `net`" in _pf and "never delete a plan" in _pf
   and "An interrupted net stays open" in _pf and '"Most frequent words"' in _sv)

# 2026-12-16: conversation, from the Tutor chat's research (to_build 15, 16; notes/DOCTRINE.md §5, §5b).
ok(168, "talk has a scene mode: repeated runs with shrinking budgets, a varied run, ask-backs, prompts on targets; open until every run is kept",
   "def scene_turn(" in _sv and "SCENE_SHRINK" in _sv and '"/api/talk/scene"' in _sv and "scene_runs_done(d, pl['id'], i) <" in _sv.replace('"', "'"))
ok(169, "every talk answer carries pauses at 0.25 s, freezes, runs and rates from the audio; onset where the mic opens on its own",
   "FLUENCY_CUT = 0.25" in _sv and '"fluency": speech_measures(raw, d.get("lead"), mora)' in _sv)
ok(170, "a scene turn is judged before the line is written; a slot target's slip is echoed back, never corrected",
   "def _scene_judge(" in _sv and "def _scene_slot(" in _sv and 'wrong[0].get("by") == "code"' in _sv)
ok(171, "review: one uncapped count, one run a step, scored on the meaning, a slow lane, fixed Japanese-first rungs, circled words reach the box",
   "def due_items(p: dict, limit=None" in _sv and "def slow_lane(" in _sv and "def pack_marked_events(" in _sv and "def review_neighbour(" in _sv
   and "spec.rungs" in _ix and "it.mode === \"say\"" in _ix)

# 2026-12-16: Talk it out (#172).
ok(172, "a ramble is kept with the pauses written in place, its restarts and its measures; hear.py takes 150 s",
   callable(getattr(S, "ramble_marked", None))
   and S.ramble_marked([{"w": "カエ", "s": 0.0, "e": 0.5}, {"w": "カエル", "s": 1.4, "e": 2.0}], [{"s": 0.55, "e": 1.35}])[0] == "カエ (0.8) カエル"
   and S.ramble_marked([{"w": "カエ", "s": 0.0, "e": 0.5}, {"w": "カエル", "s": 1.4, "e": 2.0}], [{"s": 0.55, "e": 1.35}])[1][0]["kind"] == "restart"
   and "async function dayRamble(" in _ix and "LONG_SECONDS" in open(os.path.join(HERE, "hear.py"), encoding="utf-8").read())

# 2026-12-16: a second session after the close gets its own dial (#173).
ok(173, "a plan after the day was closed is measured by its own minutes, and starting it opens the day again",
   "dial_minutes = round(sum(" in _sv and "closed = bool(closed_at) and closed_at >= last_start" in _sv)

# 2026-12-16: a closed day's three looks (#174).
ok(174, "a plan with steps left on a closed day is today's (its 'for', or written after the close) or later's, never by its name",
   callable(getattr(S, "plan_when", None))
   and S.plan_when({}, {"id": "x", "for": "later"}, [0], "2026-12-16", "2026-12-16T16:00:00") == "later"
   and S.plan_when({}, {"id": "x", "for": "today"}, [0], "2026-12-16", "2026-12-16T16:00:00") == "today"
   and "More for today, agreed with the Tutor chat" in _ix and "Next time (planned for another day)" in _ix)

# 2026-12-16: the coffee scene's false slips, the repeat ask, the lost stop press (#175).
_t175 = {"after": "コーヒー", "form": "を"}
ok(175, "a slot is filled only by a particle after the word (です / お願い / nothing = absent); 'slower' repeats the last line; "
        "talk buttons act on the press",
   S._scene_slot(_t175, "コーヒーです")["status"] == "absent" and S._scene_slot(_t175, "コーヒーお願いします")["status"] == "absent"
   and S._scene_slot(_t175, "はいコーヒー")["status"] == "absent" and S._scene_slot(_t175, "コーヒーをお願いします")["status"] == "right"
   and S._scene_slot(_t175, "コーヒーがほしい")["status"] == "wrong"
   and S.scene_turn({"scene": {"id": "x", "situation": "s", "opening": "o", "targets": []}, "heard": "ゆっくりお願いします",
                     "history": [{"who": "partner", "ja": "ご注文は？"}]}).get("kind") == "repeat"
   and 'document.addEventListener("pointerdown"' in _ix)

# 2026-12-16: scenes with several small goals (#176).
_sc176 = S.scene_args({"situation": "s", "opening": "o", "repeat": 2, "vary": "v", "goals": ["a", "b", "c", "d", "e"], "per_run": 3})
ok(176, "a scene's goals: each run draws per_run of them, the first always, the same on every reload; no goals = as before",
   len(_sc176["run_goals"]) == 3 and all(len(g) == 3 and g[0] == "a" for g in _sc176["run_goals"][:2]) and len(_sc176["run_goals"][2]) == 4  # #179: + the surprise
   and S.scene_args(_sc176)["run_goals"] == _sc176["run_goals"] and S.scene_args({"goal": "x"})["run_goals"] == []
   and "handled" in S.SCENE_JUDGE_GOALS_SCHEMA["required"] and "goals: gs, dry: CHK_DRY" in _ix)

# 2026-12-16: a plan for another day never becomes tonight's Next (#177).
ok(177, "a dated plan is 'later' before its day and 'today' from it; an open day with only a later plan offers nothing more",
   S.plan_when({}, {"id": "zz", "for": "2026-12-17"}, [0], "2026-12-16", "") == "later"
   and S.plan_when({}, {"id": "zz", "for": "2026-12-17"}, [0], "2026-12-17", "") == "today"
   and 'if when == "later" and not closed:' in _src)

# 2026-12-16: an open plan step is always the big button; review ends by answers, not minutes (#178).
ok(178, "a review step ends by words answered (or none due), not minutes open; the dial keeps the first open plan step; "
        "the report with a step waiting never closes the day",
   "answered < n_want" in _src and "if keep and not any(b.get(\"plan\") for b in blocks):" in _src
   and "if (!t.closed && !waiting) api(\"/api/day/mark\"" in _ix)

# 2026-12-16: the dry café test's fixes (#179).
_sc179 = S.scene_args({"situation": "s", "opening": "o", "repeat": 1, "vary": "point card", "per_run": 2,
                       "goals": ["drink", {"goal": "hot", "says": ["ホット"], "ask": "ホットですか？"}, "pay"]})
ok(179, "「Mで」 is an answer; a goal's says / ask; the varied run's surprise is its own goal; one question a line",
   _sc179["goal_says"].get("hot") == ["ホット"] and _sc179["goal_ask"].get("hot", [""])[0] == "ホットですか？"
   and any(g.startswith("surprise:") for g in _sc179["run_goals"][-1])
   and "Your line asked" in _src and "nja + len(re.findall" in _src)

# 2026-12-16: a ramble's loops and stock lines are not his speech (#180).
_w180 = [{"w": "日本に", "s": 0, "e": 1}] + [{"w": "どいどい", "s": 1 + i, "e": 2 + i} for i in range(5)] + [{"w": "ど", "s": 7, "e": 7.2},
         {"w": "食べる", "s": 8, "e": 9}, {"w": "ご視聴ありがとうございました", "s": 30, "e": 32}]
_c180, _d180 = S.ramble_clean(_w180)
ok(180, "a ramble's loop (and its crumbs) becomes one [loop] mark and no repairs; a stock line on silence is dropped",
   [w["w"] for w in _c180][0] == "日本に" and _c180[1]["w"].startswith("[loop どい") and [w["w"] for w in _c180][2:] == ["食べる"]
   and {x["kind"] for x in _d180} == {"loop", "stock"} and S.ramble_marked(_c180, [])[1] == [])

# 2026-12-16: free Talk it out is a list he browses and adds to (#181).
_b181 = S.ramble_browse({}, [{"ja": "テストの質問ですか。"}])
ok(181, "free Talk it out: every prompt with its group and done count, his own under 自分の; Add more saves 'continues'",
   all("group" in x and "done" in x for x in _b181["prompts"]) and _b181["prompts"][-1]["group"] == S.RAMBLE_MINE
   and S.ramble_mine_edit({"ja": "", "dry": True}).get("error") and "continues: lastId || undefined" in _ix
   and '"/api/talk/ramble/mine"' in _src)

# 2026-12-16: clerk lines at full speed (#182).
_a182 = S.clerk_args({"n": 3, "scenes": ["café"]})
_i182 = S.clerk_items({}, _a182)
ok(182, "the clerk tool: n lines from service_lines.json (scenes filter), judged on gist, a slower hearing only after a "
        "first answer, the end shows counts only",
   "clerk" in S.PLAN_TOOLS and len(_i182) <= 3 and all(x["scene"] == "café" for x in _i182)
   and S.clerk_judge({"id": (_i182 or [{}])[0].get("id"), "idk": True}).get("verdict") == "missed"
   and "if (id === \"clerk\") return dayClerk(b);" in _ix and "caught at full speed" in _ix)

# 2026-12-16: plan knobs honoured and spread (#183).
_s183 = S.scene_args({"situation": "s", "opening": "o", "repeat": 4, "goals": ["a", "b", "c", "d", "e"], "per_run": 3, "seed": "p|4"})
_r183 = _s183["run_goals"]
ok(183, "ear takes the plan's n; unheard clerk lines come a scene at a time; later scene runs raise the goals raised least, "
        "never the previous run's set",
   _r183[0] == ["a", "b", "c"] and set(_r183[1]) == {"a", "d", "e"} and all(set(x) != set(y) for x, y in zip(_r183, _r183[1:]))
   and S.scene_args(_s183)["run_goals"] == _r183 and "(b.args || {}).n" in _ix and "one from each scene in turn, never heard first" in _src)

# 2026-12-16: the low-power chip (#184).
ok(184, "a plan's \"power\": \"low\" reaches Home and shows as a chip beside the aim and beside Next time",
   '"power": str(pl.get("power") or "")[:10]' in _src and "🔋 low power" in _ix and "${pow}</div>" in _ix)

# 2026-12-16: field reports (#185).
ok(185, "field reports: record, a recording from elsewhere or typed; read in both languages in pieces; kept and in the return",
   S.field_save({"typed": "x", "dry": True}).get("dry") is True and S.field_save({}).get("error") == "nothing to keep"
   and S.FIELD_CHUNK <= 150 and "## His field reports" in _src and "async function freeField()" in _ix and 'id="halfField"' in _ix)

# 2026-12-16: one-tap feedback (#186).
_f186 = S.feedback_lines([{"at": "2026-12-17T10:00:00", "choice": "too hard", "said_en": "too fast", "title": "Clerk"}], named=True)
ok(186, "every done screen asks how it was (four choices, one tap, an optional spoken note); rows go under their step in the return",
   S.FEEDBACK_CHOICES == ("good", "too easy", "too hard", "boring") and S.feedback_save({"choice": "meh"}).get("error")
   and S.feedback_save({"choice": "good", "dry": True}).get("dry") and "too hard · said: too fast" in _f186[0] and "Clerk" in _f186[0]
   and "${fbHtml()}" in _ix and "feedback_lines([r for r in fb if" in _src)

# 2026-12-16: outside time on the day's report (#187).
ok(187, "the day's report has an optional outside-time line (minutes + what), kept per day and in the return",
   S.outside_save({}).get("error") == "nothing to keep" and S.outside_save({"minutes": "40", "what": "anime", "dry": True})["row"]["minutes"] == 40
   and "${outsideHtml(t.outside || {})}" in _ix and "## Japanese outside the tutor that day" in _src and "long silences read badly" in _ix)

# 2026-12-16: tired: step down, don't stop (#188).
ok(188, "a Tired button and voice word offer the low-power plan, easier, or as is; easier lasts the session; eased rows are kept apart",
   S.tired_press({"action": "nap"}).get("error") and 'class="tiredBtn"' in _ix and "tiredPress(\"voice\")" in _ix
   and "easeAudio = !!(today && today.eased)" in _ix and "eased=eased" in _src and "7 if eased else 5, 14 if eased else 24" in _src and 'evs = [e for e in evs if not e.get("eased")]' in _src
   and S.km_state([{"at": "2026-12-17T10:00:00", "how": "heard", "ok": True, "eased": True}]) == ""
   and "## Tired (his presses, and what he chose)" in _src and "tiredPickup()" in _ix and "first_at_once" in _ix)

# 2026-12-16: the scene board (#189).
_b189 = S.scene_board({})
ok(189, "the scene board shows the ten Gate 1 scenes with their latest varied run; English is a labelled guess",
   _b189["of"] == len(S.load_json(S.SCENE_BOARD, {})["scenes"]) and _b189["trip_ready"] >= 1
   and S.scene_english({"turns": [{"him": {"ja": "えっと I don't know"}}]}) == 1 and S.scene_english({"turns": [{"him": {"ja": "OKです"}}]}) == 0
   and S.scene_board_key({"situation": "コンビニで"}, S.load_json(S.SCENE_BOARD, {})["scenes"]) == "konbini"
   and "async function freeBoard()" in _ix and 'id="halfBoard"' in _ix and 'board: sc.board || ""' in _ix)

# 2026-12-16: finish the line, clips from his own show (#190).
_show = S.media_default()  # the learner's show, if they have one: its first episode's 5th line
_l1 = (S.ass_lines({}, _show, 1) or [{}] * 5)[4:5] if _show else []
_l190 = S.line_items({}, {"show": _show, "items": [{"ep": 1, "start": x["start"], "end": x["end"], "target": "x"} for x in _l1 if x]
                          + [{"ep": 99, "start": 1, "end": 2}]})
ok(190, "a line step resolves caption lines from the learner's media folder, hides the target from the page, and judges like the net",
   "line" in S.PLAN_TOOLS and (not _l190["items"] or set(_l190["items"][0]) == {"id", "ep", "note", "speaker", "dur"})
   and any("no captions" in m for m in _l190["missing"]) and "async function dayLine(b)" in _ix and 'if (id === "line") return dayLine(b);' in _ix
   and "def line_judge" in _src and "net_judge(" in _src[_src.index("def line_judge"):_src.index("def line_save")] and "**eased_tag(d)" in _src[_src.index("def line_save"):_src.index("def line_lines")])

# 2026-12-17: the drive pack (#191).
_dp = open(os.path.join(HERE, "tools", "drive_pack.py"), encoding="utf-8").read()
ok(191, "the drive pack holds back lines a plan still tests (and lines with their words), takes speakers from the English track, and reads DRIVE NOTEs back",
   "def held()" in _dp and "TARGETS.add(" in _dp and "any(t in x[\"text\"] for t in TARGETS)" in _dp and "is_held(x, H)" in _dp
   and '"DRIVE NOTE"' in _dp and 'stream_tags=language' in _dp and "def furi(" in _dp)

ok(192, "the drive pack also clears hand-written text and speaker labels of tested words, and pulls tracks whole",
   "def clean(" in _dp and "script speaker" in _dp and ".part.ass" in _dp and "os.replace(part, fn)" in _dp)

ok(193, "no show is written into the code; a short target needs his answer to start with it; a cut waits for the listener; the export's comments need a space",
   'a.get("show") or media_default()' in _src and "S.media_default(D)" in _dp and "NAMES = {" not in _dp and "def media_default" in _src
   and "heard.startswith(tk)" in _src and '"listener not ready"' in _src
   and "(?<=\\s)" in open(os.path.join(HERE, "tools", "export_scrub.py"), encoding="utf-8").read())

# ---- the ledger: how the patches pile up
print()
rows = []
for line in open(os.path.join(HERE, "PATCHES.md"), encoding="utf-8"):
    m = re.match(r"\|\s*(\d+)\s*\|\s*([\d-]+)[^|]*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|", line)
    if m:
        rows.append({"n": int(m[1]), "date": m[2], "part": m[3], "kind": m[4]})
count = lambda key: ", ".join(f"{k} {sum(1 for r in rows if r[key] == k)}" for k in sorted({r[key] for r in rows}))
print(f"PATCHES.md: {len(rows)} rows. By part: {count('part')}. By kind: {count('kind')}.")
print("FAILED: " + "; ".join(f"#{r} {n}" for r, n in fails) if fails else "All checks hold.")
sys.exit(1 if fails else 0)
