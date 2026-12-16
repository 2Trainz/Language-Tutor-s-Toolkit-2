"""Build data/dict/kanji.sqlite for the kanji panel (PATCHES #84).

Sources, downloaded 2026-12-10 into data/dict/src/:
  kanjidic2/kanjidic2.xml.gz  KANJIDIC2, EDRDG, CC BY-SA 4.0   http://ftp.edrdg.org/pub/Nihongo/kanjidic2.xml.gz  (1,488,572 bytes)
  kanjivg/kanjivg.xml.gz      KanjiVG r20260714, Ulrich Apel, CC BY-SA 3.0
                              https://github.com/KanjiVG/kanjivg/releases/download/r20260714/kanjivg-20260714.xml.gz  (3,608,635 bytes)
  examples/examples.utf.gz    Tanaka Corpus / Tatoeba, CC BY 2.0 FR   http://ftp.edrdg.org/pub/Nihongo/examples.utf.gz  (9,710,712 bytes)

Run:  ..\\manga-japanese\\pc-helper\\.venv\\Scripts\\python.exe -I -X utf8 tools\\build_kanji.py
"""
import gzip, json, os, re, sqlite3, sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(HERE, "data", "dict", "src")
OUT = os.path.join(HERE, "data", "dict", "kanji.sqlite")
KVG = "{http://kanjivg.tagaini.net}"
KANJI = re.compile(r"[一-鿿々]")


def kanjidic():
    root = ET.parse(gzip.open(os.path.join(SRC, "kanjidic2", "kanjidic2.xml.gz"))).getroot()
    for ch in root.iter("character"):
        lit = ch.findtext("literal")
        misc = ch.find("misc")
        on, kun, mean = [], [], []
        for g in ch.iter("rmgroup"):
            for r in g.findall("reading"):
                if r.get("r_type") == "ja_on":
                    on.append(r.text)
                elif r.get("r_type") == "ja_kun":
                    kun.append(r.text)
            mean += [m.text for m in g.findall("meaning") if not m.get("m_lang")]
        num = lambda tag: int(misc.findtext(tag)) if misc.findtext(tag) else None
        yield lit, {"grade": num("grade"), "strokes": num("stroke_count"), "freq": num("freq"), "jlpt": num("jlpt"),
                    "meanings": mean, "on": on, "kun": kun, "nanori": [n.text for n in ch.iter("nanori")]}


def kanjivg():
    """ch -> (stroke paths in order, component tree). A group marked kvg:phon is the part that gives the sound."""
    root = ET.parse(gzip.open(os.path.join(SRC, "kanjivg", "kanjivg.xml.gz"))).getroot()

    def tree(g, own):
        kids, seen = [], set()
        for c in g.findall("g"):
            el = c.get(KVG + "element")
            sub = tree(c, own)
            if not el or el == own:           # a nameless group, or the character itself wrapped once more
                for k in sub:
                    if k["el"] not in seen:
                        seen.add(k["el"]); kids.append(k)
                continue
            if el in seen:                    # the second part of a split component
                continue
            seen.add(el)
            node = {"el": el}
            if c.get(KVG + "phon"):
                node["phon"] = True
            if c.get(KVG + "radical"):
                node["radical"] = True
            if sub:
                node["kids"] = sub
            kids.append(node)
        return kids

    for k in root.iter("kanji"):
        top = k.find("g")
        if top is None:
            continue
        ch = top.get(KVG + "element") or chr(int(k.get("id").split("_")[-1], 16))
        if len(ch) != 1 or not KANJI.match(ch):
            continue
        yield ch, [p.get("d") for p in k.iter("path")], tree(top, ch)


def examples():
    """(ja, en, headwords): the B line under each sentence lists its words in dictionary form."""
    with gzip.open(os.path.join(SRC, "examples", "examples.utf.gz"), "rt", encoding="utf-8") as f:
        ja = en = None
        for line in f:
            if line.startswith("A: "):
                ja, _, en = line[3:].rstrip("\n").partition("\t")
                en = en.split("#ID=")[0]
            elif line.startswith("B: ") and ja:
                yield ja, en, {re.split(r"[(\[{~]", w)[0] for w in line[3:].split()} - {""}
                ja = None


def main():
    tmp = OUT + ".new"
    if os.path.exists(tmp):
        os.remove(tmp)
    db = sqlite3.connect(tmp)
    db.executescript("""CREATE TABLE kanji (ch TEXT PRIMARY KEY, info TEXT, strokes TEXT, tree TEXT);
                        CREATE TABLE sent (id INTEGER PRIMARY KEY, ja TEXT, en TEXT, n INTEGER);
                        CREATE TABLE sk (ch TEXT, id INTEGER, n INTEGER);
                        CREATE TABLE sw (word TEXT, id INTEGER, n INTEGER);""")
    vg = {ch: (paths, tree) for ch, paths, tree in kanjivg()}
    n = 0
    for ch, info in kanjidic():
        paths, tree = vg.get(ch, ([], []))
        db.execute("INSERT INTO kanji VALUES (?,?,?,?)", (ch, json.dumps(info, ensure_ascii=False), json.dumps(paths), json.dumps(tree, ensure_ascii=False)))
        n += 1
    seen, s = set(), 0
    for ja, en, heads in examples():
        if ja in seen or len(ja) > 40:
            continue
        seen.add(ja); s += 1
        db.execute("INSERT INTO sent VALUES (?,?,?,?)", (s, ja, en, len(ja)))
        db.executemany("INSERT INTO sk VALUES (?,?,?)", [(c, s, len(ja)) for c in set(KANJI.findall(ja))])
        db.executemany("INSERT INTO sw VALUES (?,?,?)", [(w, s, len(ja)) for w in heads])
    db.execute("CREATE INDEX sk_i ON sk(ch, n)")
    db.execute("CREATE INDEX sw_i ON sw(word, n)")
    db.execute("CREATE INDEX sw_id ON sw(id)")  # the knowledge map reads a sentence's words by id (#93)
    db.commit(); db.close()
    os.replace(tmp, OUT)
    print(f"{n} kanji ({len(vg)} with strokes), {s} sentences -> {OUT} ({os.path.getsize(OUT):,} bytes)")


if __name__ == "__main__":
    sys.exit(main())
