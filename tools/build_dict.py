r"""Builds data\dict\jmdict.sqlite from data\dict\src\JMdict_e.gz (JMdict, English glosses only).

JMdict is by the Electronic Dictionary Research and Development Group (EDRDG), used under its licence
(CC BY-SA 4.0): https://www.edrdg.org/edrdg/licence.html . Downloaded 2026-12-07 from
http://ftp.edrdg.org/pub/Nihongo/JMdict_e.gz (10,636,136 bytes; the https address has a certificate for another name).

  & "C:\Python314\python.exe" -I tools\build_dict.py
"""
import gzip, json, os, sqlite3, sys, time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(HERE, "data", "dict", "src", "JMdict_e.gz")
OUT = os.path.join(HERE, "data", "dict", "jmdict.sqlite")


def main():
    t0 = time.time()
    tmp = OUT + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    db = sqlite3.connect(tmp)
    db.executescript("""
      CREATE TABLE entry (id INTEGER PRIMARY KEY, kanji TEXT, kana TEXT, senses TEXT, common INTEGER);
      CREATE TABLE form (form TEXT, id INTEGER, kind TEXT, common INTEGER);
    """)
    n = 0
    with gzip.open(SRC, "rb") as f:
        for ev, el in ET.iterparse(f, events=("end",)):
            if el.tag != "entry":
                continue
            eid = int(el.findtext("ent_seq"))
            kanji = [(k.findtext("keb"), bool(k.findall("ke_pri"))) for k in el.findall("k_ele")]
            kana = [(r.findtext("reb"), bool(r.findall("re_pri"))) for r in el.findall("r_ele")]
            senses, pos = [], []
            for s in el.findall("sense"):
                pos = [p.text for p in s.findall("pos")] or pos  # a sense without pos keeps the one before
                senses.append({"pos": pos, "gloss": [g.text for g in s.findall("gloss") if g.text],
                               "info": [i.text for i in s.findall("s_inf") if i.text],
                               "misc": [m.text for m in s.findall("misc") if m.text],
                               "field": [m.text for m in s.findall("field") if m.text]})
            common = int(any(c for _, c in kanji + kana))
            db.execute("INSERT INTO entry VALUES (?,?,?,?,?)", (eid, json.dumps([k for k, _ in kanji], ensure_ascii=False),
                                                               json.dumps([k for k, _ in kana], ensure_ascii=False),
                                                               json.dumps(senses, ensure_ascii=False), common))
            for k, c in kanji:
                db.execute("INSERT INTO form VALUES (?,?,?,?)", (k, eid, "kanji", int(c)))
            for k, c in kana:
                db.execute("INSERT INTO form VALUES (?,?,?,?)", (k, eid, "kana", int(c)))
            n += 1
            el.clear()
    db.execute("CREATE INDEX form_i ON form(form)")
    db.commit(); db.close()
    os.replace(tmp, OUT)
    print(f"{n} entries -> {OUT} ({os.path.getsize(OUT) // 1_000_000} MB) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
