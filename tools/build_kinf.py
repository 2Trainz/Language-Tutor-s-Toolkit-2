"""Spelling tags from JMdict, for word_age() in server.py: which written forms JMdict itself marks as outdated (oK),
rarely used (rK), search-only (sK), irregular okurigana (io) or irregular kanji (iK), and the entry's usual spelling.

The main dictionary database (data/dict/jmdict.sqlite) was built without these tags. This reads the same source,
data/dict/src/JMdict_e.gz, and writes data/dict/kinf.json:
    {written form: [{"tags": ["oK"], "now": "言う", "kana": ["いう", "ゆう"]}, ...]}
Only tagged forms are kept. Run:  ..\\manga-japanese\\pc-helper\\.venv\\Scripts\\python.exe -I tools\\build_kinf.py

Why: "this book has some old ass words, and it isn't accurate to treat them like
they are totally normal". A first try took JMdict's first spelling as today's and called 暖かい an old spelling of
温かい: both are current. JMdict's own tags say which spelling is the odd one.
"""
import gzip, json, os, re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(HERE, "data", "dict", "src", "JMdict_e.gz")
OUT = os.path.join(HERE, "data", "dict", "kinf.json")
KEEP = {"oK", "rK", "sK", "io", "iK"}

ENTRY = re.compile(r"<entry>(.*?)</entry>", re.S)
KELE = re.compile(r"<k_ele>(.*?)</k_ele>", re.S)
KEB = re.compile(r"<keb>(.*?)</keb>")
INF = re.compile(r"<ke_inf>&([\w-]+);</ke_inf>")
REB = re.compile(r"<reb>(.*?)</reb>")


def main():
    with gzip.open(SRC, "rt", encoding="utf-8") as f:
        text = f.read()
    out, n_ent = {}, 0
    for m in ENTRY.finditer(text):
        body = m.group(1)
        kel = []
        for k in KELE.finditer(body):
            keb = KEB.search(k.group(1))
            if keb:
                kel.append((keb.group(1), [t for t in INF.findall(k.group(1)) if t in KEEP]))
        if not any(tags for _, tags in kel):
            continue
        n_ent += 1
        now = next((keb for keb, tags in kel if not tags), "")
        kana = REB.findall(body)[:4]
        for keb, tags in kel:
            if tags:
                out.setdefault(keb, []).append({"tags": tags, "now": now, "kana": kana})
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"{len(out)} tagged spellings from {n_ent} entries -> {OUT}")


if __name__ == "__main__":
    main()
