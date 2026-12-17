r"""A picture book's pages, with every sentence of its library text placed on the page it is printed on.

  tools/build_book.py <text id> <book.pdf> [--dpi 110] [--proof]

Writes data/books/<text id>/ (git-ignored: page images are for private study only):
  pages/001.png ...   each page rendered by Poppler's pdftoppm
  book.json           {text, title, pdf, pages: [{n, image, w, h, regions: [{sent, boxes, matched}]}], unplaced}
                      a region is one sentence of the library text; boxes are its printed lines as
                      [x, y, w, h] shares of the page, so they hold at any image size.
--proof also writes proof/NNN.png: each page with its regions outlined and numbered, to check by eye.

How a sentence finds its place: the PDF's own text layer (pdftotext -bbox-layout) gives every printed word and its
box. Furigana are printed smaller than the line they sit on, so on each page only lines at least 70% as tall as the
tallest are read. Page numbers (ー3ー) are dropped. Both texts are put in NFKC (２ -> 2), then lined up character by
character; a sentence goes to the page holding most of its matched characters.
Text drawn into the picture (a thought bubble painted as art) has no text layer, so it is not a region; first run
(2匹のカエル, 2026-12-16): all 20 sentences placed, every outline checked by eye on the proof pages.
A line printed in the book but missing from the library text gets no outline (found 12-16: 羊飼い p6, カラス p3).
Needs Poppler: found by JT_POPPLER_BIN, then on PATH, then where winget puts it.
"""
import argparse, difflib, glob, html, json, os, re, shutil, subprocess, sys, unicodedata

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOOKS = os.path.join(HERE, "data", "books")
PAGE_NO = re.compile(r"^[ー\-－]?\d+[ー\-－]?$")
LINE = re.compile(r'<line xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</line>', re.S)
WORD = re.compile(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>')
FURIGANA_SHARE = 0.7


def poppler_bin():
    if os.environ.get("JT_POPPLER_BIN"):
        return os.environ["JT_POPPLER_BIN"]
    w = shutil.which("pdftoppm")
    if w:
        return os.path.dirname(w)
    hits = glob.glob(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages",
                                  "*Poppler*", "*", "Library", "bin", "pdftoppm.exe"))
    if hits:
        return os.path.dirname(sorted(hits)[-1])
    sys.exit("Poppler not found: install it (winget install oschwartz10612.Poppler) or set JT_POPPLER_BIN")


def norm(s):
    s = re.sub(r"[・.]{2,}", "…", unicodedata.normalize("NFKC", s).replace("…", "..."))  # ・・・ and … are one mark
    return "".join(c for c in s if not c.isspace())


def page_chars(pdf, binp):
    """-> [(page size (w, h), [(char, (x0, y0, x1, y1)), ...]) per page], body text only."""
    out = subprocess.run([os.path.join(binp, "pdftotext"), "-q", "-bbox-layout", pdf, "-"], capture_output=True,
                         check=True).stdout.decode("utf-8")
    pages = []
    for pg in out.split("<page ")[1:]:
        size = tuple(float(x) for x in re.match(r'width="([\d.]+)" height="([\d.]+)"', pg).groups())
        lines = [(tuple(map(float, m[:4])), m[4]) for m in LINE.findall(pg)]
        top = max((b[3] - b[1] for b, _ in lines), default=0)
        chars = []
        for (x0, y0, x1, y1), body in lines:
            words = [(tuple(map(float, w[:4])), norm(html.unescape(w[4]))) for w in WORD.findall(body)]
            text = "".join(t for _, t in words)
            if y1 - y0 < FURIGANA_SHARE * top or not text or PAGE_NO.match(text):
                continue
            for (a, b, c, d), t in words:
                if not t:
                    continue
                vertical = (d - b) > 1.5 * (c - a) and len(t) > 1
                for i, ch in enumerate(t):  # a word's box shared evenly among its characters
                    if vertical:
                        k = (d - b) / len(t)
                        chars.append((ch, (a, b + i * k, c, b + (i + 1) * k)))
                    else:
                        k = (c - a) / len(t)
                        chars.append((ch, (a + i * k, b, a + (i + 1) * k, d)))
        pages.append((size, chars))
    return pages


def place(sentences, pages):
    """-> {sentence index: (page n, [line boxes as shares], matched share)}"""
    stream = [(ch, n, box, size) for n, (size, chars) in enumerate(pages, 1) for ch, box in chars]
    book = "".join(c for c, *_ in stream)
    lib, owner = "", []
    for i, s in enumerate(sentences):
        t = norm(s)
        lib += t
        owner += [i] * len(t)
    sm = difflib.SequenceMatcher(None, lib, book, autojunk=False)
    hit = {}
    for a, b, size in sm.get_matching_blocks():
        if size >= 2:
            for k in range(size):
                hit[a + k] = b + k
    out = {}
    for i, s in enumerate(sentences):
        idx = [hit[j] for j in range(len(lib)) if owner[j] == i and j in hit]
        n_chars = sum(1 for o in owner if o == i)
        if not idx:
            continue
        pages_hit = {}
        for b in idx:
            pages_hit.setdefault(stream[b][1], []).append(b)
        n, mine = max(pages_hit.items(), key=lambda kv: len(kv[1]))
        (pw, ph) = stream[mine[0]][3]
        lines = []  # chars on one printed line share a top edge; one box per line
        for b in mine:
            x0, y0, x1, y1 = stream[b][2]
            if lines and abs(lines[-1][1] - y0) < 2 and x0 >= lines[-1][2] - 2:
                L = lines[-1]
                lines[-1] = [min(L[0], x0), min(L[1], y0), max(L[2], x1), max(L[3], y1)]
            else:
                lines.append([x0, y0, x1, y1])
        if len(lines) > 1:  # a lone character on a line of its own (a 。 borrowed from another line) is not this sentence's
            keep = [L for L in lines if sum(1 for b in mine if abs(stream[b][2][1] - L[1]) < 2 and L[0] - 2 <= stream[b][2][0] <= L[2]) > 1]
            lines = keep or lines
        boxes = [[round(a / pw, 4), round(b / ph, 4), round((c - a) / pw, 4), round((d - b) / ph, 4)] for a, b, c, d in lines]
        out[i] = (n, boxes, round(len(idx) / max(1, n_chars), 2))
    return out


def proof(book, folder):
    from PIL import Image, ImageDraw
    os.makedirs(os.path.join(folder, "proof"), exist_ok=True)
    for p in book["pages"]:
        if not p["regions"]:
            continue
        im = Image.open(os.path.join(folder, p["image"])).convert("RGB")
        dr = ImageDraw.Draw(im)
        for r in p["regions"]:
            for x, y, w, h in r["boxes"]:
                X, Y = x * im.width, y * im.height
                dr.rectangle([X, Y, X + w * im.width, Y + h * im.height], outline=(230, 30, 30), width=2)
            x, y = r["boxes"][0][:2]
            dr.text((x * im.width - 18, y * im.height), str(r["sent"]), fill=(230, 30, 30))
        im.save(os.path.join(folder, "proof", f"{p['n']:03d}.png"))


def build(text_id, pdf, dpi=110, want_proof=False):
    doc = json.load(open(os.path.join(HERE, "data", "texts", text_id + ".json"), encoding="utf-8"))
    sentences = [s["ja"] for s in doc.get("sentences") or []]
    binp = poppler_bin()
    folder = os.path.join(BOOKS, text_id)
    pdir = os.path.join(folder, "pages")
    os.makedirs(pdir, exist_ok=True)
    for f in glob.glob(os.path.join(pdir, "*.png")):
        os.remove(f)
    subprocess.run([os.path.join(binp, "pdftoppm"), "-q", "-png", "-r", str(dpi), pdf, os.path.join(pdir, "p")], check=True)
    rendered = sorted(glob.glob(os.path.join(pdir, "p-*.png")), key=lambda f: int(re.search(r"-(\d+)\.png$", f).group(1)))
    for k, f in enumerate(rendered, 1):
        os.replace(f, os.path.join(pdir, f"{k:03d}.png"))
    pages = page_chars(pdf, binp)
    placed = place(sentences, pages)
    book = {"text": text_id, "title": doc.get("title", ""), "pdf": os.path.basename(pdf), "dpi": dpi,
            "made_by": "tools/build_book.py", "pages": [], "unplaced": [i for i in range(len(sentences)) if i not in placed]}
    for n, (size, _) in enumerate(pages, 1):
        regs = [{"sent": i, "boxes": b, "matched": m} for i, (pn, b, m) in sorted(placed.items()) if pn == n]
        book["pages"].append({"n": n, "image": f"pages/{n:03d}.png", "w": size[0], "h": size[1], "regions": regs})
    with open(os.path.join(folder, "book.json"), "w", encoding="utf-8") as f:
        json.dump(book, f, ensure_ascii=False, indent=1)
    if want_proof:
        proof(book, folder)
    return book, folder


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("text_id")
    ap.add_argument("pdf")
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--proof", action="store_true")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    book, folder = build(a.text_id, a.pdf, a.dpi, a.proof)
    for p in book["pages"]:
        if p["regions"]:
            print(f"page {p['n']:2d}: " + ", ".join(f"{r['sent']}({r['matched']:.0%}, {len(r['boxes'])} line)" for r in p["regions"]))
    print(f"{sum(len(p['regions']) for p in book['pages'])} sentences placed, unplaced {book['unplaced']} -> {folder}")


if __name__ == "__main__":
    main()
