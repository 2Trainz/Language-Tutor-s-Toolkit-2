"""Fixes to shared resources (CORE.md, "Fixing shared resources"): JMdict, the frequency list, the sentence corpus,
the voice. None of them can be fixed at the source, so every fix is data in data/patches/<source>.jsonl, applied only
through this module, with the same notes every time. General: nothing about any learner belongs here.

Two kinds of patch:
  item  one target (an entry, a word, a sentence) and one field: as found in the source -> fixed to
  rule  a class of targets fixed by a named rule in a builder's code; the row says what it does, why, and how many
        targets it touched when written, so a change upstream shows as a change in that count

When a source is rebuilt, every patch is checked against it:
  item: the source still says `as_found` -> applied; it now says `fixed_to` -> upstream fixed it (retire the patch);
        it says something else -> upstream changed it (not applied; someone looks)
  rule: touched about as many targets as when written -> applied; none -> upstream fixed it or the rule broke;
        far more or far fewer -> look
Each build writes data/patches/status/<source>.json; `patches.py report` reads them all.

Run:  python -X utf8 patches.py report   |   python -X utf8 patches.py list [source]
"""
import collections, datetime, hashlib, json, os, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PDIR = os.path.join(ROOT, "data", "patches")
SCHEMA = 1
KINDS = ("item", "rule")
STATUS = ("active", "obsolete", "retired")
CATEGORIES = (
    "wrong reading",          # the reading given is wrong for this word or context
    "display form",           # the form shown isn't the one people write (成る for なる)
    "homograph",              # one spelling, more than one word
    "part of speech",         # the tag misleads (a する noun tagged as a verb)
    "missing entry",          # the source lacks something it should have
    "bad gloss",              # the meaning given is wrong or misleading
    "bad translation",        # a sentence's translation doesn't match it
    "bad sentence",           # a sentence is broken, unnatural or mis-split
    "wrong pitch",            # the voice's pitch accent is wrong
    "frequency artefact",     # the rank misleads (genre skew, split compounds, fragments)
    "tokenizer split",        # the splitter cuts or joins a word wrongly
)
REQUIRED = ("id", "v", "source", "kind", "category", "why", "verify", "status", "found_by", "at", "source_version")


def fingerprint(path):
    """-> {file, sha1 (first 12), size, date}: which copy of a source a patch was written against."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    st = os.stat(path)
    return {"file": os.path.relpath(path, ROOT).replace("\\", "/"), "sha1": h.hexdigest()[:12], "size": st.st_size,
            "date": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")}


def validate(p):
    miss = [k for k in REQUIRED if k not in p]
    if miss:
        raise ValueError(f"patch {p.get('id', '?')}: missing {miss}")
    if p["kind"] not in KINDS or p["status"] not in STATUS or p["category"] not in CATEGORIES:
        raise ValueError(f"patch {p['id']}: kind / status / category not in the fixed lists")
    if p["kind"] == "item" and not all(k in p for k in ("target", "field", "as_found", "fixed_to")):
        raise ValueError(f"patch {p['id']}: an item patch needs target, field, as_found, fixed_to")
    if p["kind"] == "rule" and not all(k in p for k in ("rule", "does", "touches")):
        raise ValueError(f"patch {p['id']}: a rule patch needs rule, does, touches")
    return p


def load(source):
    path = os.path.join(PDIR, f"{source}.jsonl")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        return [validate(json.loads(x)) for x in f if x.strip() and not x.lstrip().startswith("//")]


class Applier:
    """One build's use of one source's patches. A builder asks rule(name) before using a rule and calls item(...) for
    every value a patch may cover; finish() checks each patch against what was seen and writes the status file."""

    def __init__(self, source, source_path):
        self.source, self.fp = source, fingerprint(source_path)
        self.patches = [p for p in load(source) if p["status"] == "active"]
        self.rules = {p["rule"]: p for p in self.patches if p["kind"] == "rule"}
        self.items = collections.defaultdict(list)
        for p in self.patches:
            if p["kind"] == "item":
                self.items[(p["target"], p["field"])].append(p)
        self.touched = collections.Counter()
        self.seen = {}

    def rule(self, name):
        """True if the rule is an active patch; count one use. A rule in code with no patch row doesn't run."""
        if name not in self.rules:
            return False
        self.touched[name] += 1
        return True

    def item(self, target, field, current):
        ps = self.items.get((target, field))
        if not ps:
            return current
        p = ps[0]
        self.seen[p["id"]] = current
        return p["fixed_to"] if current == p["as_found"] else current

    def finish(self):
        out = []
        for p in self.patches:
            row = {"id": p["id"], "kind": p["kind"], "category": p["category"]}
            if p["kind"] == "rule":
                n, was = self.touched.get(p["rule"], 0), p["touches"]
                row.update(touched=n, when_written=was,
                           state="applied" if n and 0.5 * was <= n <= 2 * was else "unused: upstream fixed it, or the rule broke" if n == 0 else "look: count moved")
            else:
                cur = self.seen.get(p["id"], "(target not seen)")
                row.update(current=cur, state="applied" if cur == p["as_found"] else "upstream fixed it: retire"
                           if cur == p["fixed_to"] else "upstream changed it: not applied, look")
            row["written_against"] = p["source_version"].get("sha1")
            out.append(row)
        status = {"source": self.source, "built": datetime.datetime.now().isoformat(timespec="seconds"),
                  "source_now": self.fp, "patches": out,
                  "source_changed": any(p["source_version"].get("sha1") != self.fp["sha1"] for p in self.patches)}
        os.makedirs(os.path.join(PDIR, "status"), exist_ok=True)
        json.dump(status, open(os.path.join(PDIR, "status", f"{self.source}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return status


def report():
    """Every source: patches by category and state, and any that need a look."""
    lines = []
    for fn in sorted(os.listdir(PDIR)) if os.path.isdir(PDIR) else []:
        if not fn.endswith(".jsonl"):
            continue
        src = fn[:-6]
        ps = load(src)
        st = {}
        sp = os.path.join(PDIR, "status", f"{src}.json")
        if os.path.isfile(sp):
            st = json.load(open(sp, encoding="utf-8"))
        state = {r["id"]: r for r in st.get("patches", [])}
        lines.append(f"{src}: {len(ps)} patches ({sum(p['status'] == 'active' for p in ps)} active) · last build {st.get('built', 'never')}"
                     + (" · SOURCE CHANGED since some were written" if st.get("source_changed") else ""))
        for cat, n in collections.Counter(p["category"] for p in ps).most_common():
            lines.append(f"  {cat}: {n}")
        for p in ps:
            s = state.get(p["id"], {}).get("state", "not checked yet")
            if s != "applied":
                lines.append(f"  ! {p['id']} ({p['kind']}, {p['category']}): {s}")
    return "\n".join(lines) or "no patches"


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "report":
        print(report())
    elif cmd == "list":
        for fn in sorted(os.listdir(PDIR)):
            if fn.endswith(".jsonl") and (len(sys.argv) < 3 or fn[:-6] == sys.argv[2]):
                for p in load(fn[:-6]):
                    print(f"{p['id']} [{p['status']}] {p['kind']} · {p['category']} · {p.get('rule') or p.get('target')}: {p['why']}")
    else:
        raise SystemExit("patches.py report | list [source]")
