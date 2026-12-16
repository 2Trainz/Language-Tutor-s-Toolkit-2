r"""Plays recorded answers to the tutor's local listening and prints what it heard.

  & "C:\Python314\python.exe" -I tools\hear_check.py <folder of .wav> [text_id part] [en|ja]
  & "C:\Python314\python.exe" -I tools\hear_check.py data\answers            the answers the tutor kept (their own text/part)

For each file: Chrome's text (if the tutor kept it), the English reading, the Japanese reading, the words of the part
it matched, the ones it dropped as "he was speaking English there", and the seconds it took."""
import base64, glob, json, os, sys, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(folder, text_id=None, part=None, lang="en"):
    sys.stdout.reconfigure(encoding="utf-8")
    for f in sorted(glob.glob(os.path.join(folder, "*.wav"))):
        meta = {}
        if os.path.isfile(f[:-4] + ".json"):
            meta = json.load(open(f[:-4] + ".json", encoding="utf-8"))
        body = {"wav": base64.b64encode(open(f, "rb").read()).decode(), "text_id": text_id or meta.get("text"),
                "part": part or meta.get("part"), "lang": meta.get("lang") or lang, "chrome": meta.get("chrome", ""), "dry": True}
        req = urllib.request.Request("http://127.0.0.1:7220/api/hear", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=60).read())
        print(f"\n{os.path.basename(f)}  ({r.get('seconds')} s of audio, {((r.get('ms') or 0) / 1000):.1f} s to read)")
        if r.get("error"):
            print("   ERROR", r["error"]); continue
        if meta.get("chrome"):
            print("   Chrome :", meta["chrome"])
        print("   English:", r["en"]); print("   Japanese:", r["ja"] or "(skipped)")
        show = lambda x: f"{x['ja']} ({x['how']}{' <- ' + x['as'] if x.get('as') else ''}, {x['score']}, ja {x['p_ja']} / en {x['p_en']})"
        print("   matched:", ", ".join(show(x) for x in r["said"]) or "-")
        if r.get("dropped"):
            print("   dropped:", ", ".join(show(x) for x in r["dropped"]))
        print("   to tutor:", r["best"])


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1] if len(a) > 2 else None, a[2] if len(a) > 2 else None, a[3] if len(a) > 3 else (a[1] if len(a) == 2 else "en"))
