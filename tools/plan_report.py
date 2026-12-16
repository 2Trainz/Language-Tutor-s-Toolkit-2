"""Print what the tutor sent back for the session plans (#117), and his notes. The Tutor chat runs this FIRST.

    python -X utf8 tools/plan_report.py            every plan's return, newest last, then notes not under a plan
    python -X utf8 tools/plan_report.py <id>       one plan's return
    python -X utf8 tools/plan_report.py <id> dry   its dry-run return

Plans live in data/learners/<user>/<lang>/plans/<id>.plan.json (format: notes/plan_format.md); the server rewrites
<id>.return.md on every step start and end, and on every note. Story packages keep their own fuller return
(tools/pack_report.py); a plan's return quotes the package's surprises.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import server as S


def main(args):
    d = {}
    base = S.plans_dir(d)
    dry = "dry" in args[1:]
    ids = [args[0]] if args else sorted(f[:-len(".plan.json")] for f in os.listdir(base) if f.endswith(".plan.json")) if os.path.isdir(base) else []
    if not ids:
        print("no plans yet (", base, ")")
    covered = []
    for pid in ids:
        pl = S.plan_load(d, pid)
        if not pl:
            print("no plan", pid); continue
        res = S.load_json(S._plan_result_path(d, pid, dry), {}) or {}
        print(S.plan_return(d, pl, res, dry)); print()
        if res.get("started"):
            covered.append((res["started"], res.get("finished") or "9999"))
    if not args:
        loose = [n for n in S._jsonl(S.notes_path(d)) if not any(a <= n.get("at", "") <= b for a, b in covered)]
        print("## Notes outside any plan", "")
        for n in loose[-30:]:
            print(f"- ({n['at'][:16]}, {n.get('title') or n.get('where') or '-'}) {n['text']}")
        if not loose:
            print("- none")


if __name__ == "__main__":
    main(sys.argv[1:])
