"""The return package of a lesson package (#111): what came back from the tutor, surprises first.

    python -X utf8 tools/pack_report.py            every package that has results
    python -X utf8 tools/pack_report.py <id> [dry]  one package (dry: the dry-run copy)

Rebuilt from the saved results with the server's own pack_return(), so it is current even if the code changed after
the session. The chat reads this FIRST (AGENT.md, step 0), before anything else about the next lesson.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import server as S

args = [a for a in sys.argv[1:] if a != "dry"]
dry = "dry" in sys.argv[1:]
for fn in S._pack_files():
    pk = S.load_json(fn, None)
    if not pk or (args and pk["id"] != args[0]):
        continue
    res = S.load_json(S._pack_result_path(None, pk["id"], dry), {})
    if not res and not args:
        print(f"{pk['id']}: no results yet\n")
        continue
    print(S.pack_return(pk, res or {}, dry))
    print()
