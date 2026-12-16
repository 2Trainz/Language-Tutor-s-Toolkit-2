# Language Tutor's Toolkit

Tools for a cloud agent to help teach a foreign language, specifically designed for English to Japanese.

**Status: a working snapshot, built for and used by one learner since December 2026.** It runs on one Windows PC
and its parts assume local services (below). It is published as it is, while it is being built: expect rough edges,
and comments that explain a change by the moment it was needed.

## The idea

A cloud model (Claude, in a chat) is the tutor. It can't hear the learner or keep a stopwatch, so this program does
that part, locally:

- a **web page** (127.0.0.1:7220) with the tools a lesson is made of: a story read line by line, hearing and saying
  back, a "net" that pulls a word out from described cues instead of English glosses, quick listening questions,
  short spoken talk, review;
- a **session plan** the cloud model writes (`data/learners/<user>/<lang>/plans/*.plan.json`), which the page runs
  step by step, and a **return** the page writes back, so the model can read what happened before the next session;
- a **record** of evidence (`picture.py`): append-only rows of what the learner got, under which conditions, with
  corrections added as new rows and never by editing old ones;
- a **listener** (`hear.py`, Whisper on the GPU) and a **voice** (VOICEVOX), both local, both checked against known
  answers (`tools/listener_error.py`).

Fixes to the shared resources it uses (dictionary, word list, sentences) are kept as data in `data/patches/`, with
what was found, what it was fixed to and how to check it, so they can be shipped and dropped when the source improves.
Each fix also estimates how much of its problem is Japanese's, English's, the resource's or a tool's.
[LANGUAGE.md](LANGUAGE.md) maps where every piece of language knowledge lives, layer by layer, for moving the
tool to another language pair.

## What it needs

- Windows, Python 3.12+, `pip install -r requirements.txt`
- for the listener: a second environment `.venv-hear` with `requirements-hear.txt` and an NVIDIA GPU
- [Ollama](https://ollama.com) with a local model (built and tuned on `gemma4:12b`), at 127.0.0.1:11434
- the [VOICEVOX engine](https://github.com/VOICEVOX/voicevox_engine) at 127.0.0.1:50021
  (`JT_VV_EXE` = where its `run.exe` is, if not `~\voicevox\engine\windows-cpu\run.exe`)
- Chrome or Edge (the page uses their speech recognition alongside the local listener)

The dictionaries and word lists are **not** included. Each `tools/build_*.py` says what it downloads, from where and
under which licence; run them to build `data/dict/` and `data/bank/`. See NOTICE.md.

Start it with `python -I server.py`, then open http://127.0.0.1:7220/.

## Not included yet

- the learner's own data, texts to read, and the question and cue banks (they hold test items);
- the two guides the method needs, one for the learner and one for their cloud model.

The Japanese written for the program (prompts, drills) was written by Claude and has **not** been checked by a
native speaker.

## Licence

None has been chosen yet, so all rights are reserved for now.
