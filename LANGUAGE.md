# Where the language lives

A map of every place the program knows something about a language, so it can be read from outside, updated, handed
on whole, or peeled apart to teach another pair. The order it is expected to travel: English to another language first,
then two other languages, then (far off) a general learning tool.

`tools/check_patches.py` reads this page: every `file: NAME` below must still exist, so the map can't drift from the
code unseen.

## The layers

```
 5  the learner          his record, plans, notes                    data/learners/   never in the program
 4  the bridge           English <-> Japanese: cues, rivals, judging  goes when either language changes
 3  the learner's language   English: glosses, English listening     goes when the learner's language changes
 2  the target language  Japanese: resources, fixes, hand tables      goes when the target language changes
 1  no language          plans, the record's rows, the day, backups   stays
```

The program is not yet cut along these lines: layers 2-4 are mixed into `server.py`. This page is the cut, written down
so it can be made in code when there's a reason to.

## Layer 1: no language

- The record: `picture.py` (evidence rows: item, skill, task, direction, conditions, result; corrections added, never
  edited). Item ids carry the language: `w:<written>[<kana>]`, `g:<form>`.
- Plans and returns, the day, timers: `server.py: today_view`, `static/index.html`.
- Backups: `tools/backup_record.py`. Patch method: `patches.py`.
- The listener's known-answer test: `tools/listener_error.py` (the method is general; its word picker is Japanese).

## Layer 2: Japanese

**Resources** (downloaded, never edited; every build tool's first lines say where from and under which licence):

| resource | used for | built by |
|---|---|---|
| JMdict, KANJIDIC2, KanjiVG, Tanaka corpus | dictionary, readings, kanji, sentences | `tools/build_dict.py`, `tools/build_kanji.py` |
| TUBELEX-JA, wordfreq | how common a word is | `tools/build_core_list.py` |
| UniDic (lite), via fugashi | splitting text, readings, pitch accent | a Python package |
| VOICEVOX | the Japanese voice | an engine run beside the server |
| Whisper | the listener (both languages) | `hear.py` |

**Fixes to those resources** live in `data/patches/<source>.jsonl`, one row per fix (what was found, what it was
changed to, why, how to check it still holds, and where the problem comes from). `python patches.py report` shows
their state, `python patches.py causes` the split below. The word list's own rules (which rows are words, the
fragments, 目, the written-form rescue, the must-have list) are rows in `data/patches/tubelex.jsonl`.

**Japanese the program knows by hand** (not fixes: our own tables):

- Counters and numbers read where they meet: `server.py: COUNTERS`, `server.py: NUMERALS`.
- Multi-word grammar forms and what they do: `server.py: GRAMMAR_FORMS`; the drill forms: `server.py: TD_FORMS`.
- Part-of-speech names in plain words: `server.py: POS_NAMES`.
- Pitch accent of a phrase: `server.py: accent`.
- Sounds a learner may mishear (か/が, し/ち): `probe.py: _NEAR`, `tools/build_bank_ja.py: variants`.
- Kana to romaji: `server.py: romaji`.
- How hard a text is for the learner (sentence length, new words per sentence; checked against Tadoku's levels):
  `tools/grade_texts.py: grade`.
- Where a sentence ends (。！？, closing brackets, a ――…―― thought kept whole): `server.py: split_sentences`.
- A picture book's lines placed on its pages (furigana left out, ・・・ = …): `tools/build_book.py: page_chars`.
- Lining up a book's recording with its text by sound (both sides as kana): `tools/align_audio_kana.py: main`.
- Japanese listening self-check words: `server.py: SELF_JA`.

## Layer 3: English (the learner's language)

- Every English gloss comes from JMdict's English (`data/dict/jmdict.sqlite`); another learner's language needs a
  dictionary in it.
- English word forms (went -> go): `server.py: EN_IRREG`, `server.py: en_lemmas`.
- English listening self-check: `server.py: SELF_EN`; the map's planted wrong hearings: `probe.py: CHECK_EN`.

## Layer 4: the bridge

The hardest layer to move, because it holds what the two languages don't share.

- Which English asks for which Japanese word (a cue), and which other words that English also fits (rivals):
  `tools/build_bank_ja.py: cues`. Most `jmdict` fixes are here: an English word that fits several Japanese ones.
- Judging a meaning said in English: `server.py: _en_same`, `server.py: probe_say`.
- Judging Japanese said back, by sound: `server.py: compare_speech`.
- Written content in Japanese with English: `content/ja/` (prompts, drills, questions). Written by Claude, not checked
  by a native speaker.

## Where the problems come from

Each fix carries an estimate of how much of the problem is Japanese's, English's, the resource's own choice, or a
tool's (the tagger, the listener). Most have two or more sides, seldom equal. At 2026-12-16, over 30 fixes:

| | share |
|---|---|
| Japanese (readings that change in context, one spelling for several words, verb pairs) | 36% |
| the resource (sense order, an index by spelling only) | 26% |
| English (one English word for several Japanese ones: life, back, play, give) | 24% |
| a tool (the tagger's splits) | 14% |

What this says for moving on: about a quarter of the work so far is English's, and goes with an English learner; about
a third is Japanese's, and stays with any learner of Japanese; the rest is the resources and tools, and stays as long
as they do.
