# Third-party sources

This repository ships no third-party data except the small corrections in `data/patches/`, which quote entries of
the sources they correct. The build tools download the sources; each tool's first lines give the address and date.

| source | used for | licence (as stated by its tool) |
|---|---|---|
| JMdict, KANJIDIC2 (EDRDG) | dictionary, readings, kanji | CC BY-SA 4.0, https://www.edrdg.org/edrdg/licence.html |
| Tanaka Corpus / Tatoeba | example sentences | CC BY 2.0 FR |
| KanjiVG (Ulrich Apel) | stroke order | CC BY-SA 3.0 |
| TUBELEX-JA (Nohejl et al., 2025) | word frequency | BSD-3-Clause |
| wordfreq (Speer) | compound frequency | data CC BY-SA 4.0 |
| VOICEVOX engine, voice 玄野武宏 | spoken Japanese | the engine's and voice's own terms; credit "VOICEVOX:玄野武宏" |
| faster-whisper / Whisper | the listener | MIT |

Check each source's own licence before redistributing anything built from it.
