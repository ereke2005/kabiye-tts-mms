# Kabiyè TTS: fine-tuning MMS with a small local corpus

![tests](https://github.com/ereke2005/kabiye-tts-mms/actions/workflows/tests.yml/badge.svg)

> **Résumé :** affiner la synthèse vocale MMS en kabiyè (`kbp`, Togo) avec un petit corpus local, puis mesurer le résultat par une écoute en aveugle.

## Research question
Can a small single-speaker corpus of everyday Kabiyè improve `facebook/mms-tts-kbp`, as judged by native listeners on naturalness and tone?

## Status
| Component | State |
|---|---|
| Data preparation, blind test, analysis | implemented, unit-tested on synthetic audio |
| Baseline synthesis and training notebook | written, **not yet run** |
| Kabiyè translations and recordings | **to collect** |
| Results | **none yet** |

## Background
[MMS-TTS](https://huggingface.co/facebook/mms-tts) (Meta) already covers Kabiyè with a character-based VITS model. This project does **not** claim the first Kabiyè TTS. It asks whether local, everyday speech improves on that baseline. Training uses the community recipe [finetune-hf-vits](https://github.com/ylacombe/finetune-hf-vits), whose author reports good results from 80 to 150 samples (not verified for Kabiyè).

## Relation to Bible-reading corpora
MMS-TTS was trained on New Testament readings (Pratap et al., 2023). The [CMU Wilderness](https://github.com/festvox/datasets-CMU_Wilderness) Kabiyè index (`KBPRCV`; Black, 2019) covers the same kind of material, so:

- it is **not** added to the training data, which would blur the question being tested (effect of everyday speech);
- test sentences must not be taken from the Bible;
- it is used only as a reference for segment durations.

The index contains no audio or text and is not redistributed here. To summarise a local copy:

    python -m kabiye_tts.wilderness KBPRCV.tar.gz

## Quick test (no GPU, no data)
    git clone https://github.com/ereke2005/kabiye-tts-mms && cd kabiye-tts-mms
    pip install -r requirements.txt
    python -m unittest discover -s tests -t . -v

## Hear the baseline
    pip install -r requirements-train.txt
    python -m kabiye_tts.synthese --texte "<Kabiyè sentence>" --sortie essai.wav

## Full experiment
1. **Consent:** sign `docs/consent.md` before recording.
2. **Text:** fill `texte_kbp` in `data_templates/phrases.csv` with a native speaker and a second reviewer. It holds 204 French prompts. Write numbers in words.
3. **Record:** one voice, one file per sentence (`v1/<id>.wav`, WAV), quiet room, same microphone.
4. **Train:** open `notebooks/finetune_kabiye.ipynb` in Colab (GPU). Send `recordings.zip` (`phrases.csv` + `v1/`).
5. **Evaluate:** give listeners `ecoute/audio/` and `ecoute/notes.csv` (never `cle.csv`), merge their rows into one file, then:

        python -m kabiye_tts.ecoute analyser --cle ecoute/cle.csv --notes ecoute/notes.csv

See `docs/evaluation.md`.

## Design choices
- **16 kHz mono**, silence trimmed, clips of 1-15 s, clipped audio rejected.
- **Stable hash split (~15 % test):** a sentence never moves between train and test as the corpus grows.
- **Unicode NFC**, tone marks preserved, Greek upsilon mapped to `ʋ`.
- **Out-of-vocabulary warning:** characters unknown to the tokenizer are reported instead of silently lost.

## Layout
    kabiye_tts/      text, data preparation, synthesis, listening test
    tests/           unit tests (run in CI)
    notebooks/       end-to-end Colab
    data_templates/  prompts to translate
    docs/            consent, data card, evaluation
    finetune_kbp.json  training configuration (Colab paths, starting values)

## Limitations
Small, single-speaker data; no claim of generalisation to other voices or dialects. `eval` loss in training uses the test sentences, so it must not be used to choose a checkpoint.

## Ethics and licences
- Code: MIT. MMS weights and any fine-tuned model: **CC BY-NC 4.0** (non-commercial).
- Recordings stay private unless the speaker agreed to publication.
- Do not use the voice to impersonate anyone.

## References
- Pratap et al., *Scaling Speech Technology to 1,000+ Languages*, arXiv:2305.13516
- Black, *CMU Wilderness Multilingual Speech Dataset*, ICASSP 2019
- Kim, Kong, Son, *Conditional VAE with Adversarial Learning for End-to-End TTS* (VITS), arXiv:2106.06103

## Author
BINAWAI Ereke Rachel
