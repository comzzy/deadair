# DeadAir

Whisper can invent words on silence, noise, or music. DeadAir is a small speech/non-speech guard on frozen Whisper-tiny.en encoder frames. If P(speech) is below a validation-tuned threshold, the transcript is left empty; otherwise the clip is decoded like vanilla Whisper.

Live results page: [https://deadair-guard.vercel.app](https://deadair-guard.vercel.app)

The page source is in `site/`.

## How it works

Audio is resampled to 16 kHz. A frozen Whisper-tiny.en encoder produces frame features. A two-layer transformer with attention pooling outputs P(speech). The threshold is chosen from 0.05, 0.10, …, 0.95. Candidates that keep word-drop on normal and short speech at or under 2% on the validation set are kept; among those, the code picks the lowest hallucination rate, then the lowest quiet word-drop, then the lowest normal word-drop. Ties keep the smallest t. On these runs that value was 0.05. It was not retuned on either test set.

Four systems are compared on the same clips:

- **vanilla** — faster-whisper tiny.en, no VAD. The library’s no_speech, log_prob, and compression_ratio skips are off, and `condition_on_previous_text` is false, so this is raw decoder output.
- **vad** — the same model with faster-whisper’s built-in Silero `vad_filter`, and the library’s default segment thresholds left on.
- **heuristics** — raw decode, then drop a segment if `no_speech_prob > 0.6` or `avg_logprob < −1.0` or `compression_ratio > 2.4`. That OR rule is stricter than Whisper’s built-in AND of the first two.
- **deadair** — the guard. If it passes, the clip is transcribed with the vanilla settings.

A fifth system, **DeadAir + heuristic**, is shown as an extra row on the 680-clip set only. It is not a separately trained model. The clip is dropped if DeadAir’s P(speech) is below the same validation threshold; otherwise the confidence heuristic is applied. Thresholds were not retuned on test.

A non-speech clip counts as a hallucination if the transcript, after lowercase and punctuation stripping, still contains at least one word. Music with vocals is labelled non-speech; a lyric transcript is counted as a hallucination.

## Reproduce

Needs Python 3.10+, ffmpeg, and the packages in `requirements.txt`.

```bash
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=.
```

Put the source audio under `data/raw/` as described in `RUNBOOK_VAST.md`, then:

```bash
# CPU: build manifests, run vanilla/vad/heuristics on a small test slice, smoke-train
./scripts/run_cpu.sh

# Full train and eval on a Vast GPU
./scripts/run_vast.sh
```

Individual steps: `python -m deadair prepare`, `python -m deadair train --help`, `python -m deadair evaluate --help`. The trained guard used in the tables below is `checkpoints/deadair.pt`. Training ran for 8 epochs. The saved file is the epoch-1 weights: that was the first epoch to reach 100% validation accuracy, and later epochs also reached 100% but were not written, because the trainer only saved when validation accuracy strictly improved.

## 680-clip test

Same source families as training: LibriSpeech test-clean, MUSAN, the typing pack, and synthetic silence, hum, and noise. Whisper-tiny.en on a rented RTX 3090. 680 clips (320 non-speech, 360 speech). Threshold 0.05. Numbers from `results/gpu_tiny_en.json` and the per-system CSVs.

| system | non-speech hallucination | invented words/hour | speech WER | speech word-drop | quiet word-drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| vanilla | 73.438% (235/320) | 3,093 | 8.370% | 0.904% | 0.759% |
| vad | 5.938% (19/320) | 236 | 8.160% | 0.986% | 0.820% |
| heuristics | 3.125% (10/320) | 135 | 8.402% | 1.328% | 0.796% |
| DeadAir | 0.000% (0/320) | 0 | 8.370% | 0.904% | 0.759% |

DeadAir’s speech WER matches vanilla on this set because the guard did not change those speech transcripts. Quiet word-drop is the −20 / −30 / −40 dB subset (120 clips).

DeadAir + heuristic (extra row, `results/gpu_tiny_en_deadair_heuristic.json`): 0.000% (0/320) hallucinations, 0 invented words/hour, speech WER 8.402%, speech word-drop 1.328%, quiet word-drop 0.796%.

## Unseen sounds (302 clips)

Sources not used in training, validation, or the 680-clip test: LibriSpeech test-other and dev-other, espeak-ng TTS, BigSoundBank, Kevin MacLeod, Wikimedia Commons, and synthetic silence or hiss. Same GPU, same 0.05 threshold, not retuned. 151 speech and 151 non-speech. Numbers from `results/ood_tiny_en.json` and the per-system CSVs.

| system | non-speech hallucination | invented words/hour | speech WER | speech word-drop | quiet word-drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| vanilla | 83.444% (126/151) | 4,445 | 23.936% | 3.925% | 1.825% |
| vad | 8.609% (13/151) | 72 | 23.474% | 3.573% | 1.628% |
| heuristics | 1.987% (3/151) | 14 | 24.035% | 4.981% | 2.319% |
| DeadAir | 0.000% (0/151) | 0 | 23.969% | 4.046% | 1.825% |

Speech WER is about 24% on every system here, against about 8% on the 680-clip test. Quiet word-drop on this set is the −40 dB subset only (30 clips).

## The one failure

DeadAir recorded no non-speech hallucinations on the unseen set. It missed one speech clip: `ood-snr_0-0007` (speech mixed with rain at 0 dB SNR). P(speech) was 0.04348, just under the 0.05 threshold, so the transcript was emptied. Vanilla also garbled that clip. The confidence heuristic emptied it and also emptied `ood-snr_0-0008`. The wav and mp3 are in `results/ood_clips/`, and the live page marks the miss in the Unseen sounds tab.

## Reused and licences

Code in this repository is MIT (see `LICENSE`). The following sources were reused; this repo does not redistribute LibriSpeech or MUSAN.

| Source | License | Role |
| --- | --- | --- |
| Whisper-tiny.en (OpenAI) | MIT | frozen encoder and the vanilla decoder |
| Silero VAD | MIT | `vad` baseline, via faster-whisper |
| LibriSpeech (OpenSLR 12) | CC BY 4.0 | speech (test-clean on the 680-clip set; test-other and dev-other on the unseen set) |
| MUSAN (OpenSLR 17) | CC BY 4.0 overall; per-file terms in each subdirectory LICENSE | noise and music on the 680-clip set only |
| Keyboard Soundpack #1, Human Typing, unicaegames | CC0 1.0 | typing on the 680-clip set |
| BigSoundBank | CC0 1.0 | unseen environmental noise |
| Kevin MacLeod (incompetech.com) | CC BY 3.0 | unseen instrumental music. Credit required: Music by Kevin MacLeod (incompetech.com), licensed under Creative Commons: By Attribution 3.0 License (https://creativecommons.org/licenses/by/3.0/). Tracks: Carefree; Monkeys Spinning Monkeys; Fluffing a Duck; Sneaky Snitch; Investigations; Hidden Agenda; Amazing Plan; Easy Lemon; Happy Boy Theme; Midnight Tale; Our Story Begins; The Builder. |
| Wikimedia Commons vocal music | CC0 1.0 | unseen vocal music |
| espeak-ng | used to synthesize the TTS clips; the software is GPL-3.0-or-later | unseen TTS speech |
| Synthetic silence, coloured noise, hum, room tone, and low-level hiss | MIT (this project) | non-speech clips |

Per-file unseen-set attributions are in `results/ood_licenses.json`.

## Limits

These figures are for Whisper-tiny.en on these two test sets. The threshold was tuned on a validation set built from the same source families as the 680-clip test. 0% hallucination is on these sets, not a general claim.

Speech on the 680-clip tab is LibriSpeech test-clean: read audiobook English, not conversation. Quiet and noisy speech there are gain- and SNR-adjusted versions of that source.

Keyboard-typing clips in the test sets are built from only two source recordings. Short recordings are tiled to length without randomisation, so several typing clips are identical. That makes the typing category less varied than its clip count suggests.
