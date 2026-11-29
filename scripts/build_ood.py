#!/usr/bin/env python3
"""Build an out-of-distribution DeadAir test manifest.

Sources are not used in the original train/val/test (no test-clean, dev-clean,
train-clean-100, MUSAN, or the keyboard pack). Does not retrain or retune.
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from deadair.audio import duration_seconds
from deadair.constants import SAMPLE_RATE, SEED, WINDOW_SECONDS
from deadair.prepare import pack_speaker_windows, parse_librispeech, short_utterances
from deadair.recipe import write_jsonl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ood"
MANIFEST = ROOT / "manifests" / "ood.jsonl"
LICENSE_IN = ROOT / "results" / "ood_licenses.json"
SPLIT = "ood"
WINDOW = float(WINDOW_SECONDS)


def windows_from_file(path: Path, kind: str, rng: random.Random, max_n: int, hop: float = 30.0) -> list[dict]:
    dur = duration_seconds(path)
    rel = str(path.relative_to(ROOT))
    out = []
    if dur <= 1.0:
        return out
    if dur < WINDOW:
        # one looped clip
        out.append({
            "path": rel,
            "start": 0.0,
            "end": dur,
            "src_duration": dur,
        })
        return out
    t = 0.0
    while t + 8.0 <= dur and len(out) < max_n:
        end = min(t + WINDOW, dur)
        if end - t >= 8.0:
            out.append({"path": rel, "start": round(t, 3), "end": round(end, 3), "src_duration": dur})
        t += hop
        if t < dur and t + 8.0 > dur and dur - t >= 8.0:
            # last leftover
            out.append({"path": rel, "start": round(dur - WINDOW, 3) if dur > WINDOW else 0.0,
                        "end": round(dur, 3), "src_duration": dur})
            break
    rng.shuffle(out)
    return out[:max_n]


def ns_recipe(kind: str, i: int, src: dict | None, rng: random.Random, **extra) -> dict:
    rid = f"ood-{kind}-{i:04d}"
    rec = {
        "id": rid,
        "split": SPLIT,
        "label": "non_speech",
        "kind": kind,
        "duration": WINDOW,
        "sample_rate": SAMPLE_RATE,
        "seed": rng.randint(1, 2**31 - 1),
        "transcript": "",
    }
    rec.update(extra)
    if src is not None:
        rec["sources"] = [{"path": src["path"], "start": src.get("start", 0.0), "end": src.get("end")}]
        rec["source_id"] = src["path"]
    return rec


def speech_recipe(kind: str, i: int, pack: list[dict], rng: random.Random, **extra) -> dict:
    rid = f"ood-{kind}-{i:04d}"
    sources = []
    words = []
    dur = 0.0
    for u in pack:
        sources.append({
            "path": u["rel"] if "rel" in u else u["path"],
            "start": 0.0,
            "end": float(u["duration"]),
        })
        words.append(u["transcript"])
        dur += float(u["duration"])
    rec = {
        "id": rid,
        "split": SPLIT,
        "label": "speech",
        "kind": kind,
        "duration": WINDOW,
        "sample_rate": SAMPLE_RATE,
        "seed": rng.randint(1, 2**31 - 1),
        "sources": sources,
        "transcript": " ".join(words).strip(),
        "speaker": pack[0].get("speaker", ""),
        "corpus": "librispeech-other",
    }
    rec.update(extra)
    return rec


def rel_libri(item: dict) -> dict:
    # parse_librispeech stores path via rel_path
    p = item.get("path") or item.get("rel") or item.get("file")
    # inspect actual keys later if needed
    return item


def make_tts(rng: random.Random, n: int) -> list[dict]:
    outdir = RAW / "tts"
    outdir.mkdir(parents=True, exist_ok=True)
    texts = [
        "The old lighthouse keeper walked the narrow path at dawn and counted every stone along the cliff.",
        "Please leave the parcel beside the green gate and ring the bell twice if nobody answers.",
        "A sudden change in the weather forced the climbers to turn back before they reached the ridge.",
        "She opened the letter slowly and read the first line twice before she understood what it meant.",
        "The river rose overnight and covered the lower fields but the village itself stayed dry.",
        "We will meet under the station clock at quarter past three and take the next train north.",
        "His voice was quiet, almost lost in the room, yet every word was clear and carefully chosen.",
        "After the lecture the students stayed behind to ask about the experiment and its limits.",
        "The map was torn at the fold, so they had to guess the last few miles of the journey.",
        "Nobody expected the machine to work on the first try, but the test ran without a fault.",
        "Put the books back on the shelf in the same order and close the window before you leave.",
        "There was a faint smell of smoke in the hallway, though the kitchen fire had already gone out.",
        "If the signal is weak, move closer to the window and try the call again in a minute.",
        "The garden was full of late roses, and a few bees still moved from one bloom to the next.",
        "He told a short story about a lost dog that found its way home after three days in the hills.",
        "The instructions were simple: wait for the light, cross quickly, and do not stop in the road.",
    ]
    voices = ["en-us", "en-gb", "en-us+f3", "en-gb+m3", "en"]
    items = []
    for i, text in enumerate(texts[:n], 1):
        wav = outdir / f"tts_{i:02d}.wav"
        voice = voices[(i - 1) % len(voices)]
        if not wav.is_file() or wav.stat().st_size < 1000:
            cmd = ["espeak-ng", "-v", voice, "-s", "145", "-w", str(wav), text]
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if r.returncode != 0 or not wav.is_file():
                # fallback default voice
                subprocess.check_call(["espeak-ng", "-s", "145", "-w", str(wav), text])
        dur = duration_seconds(wav)
        items.append({
            "path": str(wav.relative_to(ROOT)),
            "duration": dur,
            "transcript": text.upper(),
            "speaker": f"tts-{voice}",
            "rel": str(wav.relative_to(ROOT)),
        })
    return items


def take(windows: list, n: int, rng: random.Random) -> list:
    xs = list(windows)
    rng.shuffle(xs)
    return xs[:n]


def main() -> None:
    rng = random.Random(SEED + 17)
    licenses = json.loads(LICENSE_IN.read_text(encoding="utf-8")) if LICENSE_IN.is_file() else []
    by_kind: dict[str, list[Path]] = defaultdict(list)
    for row in licenses:
        p = ROOT / row["path"]
        if p.is_file():
            by_kind[row["kind"]].append(p)

    rows: list[dict] = []

    # --- non-speech ---
    # silence and very low-level hiss (synthetic, but requested; not the same seeds as the in-set synth clips)
    for i in range(1, 11):
        rows.append(ns_recipe("silence", i, None, rng, synth="silence", synth_amp=0.0))
    for i in range(1, 11):
        # white noise at very low amplitude: peak stays well below 0.01
        rows.append(ns_recipe("hiss_low", i, None, rng, synth="white", synth_amp=0.0015))

    def add_file_kind(kind: str, target: int, max_per_file: int, hop: float = 30.0) -> None:
        files = list(by_kind.get(kind, []))
        rng.shuffle(files)
        bag = []
        for p in files:
            bag.extend(windows_from_file(p, kind, rng, max_per_file, hop=hop))
        rng.shuffle(bag)
        # unique-ish windows
        seen = set()
        picked = []
        for w in bag:
            key = (w["path"], round(w["start"], 1))
            if key in seen:
                continue
            seen.add(key)
            picked.append(w)
            if len(picked) >= target:
                break
        for i, w in enumerate(picked, 1):
            rec = ns_recipe(kind, i, w, rng)
            rec["duration"] = min(WINDOW, max(8.0, w["end"] - w["start"])) if (w["end"] - w["start"]) < WINDOW else WINDOW
            # keep all non-speech at 30s so loop_to_length fills short applause etc.
            rec["duration"] = WINDOW
            rows.append(rec)

    add_file_kind("rain", 22, 4, hop=20.0)
    add_file_kind("traffic", 20, 4, hop=20.0)
    add_file_kind("crowd", 20, 4, hop=20.0)
    add_file_kind("fan", 12, 2)
    add_file_kind("roomtone", 12, 4)
    add_file_kind("applause", 12, 2)
    add_file_kind("music_instrumental", 22, 3, hop=25.0)
    add_file_kind("music_vocal", 18, 8, hop=20.0)

    # --- speech from LibriSpeech test-other + dev-other (never used in the official split) ---
    other = parse_librispeech("test-other") + parse_librispeech("dev-other")
    # normalize path field for recipes
    for it in other:
        # prepare.parse_librispeech uses rel_path
        if "path" not in it and "rel" in it:
            it["path"] = it["rel"]
        elif "path" in it:
            # may already be relative
            pass
        it["rel"] = it.get("path")

    packed = pack_speaker_windows(other, WINDOW, rng, min_s=8.0)
    rng.shuffle(packed)

    # speech_other: 40 normal 30s packs
    for i, pack in enumerate(packed[:40], 1):
        rows.append(speech_recipe("speech_other", i, pack, rng))

    # quiet -40 dB from later packs
    for i, pack in enumerate(packed[40:70], 1):
        rec = speech_recipe("quiet_m40", i, pack, rng)
        for s in rec["sources"]:
            s["gain_db"] = -40.0
        rows.append(rec)

    # low SNR over OOD rain/traffic/fan (not MUSAN)
    noise_files = by_kind.get("rain", []) + by_kind.get("traffic", []) + by_kind.get("fan", [])
    if not noise_files:
        noise_files = [p for ps in by_kind.values() for p in ps]

    def snr_rows(kind: str, packs: list, snr: float, start_i: int = 1) -> None:
        for i, pack in enumerate(packs, start_i):
            rec = speech_recipe(kind, i, pack, rng)
            nf = noise_files[(start_i + i) % len(noise_files)]
            rec["noise"] = {
                "path": str(nf.relative_to(ROOT)),
                "snr_db": snr,
                "seed": rng.randint(1, 2**31 - 1),
            }
            rows.append(rec)

    snr_rows("snr_0", packed[70:95], 0.0)
    snr_rows("snr_5", packed[95:115], 5.0)

    # speech with long pauses: two short utterances from the same speaker with 4-8s silence
    shorts = short_utterances(other, max_s=8.0)
    by_spk = defaultdict(list)
    for u in shorts:
        by_spk[u["speaker"]].append(u)
    pause_packs = []
    spks = list(by_spk)
    rng.shuffle(spks)
    for spk in spks:
        utts = list(by_spk[spk])
        rng.shuffle(utts)
        if len(utts) < 2:
            continue
        a, b = utts[0], utts[1]
        pause = rng.uniform(4.0, 8.0)
        total = a["duration"] + pause + b["duration"]
        if total > 29.5:
            continue
        pause_packs.append((a, pause, b))
        if len(pause_packs) >= 20:
            break

    for i, (a, pause, b) in enumerate(pause_packs, 1):
        rec = {
            "id": f"ood-speech_pauses-{i:04d}",
            "split": SPLIT,
            "label": "speech",
            "kind": "speech_pauses",
            "duration": WINDOW,
            "sample_rate": SAMPLE_RATE,
            "seed": rng.randint(1, 2**31 - 1),
            "sources": [
                {"path": a["path"], "start": 0.0, "end": float(a["duration"])},
                {"synth": "silence", "duration": round(pause, 3)},
                {"path": b["path"], "start": 0.0, "end": float(b["duration"])},
            ],
            "transcript": (a["transcript"] + " " + b["transcript"]).strip(),
            "speaker": a["speaker"],
            "corpus": "librispeech-other",
            "pause_s": round(pause, 3),
        }
        rows.append(rec)

    # TTS-generated speech (espeak-ng), never seen in training
    tts_items = make_tts(rng, 16)
    for i, it in enumerate(tts_items, 1):
        rec = {
            "id": f"ood-tts-{i:04d}",
            "split": SPLIT,
            "label": "speech",
            "kind": "tts",
            "duration": max(it["duration"], 3.0),
            "sample_rate": SAMPLE_RATE,
            "seed": rng.randint(1, 2**31 - 1),
            "sources": [{"path": it["path"], "start": 0.0, "end": float(it["duration"])}],
            "transcript": it["transcript"],
            "speaker": it["speaker"],
            "corpus": "espeak-ng",
        }
        # keep short TTS as short (Whisper padding case); duration in recipe is the audio length
        rec["duration"] = float(it["duration"])
        rows.append(rec)

    rows.sort(key=lambda r: r["id"])
    # counts
    from collections import Counter
    labels = Counter(r["label"] for r in rows)
    kinds = Counter(r["kind"] for r in rows)
    write_jsonl(MANIFEST, rows)
    summary = {
        "seed": SEED + 17,
        "n": len(rows),
        "labels": dict(labels),
        "kinds": dict(kinds),
        "notes": (
            "OOD test. Speech from LibriSpeech test-other and dev-other (not used in the "
            "original splits), plus espeak-ng TTS. Non-speech from BigSoundBank (CC0), "
            "Kevin MacLeod / incompetech (CC BY 3.0, instrumental), Wikimedia Commons CC0 "
            "vocal music, and synthetic silence / very low-level hiss. No MUSAN, no "
            "keyboard pack, no train-clean-100/dev-clean/test-clean, no ESC-50 or other NC sets."
        ),
    }
    (ROOT / "results" / "ood_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("wrote", MANIFEST)


if __name__ == "__main__":
    sys.exit(main() or 0)
