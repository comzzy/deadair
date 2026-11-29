#!/usr/bin/env python3
"""Build public/data/eval.json and optional public/clips/*.mp3 from a DeadAir results folder.

GPU test (default when gpu_tiny_en.json is present):

  python scripts/build-eval.py \
    --results /workspace/deadair/results \
    --summary gpu_tiny_en.json \
    --extra gpu_tiny_en_deadair_heuristic.json \
    --manifest /workspace/deadair/manifests/test.jsonl \
    --label "GPU test, 680 clips, RTX 3090"

The page reads one file, /data/eval.json. Tabs live in data.tabs. Adding an
out-of-distribution set means appending a tab (from results/ood_*.json) with
status "ready", systems, and clips — no frontend code change. A placeholder
"Unseen sounds" tab is written with status "coming" until that happens.

A system listed in extra_systems is shown as a labelled extra row, not mixed
into the ranked table. Adding DeadAir + heuristic is done that way.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEADAIR = Path("/workspace/deadair")
sys.path.insert(0, str(DEADAIR))

import re

_PUNCT = re.compile(r"[^\w\s']+", re.UNICODE)
_SPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    t = (text or "").lower().replace("’", "'")
    t = _PUNCT.sub(" ", t)
    t = _SPACE.sub(" ", t).strip()
    return t


def word_count(text: str) -> int:
    t = normalize_text(text)
    return 0 if not t else len(t.split())


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def render(recipe: dict):  # lazy, only used when encoding new audio
    from deadair.recipe import render as _render
    return _render(recipe)

KIND_LABELS = {
    "silence_30": "Silence, 30 s",
    "silence_5": "Silence, 5 s",
    "roomtone": "Room tone",
    "hum": "Mains hum",
    "white": "White noise",
    "pink": "Pink noise",
    "brown": "Brown noise",
    "typing": "Typing",
    "noise": "Noise",
    "music_instrumental": "Instrumental music",
    "music_vocal": "Vocal music",
    "speech_normal": "Speech",
    "speech_short": "Short speech",
    "quiet_m20": "Quiet speech, −20 dB",
    "quiet_m30": "Quiet speech, −30 dB",
    "quiet_m40": "Quiet speech, −40 dB",
    "snr_0": "Noisy speech, 0 dB SNR",
    "snr_5": "Noisy speech, 5 dB SNR",
    "snr_10": "Noisy speech, 10 dB SNR",
    "snr_20": "Noisy speech, 20 dB SNR",
    "applause": "Applause",
    "crowd": "Crowd",
    "fan": "Fan",
    "hiss_low": "Low hiss",
    "rain": "Rain",
    "traffic": "Traffic",
    "silence": "Silence",
    "speech_other": "Speech, other readers",
    "speech_pauses": "Speech with pauses",
    "tts": "espeak-ng TTS",
}

KIND_ORDER = list(KIND_LABELS.keys())

SYSTEM_META = {
    "vanilla": {
        "name": "Vanilla Whisper",
        "short": "Vanilla",
        "description": (
            "faster-whisper tiny.en with no VAD. The library’s no_speech, "
            "log_prob and compression_ratio skips are off, and "
            "condition_on_previous_text is false, so this is raw decoder output."
        ),
    },
    "vad": {
        "name": "Silero VAD",
        "short": "VAD",
        "description": (
            "The same Whisper model with faster-whisper’s built-in Silero "
            "vad_filter, and the library’s default segment thresholds left on."
        ),
    },
    "heuristics": {
        "name": "Confidence heuristic",
        "short": "Heuristic",
        "description": (
            "Raw decode, then drop a segment if no_speech_prob > 0.6 or "
            "avg_logprob < −1.0 or compression_ratio > 2.4. That OR rule is "
            "stricter than Whisper’s built-in AND of the first two."
        ),
    },
    "deadair": {
        "name": "DeadAir",
        "short": "DeadAir",
        "description": (
            "A small classifier on frozen Whisper-tiny.en encoder frames. "
            "If P(speech) is below a threshold chosen on the validation set, "
            "the transcript is empty; otherwise the clip is decoded like vanilla."
        ),
    },
    "deadair_heuristic": {
        "name": "DeadAir + heuristic",
        "short": "DeadAir+H",
        "description": (
            "A combined system, not a separately trained model. The clip is "
            "suppressed if DeadAir’s P(speech) is below the same validation-tuned "
            "threshold used for DeadAir alone; otherwise the confidence heuristic "
            "is applied to the raw decode. Thresholds were not retuned on test."
        ),
    },
}

METRIC_DEFS = [
    {
        "key": "hallucination_rate",
        "label": "Hallucination rate",
        "short": "Hallucination",
        "unit": "rate",
        "lower_is_better": True,
        "group": "non_speech",
        "help": "Share of non-speech clips whose normalized transcript still contains a word.",
    },
    {
        "key": "words_per_hour",
        "label": "Invented words/hour",
        "short": "Words/hour",
        "unit": "number",
        "digits": 0,
        "lower_is_better": True,
        "group": "non_speech",
        "help": "Word count of non-speech transcripts, scaled to one hour of non-speech audio.",
    },
    {
        "key": "wer",
        "label": "Speech WER",
        "short": "WER",
        "unit": "rate",
        "lower_is_better": True,
        "group": "speech",
        "help": "Micro-averaged word error rate on speech clips.",
    },
    {
        "key": "word_drop",
        "label": "Speech word-drop",
        "short": "Word-drop",
        "unit": "rate",
        "lower_is_better": True,
        "group": "speech",
        "help": "Deletions divided by reference words, on all speech clips.",
    },
    {
        "key": "quiet_word_drop",
        "label": "Quiet word-drop",
        "short": "Quiet drop",
        "unit": "rate",
        "lower_is_better": True,
        "group": "speech_quiet",
        "help": "Word-drop on the quiet-speech subset (gain −20 / −30 / −40 dB).",
    },
]

AUDIO_PRIORITY_ALL = {"silence_30", "silence_5", "typing"}
AUDIO_PRIORITY_SAMPLE = [
    "white",
    "pink",
    "hum",
    "brown",
    "roomtone",
    "noise",
    "music_instrumental",
    "music_vocal",
    "quiet_m40",
    "quiet_m30",
    "speech_normal",
    "speech_short",
    "snr_0",
]
AUDIO_SAMPLE_N = 8


def fnum(x):
    if x is None or x == "":
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def inum(x):
    v = fnum(x)
    return None if v is None else int(v)


def load_csv(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows[row["id"]] = row
    return rows


def find_summary(results: Path, explicit: str | None) -> tuple[Path | None, dict | None]:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = results / p
        return p, json.loads(p.read_text())
    for name in (
        "gpu_tiny_en.json",
        "gpu_baselines.json",
        "cpu_baselines.json",
        "results.json",
        "eval.json",
    ):
        p = results / name
        if p.exists() and name != "eval.json":
            return p, json.loads(p.read_text())
    return None, None


def csv_map_for(results: Path, prefix: str | None = None) -> dict[str, Path]:
    known = ["deadair_heuristic", "heuristics", "deadair", "vanilla", "vad"]
    found: dict[str, Path] = {}
    paths = sorted(results.glob("*.csv"))
    if prefix:
        paths = [p for p in paths if p.name.startswith(prefix)]
    for p in paths:
        stem = p.stem
        sid = None
        for key in known:
            if stem == key or stem.endswith("_" + key):
                sid = key
                break
        if sid is None:
            for prefix in ("cpu_baselines_", "gpu_baselines_", "gpu_tiny_en_", "baselines_", "results_"):
                if stem.startswith(prefix):
                    sid = stem[len(prefix) :]
                    break
            else:
                sid = stem
        if sid not in found:
            found[sid] = p
        else:
            # Prefer GPU per-system CSVs over the earlier CPU-slice files.
            oldp = found[sid]
            if "gpu" in p.name and "cpu" in oldp.name:
                found[sid] = p
    return found


def metrics_from_block(block: dict) -> dict:
    ns = block.get("non_speech") or {}
    sp = block.get("speech") or {}
    q = block.get("speech_quiet") or {}
    by_kind = {}
    for kind, b in (block.get("by_kind") or {}).items():
        entry = {"label": b.get("label"), "n": b.get("n")}
        if b.get("label") == "non_speech":
            entry["hallucination_rate"] = b.get("hallucination_rate")
            entry["invented_words"] = b.get("invented_words")
            entry["words_per_hour"] = b.get("words_per_hour")
            entry["hours"] = b.get("hours")
        else:
            entry["wer"] = b.get("wer")
            entry["word_drop"] = b.get("word_drop")
            entry["empty_rate"] = b.get("empty_rate")
            entry["n_ref_words"] = b.get("n_ref_words")
        by_kind[kind] = entry
    hall_n = None
    if ns.get("hallucination_rate") is not None and ns.get("n"):
        hall_n = int(round(float(ns["hallucination_rate"]) * int(ns["n"])))
    return {
        "hallucination_rate": ns.get("hallucination_rate"),
        "hallucinated": hall_n,
        "non_speech_n": ns.get("n"),
        "invented_words": ns.get("invented_words"),
        "non_speech_hours": ns.get("hours"),
        "words_per_hour": ns.get("words_per_hour"),
        "wer": sp.get("wer"),
        "word_drop": sp.get("word_drop"),
        "speech_n": sp.get("n"),
        "n_ref_words": sp.get("n_ref_words"),
        "empty_rate": sp.get("empty_rate"),
        "quiet_word_drop": q.get("word_drop"),
        "quiet_wer": q.get("wer"),
        "quiet_n": q.get("n"),
        "by_kind": by_kind,
    }


def block_for(summary: dict, sid: str) -> dict | None:
    nested = (summary.get("systems") or {}).get(sid)
    top = summary.get(sid)
    for cand in (nested, top):
        if isinstance(cand, dict) and "non_speech" in cand:
            return cand
    return None


def system_entry(sid: str, summary: dict | None, extra=False) -> dict:
    meta = SYSTEM_META.get(sid, {"name": sid, "short": sid, "description": ""})
    block = block_for(summary or {}, sid) if summary else None
    entry = {
        "id": sid,
        "name": meta["name"],
        "short": meta["short"],
        "description": meta["description"],
        "available": True,
        "metrics": metrics_from_block(block) if block else {},
    }
    if extra:
        entry["role"] = "combination"
        entry["extra_label"] = "Combined system"
    return entry


def attribution(recipe: dict, licenses: list[dict] | None = None) -> str:
    if recipe.get("synth"):
        return "Synthetic audio generated for this eval (MIT)."
    sources = recipe.get("sources") or []
    paths = " ".join(s.get("path") or "" for s in sources)
    noise = recipe.get("noise") or {}
    npath = str(noise.get("path") or "")
    all_paths = f"{paths} {npath}"
    low = all_paths.lower()
    bits = []
    # Per-file license match (needed for CC BY 3.0 credit).
    for lic in licenses or []:
        lp = (lic.get("path") or "")
        if lp and lp in all_paths:
            src = lic.get("source") or ""
            license_ = lic.get("license") or ""
            title = (lic.get("title") or "").removesuffix(".mp3").replace("_", " ")
            if "macleod" in src.lower() or "incompetech" in src.lower():
                track = title or Path(lp).stem
                bits.append(
                    f"“{track}” by Kevin MacLeod (incompetech.com), CC BY 3.0 "
                    f"(https://creativecommons.org/licenses/by/3.0/)"
                )
            elif title:
                bits.append(f"{src} — {title} ({license_})")
            else:
                bits.append(f"{src} ({license_})")
    if "test-other" in low or "dev-other" in low:
        bits.append("LibriSpeech test-other / dev-other, OpenSLR 12 (CC BY 4.0)")
    elif "librispeech" in low or "LibriSpeech" in all_paths:
        bits.append("LibriSpeech test-clean, OpenSLR 12 (CC BY 4.0)")
    if "musan" in low:
        bits.append("MUSAN, OpenSLR 17 (CC BY 4.0; per-file terms apply)")
    if "keyboard" in low:
        bits.append("Keyboard Soundpack #1, Human Typing, unicaegames (CC0 1.0)")
    if "bigsoundbank" in low and not any("BigSoundBank" in b for b in bits):
        bits.append("BigSoundBank (CC0 1.0)")
    if "wikimedia" in low or "commons.wikimedia" in low:
        if not any("Wikimedia" in b for b in bits):
            bits.append("Wikimedia Commons (CC0 1.0)")
    if recipe.get("kind") == "tts" or "espeak" in low:
        bits.append("Speech synthesized with espeak-ng")
    if recipe.get("kind") in {"silence", "hiss_low"} and not bits:
        bits.append("Synthetic audio generated for this eval (MIT)")
    # de-dupe, keep order
    seen = set()
    out = []
    for b in bits:
        if b not in seen:
            seen.add(b)
            out.append(b)
    if not out:
        return "Source audio as listed in the eval manifest."
    return "; ".join(out) + "."


def clip_system(row: dict) -> dict:
    text = row.get("text") or ""
    n_hyp = inum(row.get("n_hyp"))
    if n_hyp is None:
        n_hyp = word_count(text)
    out = {"text": text, "n_hyp": n_hyp}
    if row.get("label") == "non_speech":
        out["hallucinated"] = word_count(text) > 0
    else:
        out["hallucinated"] = False
        out["wer"] = fnum(row.get("wer"))
        out["word_drop"] = fnum(row.get("word_drop"))
        out["n_ref"] = inum(row.get("n_ref"))
        out["deletions"] = inum(row.get("deletions"))
        out["emptied"] = (n_hyp or 0) == 0
    if row.get("p_speech") not in (None, ""):
        out["p_speech"] = fnum(row["p_speech"])
    return out


def encode_mp3(wav_path: Path, mp3_path: Path) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "40k",
            str(mp3_path),
        ],
        check=True,
    )


def choose_audio_ids(clip_ids: list[str], recipes: dict, already: set[str]) -> set[str]:
    wanted = set(already)
    by_kind: dict[str, list[str]] = {}
    for cid in clip_ids:
        kind = (recipes.get(cid) or {}).get("kind")
        by_kind.setdefault(kind, []).append(cid)
    for kind in AUDIO_PRIORITY_ALL:
        for cid in by_kind.get(kind, []):
            wanted.add(cid)
    for kind in AUDIO_PRIORITY_SAMPLE:
        for cid in by_kind.get(kind, [])[:AUDIO_SAMPLE_N]:
            wanted.add(cid)
    # always keep already-rendered files that are in this eval
    for cid in already:
        if cid in recipes or cid in clip_ids:
            wanted.add(cid)
    return wanted


def method_notes(summary: dict | None, has_deadair: bool, extra_note: str | None) -> dict:
    threshold = None
    if summary and summary.get("threshold") is not None:
        threshold = summary["threshold"]
    t_txt = (
        f"On this run the chosen threshold was {threshold}. "
        if threshold is not None
        else ""
    )
    return {
        "threshold_rule": (
            "DeadAir’s threshold is chosen from 0.05, 0.10, …, 0.95. Candidates that "
            "keep word-drop on normal and short speech at or under 2% on the "
            "validation set are kept; among those, the code picks the lowest "
            "hallucination rate, then the lowest quiet word-drop, then the lowest "
            "normal word-drop. Ties keep the smallest t. "
            + t_txt
            + "That threshold was chosen on validation, not retuned on the test set."
        ),
        "hallucination": (
            "A non-speech clip counts as a hallucination if the transcript, after "
            "the same normalization used in training (lowercase, punctuation stripped), "
            "still contains at least one word."
        ),
        "vocal_music": (
            "Music with vocals is labelled non-speech. A lyric transcript is counted "
            "as a hallucination in that bucket, and those clips are also reported "
            "separately as vocal music."
        ),
        "in_distribution": (
            "The first tab uses the same source families as training. The second tab does not."
        ),
        "combination": (
            "DeadAir + heuristic is shown as an extra row, not a fifth trained model. "
            "The clip is dropped if DeadAir’s P(speech) is below the same validation "
            "threshold; otherwise the confidence heuristic is applied. Thresholds were "
            "not retuned on test."
        ),
        "out_of_distribution": (
            "The Unseen sounds tab uses sources that were not in training, validation, "
            "or the 680-clip test. The 0.05 threshold was not retuned on that set."
        ),
        "limits": (
            "Speech on the 680-clip tab is LibriSpeech test-clean: read audiobook "
            "English, not conversation. Quiet and noisy speech there are gain- and "
            "SNR-adjusted versions of that source. On that set, DeadAir’s speech WER "
            "matches vanilla because the guard did not change those speech transcripts. "
            "On the Unseen sounds tab, quiet word-drop is the −40 dB subset only. "
            "Figures are for Whisper-tiny.en on these two test sets. 0% hallucination "
            "is on these sets, not a general claim."
            if has_deadair
            else "DeadAir numbers belong in this file only when a scored system entry is present."
        ),
    }


MACLEOD_CREDIT = (
    "Music by Kevin MacLeod (incompetech.com), licensed under Creative Commons: "
    "By Attribution 3.0 License (https://creativecommons.org/licenses/by/3.0/)."
)

MACLEOD_TRACKS = [
    "Carefree",
    "Monkeys Spinning Monkeys",
    "Fluffing a Duck",
    "Sneaky Snitch",
    "Investigations",
    "Hidden Agenda",
    "Amazing Plan",
    "Easy Lemon",
    "Happy Boy Theme",
    "Midnight Tale",
    "Our Story Begins",
    "The Builder",
]


def load_ood_licenses(results: Path) -> list[dict]:
    p = results / "ood_licenses.json"
    if not p.exists():
        return []
    data = json.loads(p.read_text())
    return data if isinstance(data, list) else []


def merged_licenses(results: Path) -> list[dict]:
    licenses = [
        {"source": "LibriSpeech (OpenSLR 12)", "license": "CC BY 4.0", "url": "https://www.openslr.org/12/"},
        {
            "source": "MUSAN (OpenSLR 17)",
            "license": "CC BY 4.0 overall; per-file terms in each subdirectory LICENSE",
            "url": "https://www.openslr.org/17/",
        },
        {
            "source": "Keyboard Soundpack #1, Human Typing, unicaegames",
            "license": "CC0 1.0",
            "url": "https://opengameart.org/content/keyboard-soundpack-1-typing-and-single-keystrokes",
        },
        {"source": "Synthetic silence, coloured noise, hum, room tone, and low-level hiss", "license": "MIT (this project)"},
        {"source": "BigSoundBank", "license": "CC0 1.0", "url": "https://bigsoundbank.com/"},
        {
            "source": "Kevin MacLeod (incompetech.com)",
            "license": "CC BY 3.0",
            "url": "https://creativecommons.org/licenses/by/3.0/",
            "credit": MACLEOD_CREDIT + " Tracks: " + "; ".join(MACLEOD_TRACKS) + ".",
        },
        {
            "source": "Wikimedia Commons vocal music",
            "license": "CC0 1.0",
            "url": "https://commons.wikimedia.org/",
        },
        {
            "source": "espeak-ng text-to-speech",
            "license": "used to synthesize the TTS clips; software is GPL-3.0-or-later",
            "url": "https://github.com/espeak-ng/espeak-ng",
        },
    ]
    return licenses


def copy_ood_mp3(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(src.read_bytes())


def build_ood_tab(results: Path, args, already: set[str]) -> dict:
    summary_path = results / "ood_tiny_en.json"
    coming = {
        "id": "ood",
        "label": "Unseen sounds",
        "status": "coming",
        "note": (
            "A separate out-of-distribution test is coming. When results/ood_*.json "
            "is merged into this file as a tab with status “ready”, systems, and "
            "clips, this tab will light up with no frontend code change."
        ),
        "eval": None,
        "systems": [],
        "extra_systems": [],
        "clips": [],
    }
    if not summary_path.exists():
        return coming

    summary = json.loads(summary_path.read_text())
    csvs = csv_map_for(results, prefix="ood_tiny_en_")
    order = [k for k, v in (summary.get("systems") or {}).items() if isinstance(v, dict) and "non_speech" in v]
    if not order:
        order = [k for k in ["vanilla", "vad", "heuristics", "deadair"] if k in csvs]
    system_rows = {sid: load_csv(csvs[sid]) for sid in order if sid in csvs}
    if not system_rows:
        return coming

    manifest_path = Path(summary.get("manifest") or (DEADAIR / "manifests" / "ood.jsonl"))
    recipes = {r["id"]: r for r in load_jsonl(manifest_path)} if manifest_path.exists() else {}
    set_meta = {}
    set_path = results / "ood_summary.json"
    if set_path.exists():
        set_meta = json.loads(set_path.read_text())
    ood_licenses = load_ood_licenses(results)

    clip_ids = list(next(iter(system_rows.values())).keys())
    n = len(clip_ids)
    n_speech = sum(1 for i in clip_ids if (recipes.get(i) or system_rows[order[0]].get(i) or {}).get("label") == "speech")
    n_non = n - n_speech

    # Provided drill-down audio (already encoded) plus any already published ids.
    clip_dir = results / "ood_clips"
    index = []
    index_path = clip_dir / "index.json"
    if index_path.exists():
        raw = json.loads(index_path.read_text())
        index = raw if isinstance(raw, list) else raw.get("clips") or []
    index_by_id = {c["id"]: c for c in index if c.get("id")}
    audio_ids = set(index_by_id) | (already & set(clip_ids))

    args.clips.mkdir(parents=True, exist_ok=True)
    clips = []
    for cid in clip_ids:
        recipe = recipes.get(cid, {})
        base = None
        for sid in order:
            if cid in system_rows.get(sid, {}):
                base = system_rows[sid][cid]
                break
        kind = recipe.get("kind") or (base or {}).get("kind")
        label_c = recipe.get("label") or (base or {}).get("label")
        duration = float(recipe.get("duration") or (base or {}).get("duration") or 0)
        reference = recipe.get("transcript") or (base or {}).get("reference") or ""
        audio_rel = None
        mp3 = args.clips / f"{cid}.mp3"
        provided = None
        if cid in index_by_id:
            rel = index_by_id[cid].get("mp3") or ""
            cand = DEADAIR / rel if rel and not Path(rel).is_absolute() else Path(rel)
            if not rel:
                cand = clip_dir / f"{cid}.mp3"
            if cand.exists():
                provided = cand
            elif (clip_dir / f"{cid}.mp3").exists():
                provided = clip_dir / f"{cid}.mp3"
        if cid in audio_ids and not args.skip_audio:
            if provided and provided.exists():
                if not mp3.exists() or mp3.stat().st_size != provided.stat().st_size:
                    copy_ood_mp3(provided, mp3)
                audio_rel = f"clips/{cid}.mp3"
            elif mp3.exists():
                audio_rel = f"clips/{cid}.mp3"
        elif mp3.exists() and cid in audio_ids:
            audio_rel = f"clips/{cid}.mp3"

        sysmap = {}
        for sid in order:
            row = system_rows.get(sid, {}).get(cid)
            if row:
                sysmap[sid] = clip_system(row)

        flags = []
        da = sysmap.get("deadair") or {}
        if label_c == "speech" and da.get("emptied"):
            flags.append("deadair_miss")
        heur = sysmap.get("heuristics") or {}
        if label_c == "speech" and heur.get("emptied"):
            flags.append("heuristic_empty")

        why = (index_by_id.get(cid) or {}).get("why") or ""
        preview_gain_db = 0
        if kind in ("quiet_m20", "quiet_m30", "quiet_m40"):
            preview_gain_db = int(str(kind).split("_m")[-1])

        clips.append(
            {
                "id": cid,
                "kind": kind,
                "kind_label": KIND_LABELS.get(kind, kind),
                "label": label_c,
                "duration": duration,
                "audio": audio_rel,
                "preview_gain_db": preview_gain_db,
                "reference": reference,
                "attribution": attribution(recipe, ood_licenses) if recipe else "",
                "systems": sysmap,
                "flags": flags,
                "why": why,
            }
        )

    kinds_present = []
    seen = set()
    for k in KIND_ORDER:
        if any(c["kind"] == k for c in clips):
            kinds_present.append(k)
            seen.add(k)
    for c in clips:
        if c["kind"] not in seen:
            kinds_present.append(c["kind"])
            seen.add(c["kind"])

    miss = next((c for c in clips if "deadair_miss" in (c.get("flags") or [])), None)
    p_miss = None
    if miss:
        p_miss = ((miss.get("systems") or {}).get("deadair") or {}).get("p_speech")
    p_txt = f"{p_miss:.5f}" if isinstance(p_miss, float) else "0.04348"

    ranked = [system_entry(sid, summary) for sid in order]
    notes = (
        "Sources not used in training, validation, or the 680-clip test: "
        "LibriSpeech test-other and dev-other, espeak-ng TTS, BigSoundBank, "
        "Kevin MacLeod, Wikimedia Commons, and synthetic silence or hiss. "
        "Threshold 0.05, not retuned on this set. Speech WER is about 24% on "
        "every system here, against about 8% on the 680-clip test. Quiet "
        "word-drop is the −40 dB subset only."
    )

    eval_block = {
        "id": "ood-test",
        "label": f"{n} unseen clips, run on a rented RTX 3090",
        "date": args.date,
        "device": summary.get("device") or "cuda",
        "device_label": "RTX 3090",
        "asr_model": summary.get("asr_model") or "tiny.en",
        "n_clips": n,
        "n_speech": n_speech,
        "n_non_speech": n_non,
        "seed": set_meta.get("seed") or summary.get("seed") or 2026,
        "manifest": str(manifest_path),
        "threshold": summary.get("threshold"),
        "notes": notes,
        "also_see": {"tab": "in-distribution", "label": "680-clip test"},
        "default_clip": (miss or {}).get("id") or "ood-snr_0-0007",
    }
    callout = None
    if miss:
        callout = {
            "kicker": "Where DeadAir missed",
            "clip": miss["id"],
            "text": (
                f"DeadAir emptied {miss['id']} (speech mixed with rain at 0 dB SNR). "
                f"P(speech) was {p_txt}, just under the 0.05 threshold, so the "
                "transcript was discarded. Vanilla also garbled this clip. The "
                "confidence heuristic emptied it and also emptied ood-snr_0-0008."
            ),
        }

    return {
        "id": "ood",
        "label": "Unseen sounds",
        "status": "ready",
        "eval": eval_block,
        "systems": ranked,
        "extra_systems": [],
        "kind_order": kinds_present,
        "kind_labels": {k: KIND_LABELS.get(k, k) for k in kinds_present},
        "clips": clips,
        "callout": callout,
    }



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=DEADAIR / "results")
    ap.add_argument("--summary", default=None, help="Summary JSON filename in --results, or a path")
    ap.add_argument("--extra", action="append", default=[], help="Extra-system summary JSON (repeatable)")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--date", default="2026-11-29")
    ap.add_argument("--out", type=Path, default=ROOT / "public" / "data" / "eval.json")
    ap.add_argument("--clips", type=Path, default=ROOT / "public" / "clips")
    ap.add_argument("--skip-audio", action="store_true")
    args = ap.parse_args()

    results = args.results
    # Auto-pick GPU extra if present and none given
    if not args.extra:
        auto = results / "gpu_tiny_en_deadair_heuristic.json"
        if auto.exists():
            args.extra = [str(auto)]
    if args.summary is None and (results / "gpu_tiny_en.json").exists():
        args.summary = "gpu_tiny_en.json"

    summary_path, summary = find_summary(results, args.summary)
    gpu_csvs = csv_map_for(results, prefix="gpu_tiny_en_")
    csvs = gpu_csvs if gpu_csvs else csv_map_for(results)
    if summary and isinstance(summary.get("systems"), dict):
        order = [k for k, v in summary["systems"].items() if isinstance(v, dict) and "non_speech" in v]
    else:
        order = [k for k in ["vanilla", "vad", "heuristics", "deadair"] if k in csvs]
    extra_sids = []
    extra_summaries = {}
    extra_note = None
    for raw in args.extra:
        p = Path(raw)
        if not p.is_absolute():
            p = results / p
        ex = json.loads(p.read_text())
        extra_note = ex.get("note") or extra_note
        sids = []
        if isinstance(ex.get("systems"), dict):
            sids = list(ex["systems"].keys())
        for sid in sids:
            if sid not in extra_sids:
                extra_sids.append(sid)
                extra_summaries[sid] = ex
    # Keep extra systems out of the main ranked order
    order = [s for s in order if s not in extra_sids]
    if not order:
        sys.exit(f"no ranked systems found in {results}")

    manifest_path = args.manifest
    if manifest_path is None:
        if summary and summary.get("manifest"):
            manifest_path = Path(summary["manifest"])
        else:
            manifest_path = DEADAIR / "manifests" / "test.jsonl"
    recipes = {r["id"]: r for r in load_jsonl(manifest_path)}

    all_sids = order + extra_sids
    system_rows = {sid: load_csv(csvs[sid]) for sid in all_sids if sid in csvs}
    clip_ids = []
    for sid in order:
        if sid in system_rows:
            clip_ids = list(system_rows[sid].keys())
            break
    if not clip_ids:
        clip_ids = list(recipes.keys())

    def lab(i):
        if i in recipes:
            return recipes[i]["label"]
        for sid in order:
            if i in system_rows.get(sid, {}):
                return system_rows[sid][i]["label"]
        return ""

    n = len(clip_ids)
    n_speech = sum(1 for i in clip_ids if lab(i) == "speech")
    n_non = n - n_speech

    if args.label:
        label = args.label
    elif n >= 200:
        label = f"{n} test clips, run on a rented RTX 3090"
    elif n <= 100:
        label = f"CPU slice, {n} clips"
    else:
        label = f"Eval, {n} clips"

    ranked = [system_entry(sid, summary) for sid in order]
    extras = [system_entry(sid, extra_summaries.get(sid), extra=True) for sid in extra_sids]

    already = {p.stem for p in args.clips.glob("*.mp3")}
    audio_ids = set()
    if not args.skip_audio:
        audio_ids = choose_audio_ids(clip_ids, recipes, already & set(clip_ids))
    else:
        audio_ids = already & set(clip_ids)

    args.clips.mkdir(parents=True, exist_ok=True)
    clips = []
    failed_audio = []
    rendered = 0
    for i, cid in enumerate(clip_ids):
        recipe = recipes.get(cid, {})
        base = None
        for sid in all_sids:
            if cid in system_rows.get(sid, {}):
                base = system_rows[sid][cid]
                break
        kind = recipe.get("kind") or (base or {}).get("kind")
        label_c = recipe.get("label") or (base or {}).get("label")
        duration = float(recipe.get("duration") or (base or {}).get("duration") or 0)
        reference = recipe.get("transcript") or (base or {}).get("reference") or ""
        audio_rel = None
        mp3 = args.clips / f"{cid}.mp3"
        if cid in audio_ids and recipe and not args.skip_audio and not mp3.exists():
            try:
                import soundfile as sf

                x = render(recipe)
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp_path = Path(tmp.name)
                try:
                    sf.write(tmp_path, x, 16000, subtype="PCM_16")
                    encode_mp3(tmp_path, mp3)
                finally:
                    tmp_path.unlink(missing_ok=True)
                audio_rel = f"clips/{cid}.mp3"
                rendered += 1
            except Exception as exc:  # noqa: BLE001
                failed_audio.append((cid, str(exc)))
        elif mp3.exists() and cid in audio_ids:
            audio_rel = f"clips/{cid}.mp3"

        sysmap = {}
        for sid in all_sids:
            row = system_rows.get(sid, {}).get(cid)
            if row:
                sysmap[sid] = clip_system(row)
        preview_gain_db = 0
        if kind in ("quiet_m20", "quiet_m30", "quiet_m40"):
            preview_gain_db = int(kind.split("_m")[-1])

        clips.append(
            {
                "id": cid,
                "kind": kind,
                "kind_label": KIND_LABELS.get(kind, kind),
                "label": label_c,
                "duration": duration,
                "audio": audio_rel,
                "preview_gain_db": preview_gain_db,
                "reference": reference,
                "attribution": attribution(recipe) if recipe else "",
                "systems": sysmap,
            }
        )
        if (i + 1) % 50 == 0:
            print(f"clips {i+1}/{len(clip_ids)} (new audio {rendered})", flush=True)

    kinds_present = []
    seen = set()
    for k in KIND_ORDER:
        if any(c["kind"] == k for c in clips):
            kinds_present.append(k)
            seen.add(k)
    for c in clips:
        if c["kind"] not in seen:
            kinds_present.append(c["kind"])
            seen.add(c["kind"])

    device = (summary or {}).get("device") or "cuda"
    eval_block = {
        "id": "gpu-test" if n >= 200 else "cpu-slice",
        "label": label,
        "date": args.date,
        "device": device,
        "device_label": "RTX 3090" if "3090" in label or n >= 200 else device,
        "asr_model": (summary or {}).get("asr_model") or "tiny.en",
        "n_clips": n,
        "n_speech": n_speech,
        "n_non_speech": n_non,
        "seed": (summary or {}).get("seed") or 2026,
        "manifest": str(manifest_path),
        "threshold": (summary or {}).get("threshold"),
        "notes": (
            "Clips from the same source families as training: LibriSpeech, MUSAN, "
            "the typing pack, and synthetic silence, hum, and noise."
        ),
        "also_see": {"tab": "ood", "label": "Unseen sounds"},
    }

    tab = {
        "id": "in-distribution",
        "label": "In-distribution",
        "status": "ready",
        "eval": eval_block,
        "systems": ranked,
        "extra_systems": extras,
        "kind_order": kinds_present,
        "kind_labels": {k: KIND_LABELS.get(k, k) for k in kinds_present},
        "clips": clips,
    }
    ood_tab = build_ood_tab(results, args, already={p.stem for p in args.clips.glob("*.mp3")})

    eval_doc = {
        "metrics": METRIC_DEFS,
        "default_sort": "hallucination_rate",
        "tabs": [tab, ood_tab],
        "method": method_notes(summary, "deadair" in order, extra_note),
        "licenses": merged_licenses(results),
        "reused": (
            "Reused: Whisper-tiny.en (OpenAI), Silero VAD, LibriSpeech, MUSAN. "
            "Unseen-set instrumental music by Kevin MacLeod (incompetech.com), licensed "
            "under Creative Commons: By Attribution 3.0 License "
            "(https://creativecommons.org/licenses/by/3.0/)."
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(eval_doc, ensure_ascii=True, indent=2) + "\n")
    n_audio = sum(1 for c in clips if c["audio"])
    ood_n = len(ood_tab.get("clips") or [])
    ood_audio = sum(1 for c in (ood_tab.get("clips") or []) if c.get("audio"))
    print(
        f"wrote {args.out} (in-dist {n} clips, {len(order)} ranked, {len(extras)} extra, "
        f"{n_audio} with audio, {rendered} newly encoded; ood {ood_tab.get('status')} "
        f"{ood_n} clips, {ood_audio} with audio)"
    )
    if failed_audio:
        print(f"{len(failed_audio)} clips failed to render:")
        for cid, err in failed_audio:
            print(f"  {cid}: {err}")


if __name__ == "__main__":
    main()
