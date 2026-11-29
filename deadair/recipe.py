from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from deadair.audio import (
    apply_gain_db,
    load_mono16k,
    loop_to_length,
    mix_snr,
    peak_normalize,
    synthesize,
)
from deadair.constants import SAMPLE_RATE

ROOT = Path(__file__).resolve().parents[1]



def resolve_data_path(p: str | Path) -> Path:
    path = Path(p)
    if not path.is_absolute():
        return (ROOT / path).resolve()
    try:
        return (ROOT / path.relative_to(ROOT)).resolve()
    except ValueError:
        return path.resolve()


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def render(recipe: dict[str, Any]) -> np.ndarray:
    sr = int(recipe.get("sample_rate", SAMPLE_RATE))
    if sr != SAMPLE_RATE:
        raise ValueError(f"recipe sample_rate {sr} != {SAMPLE_RATE}")
    n = int(round(float(recipe["duration"]) * SAMPLE_RATE))
    rng = np.random.default_rng(int(recipe["seed"]))
    label = recipe["label"]

    if recipe.get("synth"):
        x = synthesize(recipe["synth"], n, rng)
        x = peak_normalize(x * float(recipe.get("synth_amp", 0.2)))
        return x.astype(np.float32)

    parts: list[np.ndarray] = []
    for src in recipe.get("sources") or []:
        if src.get("synth"):
            length = int(round(float(src.get("duration", recipe["duration"])) * SAMPLE_RATE))
            clip = synthesize(src["synth"], length, rng)
        else:
            clip = load_mono16k(resolve_data_path(src["path"]), src.get("start"), src.get("end"))
        gain = float(src.get("gain_db", 0.0))
        if gain:
            clip = apply_gain_db(clip, gain)
        parts.append(clip)

    if not parts:
        x = np.zeros(n, dtype=np.float32)
    elif label == "speech":
        x = np.concatenate(parts) if len(parts) > 1 else parts[0]
        if len(x) > n:
            x = x[:n]
        elif len(x) < n:
            # trailing pad, matching how Whisper pads short audio
            y = np.zeros(n, dtype=np.float32)
            y[: len(x)] = x
            x = y
    else:
        x = loop_to_length(np.concatenate(parts) if len(parts) > 1 else parts[0], n, rng)

    noise = recipe.get("noise")
    if noise is not None:
        if noise.get("synth"):
            nseg = synthesize(noise["synth"], n, np.random.default_rng(int(noise["seed"])))
        else:
            nseg = load_mono16k(resolve_data_path(noise["path"]), noise.get("start"), noise.get("end"))
            nseg = loop_to_length(nseg, n, np.random.default_rng(int(noise["seed"])))
        x = mix_snr(x, nseg, float(noise["snr_db"]))
    else:
        x = peak_normalize(x)
    return x.astype(np.float32)
