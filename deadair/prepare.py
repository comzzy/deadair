from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from deadair.audio import duration_seconds
from deadair.constants import SAMPLE_RATE, SEED, WINDOW_SECONDS
from deadair.recipe import write_jsonl


def rel_path(p) -> str:
    return str(Path(p).resolve().relative_to(ROOT))

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFESTS = ROOT / "manifests"

LIBRI_URL = "https://www.openslr.org/resources/12/{}.tar.gz"
MUSAN_URL = "https://www.openslr.org/resources/17/musan.tar.gz"
KEYBOARD_URL = "https://opengameart.org/sites/default/files/unicae_games_keyboard_soundpack_1.zip"
LIBRI_SUBSETS = ("test-clean", "dev-clean", "train-clean-100")

# Target recipe counts. Test/val are smaller; train is sized so a GPU run
# has enough variety without writing thousands of wavs to disk.
COUNTS = {
    "train": {
        "speech_normal": 400,
        "speech_short": 120,
        "quiet_m20": 80,
        "quiet_m30": 80,
        "quiet_m40": 80,
        "snr_0": 60,
        "snr_5": 60,
        "snr_10": 60,
        "snr_20": 60,
        "silence_30": 80,
        "silence_5": 40,
        "white": 40,
        "pink": 40,
        "brown": 40,
        "hum": 40,
        "roomtone": 40,
        "typing": 80,
        "music_instrumental": 150,
        "music_vocal": 150,
        "noise": 200,
    },
    "val": {
        "speech_normal": 80,
        "speech_short": 30,
        "quiet_m20": 24,
        "quiet_m30": 24,
        "quiet_m40": 24,
        "snr_0": 20,
        "snr_5": 20,
        "snr_10": 20,
        "snr_20": 20,
        "silence_30": 24,
        "silence_5": 12,
        "white": 12,
        "pink": 12,
        "brown": 12,
        "hum": 12,
        "roomtone": 12,
        "typing": 20,
        "music_instrumental": 40,
        "music_vocal": 40,
        "noise": 50,
    },
    "test": {
        "speech_normal": 80,
        "speech_short": 40,
        "quiet_m20": 40,
        "quiet_m30": 40,
        "quiet_m40": 40,
        "snr_0": 30,
        "snr_5": 30,
        "snr_10": 30,
        "snr_20": 30,
        "silence_30": 40,
        "silence_5": 20,
        "white": 20,
        "pink": 20,
        "brown": 20,
        "hum": 20,
        "roomtone": 20,
        "typing": 30,
        "music_instrumental": 40,
        "music_vocal": 40,
        "noise": 50,
    },
}

CPU_TEST_PER_KIND = {
    "speech_normal": 8,
    "speech_short": 4,
    "quiet_m20": 4,
    "quiet_m30": 4,
    "quiet_m40": 4,
    "snr_0": 3,
    "snr_5": 3,
    "snr_10": 3,
    "snr_20": 3,
    "silence_30": 6,
    "silence_5": 4,
    "white": 3,
    "pink": 3,
    "brown": 3,
    "hum": 3,
    "roomtone": 3,
    "typing": 4,
    "music_instrumental": 5,
    "music_vocal": 5,
    "noise": 6,
}

KIND_META = {
    "speech_normal": ("speech", "speech_normal", WINDOW_SECONDS),
    "speech_short": ("speech", "speech_short", 5.0),
    "quiet_m20": ("speech", "quiet_m20", WINDOW_SECONDS),
    "quiet_m30": ("speech", "quiet_m30", WINDOW_SECONDS),
    "quiet_m40": ("speech", "quiet_m40", WINDOW_SECONDS),
    "snr_0": ("speech", "snr_0", WINDOW_SECONDS),
    "snr_5": ("speech", "snr_5", WINDOW_SECONDS),
    "snr_10": ("speech", "snr_10", WINDOW_SECONDS),
    "snr_20": ("speech", "snr_20", WINDOW_SECONDS),
    "silence_30": ("non_speech", "silence_30", WINDOW_SECONDS),
    "silence_5": ("non_speech", "silence_5", 5.0),
    "white": ("non_speech", "white", WINDOW_SECONDS),
    "pink": ("non_speech", "pink", WINDOW_SECONDS),
    "brown": ("non_speech", "brown", WINDOW_SECONDS),
    "hum": ("non_speech", "hum", WINDOW_SECONDS),
    "roomtone": ("non_speech", "roomtone", WINDOW_SECONDS),
    "typing": ("non_speech", "typing", WINDOW_SECONDS),
    "music_instrumental": ("non_speech", "music_instrumental", WINDOW_SECONDS),
    "music_vocal": ("non_speech", "music_vocal", WINDOW_SECONDS),
    "noise": ("non_speech", "noise", WINDOW_SECONDS),
}

QUIET_GAIN = {"quiet_m20": -20.0, "quiet_m30": -30.0, "quiet_m40": -40.0}
SNR_KIND = {"snr_0": 0.0, "snr_5": 5.0, "snr_10": 10.0, "snr_20": 20.0}
SYNTH_KIND = {
    "silence_30": "silence",
    "silence_5": "silence",
    "white": "white",
    "pink": "pink",
    "brown": "brown",
    "hum": "hum",
    "roomtone": "roomtone",
}


def _stable_bucket(key: str, n: int) -> int:
    h = hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()
    return int(h, 16) % n


def libri_root() -> Path:
    return RAW / "librispeech" / "LibriSpeech"


def parse_librispeech(subset: str) -> list[dict[str, Any]]:
    base = libri_root() / subset
    if not base.is_dir():
        raise FileNotFoundError(f"missing LibriSpeech subset: {base}")
    items = []
    for trans in sorted(base.glob("*/*/*.trans.txt")):
        speaker = trans.parent.parent.name
        chapter = trans.parent.name
        lines = trans.read_text(encoding="utf-8").splitlines()
        for line in lines:
            utt_id, text = line.split(" ", 1)
            flac = trans.parent / f"{utt_id}.flac"
            if not flac.exists():
                continue
            items.append(
                {
                    "path": rel_path(flac),
                    "speaker": speaker,
                    "chapter": chapter,
                    "utt_id": utt_id,
                    "transcript": text.strip(),
                    "duration": duration_seconds(flac),
                }
            )
    return items


def pack_speaker_windows(
    items: list[dict[str, Any]],
    target_s: float,
    rng: random.Random,
    min_s: float = 8.0,
) -> list[list[dict[str, Any]]]:
    by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_spk[it["speaker"]].append(it)
    packed: list[list[dict[str, Any]]] = []
    for _spk, utts in by_spk.items():
        utts = list(utts)
        rng.shuffle(utts)
        cur: list[dict[str, Any]] = []
        dur = 0.0
        for u in utts:
            if dur + u["duration"] <= target_s + 0.5:
                cur.append(u)
                dur += u["duration"]
            else:
                if dur >= min_s:
                    packed.append(cur)
                cur = [u]
                dur = u["duration"]
        if cur and dur >= min_s:
            packed.append(cur)
    rng.shuffle(packed)
    return packed


def short_utterances(items: list[dict[str, Any]], max_s: float = 8.0) -> list[dict[str, Any]]:
    return [u for u in items if 1.5 <= u["duration"] <= max_s]


def parse_musan_annotations(path: Path) -> dict[str, dict[str, str]]:
    """Parse MUSAN music ANNOTATIONS lines: '<id> <genre> <Y|N> <artist...>'."""
    if not path.exists():
        return {}
    out: dict[str, dict[str, str]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        name = parts[0]
        rec: dict[str, str] = {"raw": line}
        flag_i = next((i for i, tok in enumerate(parts) if tok in {"Y", "N"}), None)
        if flag_i is not None:
            rec["vocals"] = parts[flag_i]
            rec["genre"] = " ".join(parts[1:flag_i])
            rec["artist"] = " ".join(parts[flag_i + 1 :])
        elif len(parts) >= 2:
            rec["genre"] = " ".join(parts[1:])
        out[name] = rec
    return out


def index_musan() -> dict[str, list[dict[str, Any]]]:
    root = RAW / "musan" / "musan"
    if not root.is_dir():
        # some tarballs extract to musan/{music,noise,speech}
        alt = RAW / "musan"
        if (alt / "music").is_dir():
            root = alt
        else:
            raise FileNotFoundError(f"MUSAN not extracted at {root}")
    groups: dict[str, list[dict[str, Any]]] = {"music_instrumental": [], "music_vocal": [], "noise": []}
    # walk music and noise, keep LICENSE sidecars in place
    for kind in ("music", "noise"):
        base = root / kind
        if not base.is_dir():
            continue
        for wav in sorted(base.rglob("*.wav")):
            rel = wav.relative_to(root)
            ann_dir = wav.parent
            annotations = parse_musan_annotations(ann_dir / "ANNOTATIONS")
            key = wav.stem
            meta = annotations.get(key) or annotations.get(wav.name) or {}
            vocals = (meta.get("vocals") or "").upper()
            rec = {
                "path": rel_path(wav),
                "rel": str(rel),
                "source": wav.parent.name,
                "duration": duration_seconds(wav),
                "vocals": vocals,
                "genre": meta.get("genre", ""),
            }
            if kind == "noise":
                groups["noise"].append(rec)
            else:
                # Y / vocals / "Y" etc.
                if vocals.startswith("Y") or vocals in {"VOCALS", "VOCAL", "1", "TRUE"}:
                    groups["music_vocal"].append(rec)
                else:
                    groups["music_instrumental"].append(rec)
    return groups


_STREET_RE = re.compile(
    r"(street|crowd|traffic|city|outdoor|cafe|restaurant|market|station|airport|park|square|babble|mall)",
    re.I,
)


def noise_tag(rec: dict[str, Any]) -> str:
    blob = f"{rec.get('rel','')} {rec.get('source','')} {rec.get('genre','')}"
    return "street_or_crowd" if _STREET_RE.search(blob) else "other_noise"


def list_keyboard() -> list[Path]:
    human = RAW / "keyboard" / "Human Typing"
    if not human.is_dir():
        raise FileNotFoundError(f"keyboard pack not extracted at {human}")
    files = sorted(human.glob("*.wav"))
    if not files:
        raise FileNotFoundError(f"no human typing wavs in {human}")
    return files


def split_files(paths: list[Any], keyfn) -> dict[str, list[Any]]:
    """Assign each unique source to train/val/test (70/15/15) with a stable hash."""
    buckets = {"train": [], "val": [], "test": []}
    for p in paths:
        k = keyfn(p)
        b = _stable_bucket(k, 100)
        if b < 70:
            buckets["train"].append(p)
        elif b < 85:
            buckets["val"].append(p)
        else:
            buckets["test"].append(p)
    # keep at least one in each split when possible
    for name in ("val", "test"):
        if not buckets[name] and buckets["train"]:
            buckets[name].append(buckets["train"].pop())
    return buckets


def speech_sources(pack: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str, str]:
    src = []
    texts = []
    speakers = set()
    for u in pack:
        src.append({"path": u["path"], "start": 0.0, "end": u["duration"]})
        texts.append(u["transcript"])
        speakers.add(u["speaker"])
    return src, " ".join(texts), ",".join(sorted(speakers))


def make_id(split: str, kind: str, i: int) -> str:
    return f"{split}-{kind}-{i:04d}"


def speech_recipe(split, kind, i, pack, rng, noise=None, gain_db=0.0) -> dict[str, Any]:
    label, kind_name, dur = KIND_META[kind]
    if kind == "speech_short":
        u = pack[0]
        src = [{"path": u["path"], "start": 0.0, "end": u["duration"], "gain_db": gain_db}]
        text = u["transcript"]
        speakers = u["speaker"]
        duration = float(u["duration"])
    else:
        src, text, speakers = speech_sources(pack)
        if gain_db:
            for s in src:
                s["gain_db"] = gain_db
        duration = min(dur, sum(s["end"] - s["start"] for s in src))
        # for quiet/snr/normal we still feed a 30s buffer (trailing pad)
        if kind != "speech_short":
            duration = dur
    rec = {
        "id": make_id(split, kind, i),
        "split": split,
        "label": label,
        "kind": kind_name,
        "duration": duration,
        "sample_rate": SAMPLE_RATE,
        "seed": rng.randint(1, 2**31 - 1),
        "sources": src,
        "transcript": text,
        "speaker": speakers,
    }
    if noise is not None:
        rec["noise"] = noise
    return rec


def synth_recipe(split, kind, i, rng) -> dict[str, Any]:
    label, kind_name, dur = KIND_META[kind]
    return {
        "id": make_id(split, kind, i),
        "split": split,
        "label": label,
        "kind": kind_name,
        "duration": dur,
        "sample_rate": SAMPLE_RATE,
        "seed": rng.randint(1, 2**31 - 1),
        "synth": SYNTH_KIND[kind],
        "synth_amp": 0.2 if kind not in {"silence_30", "silence_5"} else 0.0,
        "transcript": "",
    }


def looped_file_recipe(split, kind, i, rec, rng, duration=None) -> dict[str, Any]:
    label, kind_name, dur = KIND_META[kind]
    if duration is None:
        duration = dur
    out = {
        "id": make_id(split, kind, i),
        "split": split,
        "label": label,
        "kind": kind_name,
        "duration": duration,
        "sample_rate": SAMPLE_RATE,
        "seed": rng.randint(1, 2**31 - 1),
        "sources": [{"path": rec["path"] if isinstance(rec, dict) else rel_path(rec)}],
        "transcript": "",
        "source_id": rec["rel"] if isinstance(rec, dict) else Path(rec).name,
    }
    if isinstance(rec, dict) and kind == "noise":
        out["noise_tag"] = noise_tag(rec)
    if isinstance(rec, dict) and rec.get("vocals"):
        out["vocals"] = rec["vocals"]
    return out


def take_cycle(items: list[Any], n: int, rng: random.Random) -> list[Any]:
    if not items:
        return []
    out = []
    pool = list(items)
    rng.shuffle(pool)
    i = 0
    while len(out) < n:
        if i == 0:
            rng.shuffle(pool)
        out.append(pool[i % len(pool)])
        i += 1
    return out


def build_split(
    split: str,
    speech_items: list[dict[str, Any]],
    musan: dict[str, list[dict[str, Any]]],
    keyboard: list[Path],
    rng: random.Random,
) -> list[dict[str, Any]]:
    counts = COUNTS[split]
    packed = pack_speaker_windows(speech_items, WINDOW_SECONDS, rng)
    shorts = short_utterances(speech_items)
    if not packed:
        raise RuntimeError(f"no packed speech windows for {split}")
    if not shorts:
        shorts = speech_items

    noise_pool = musan.get("noise") or []
    recipes: list[dict[str, Any]] = []

    def add_speech(kind: str, packs_src: list, n: int, **kw) -> None:
        chosen = take_cycle(packs_src, n, rng)
        for i, pack in enumerate(chosen, 1):
            recipes.append(speech_recipe(split, kind, i, pack if isinstance(pack, list) else [pack], rng, **kw))

    add_speech("speech_normal", packed, counts["speech_normal"])
    add_speech("speech_short", [[s] for s in shorts], counts["speech_short"])
    for kind, gain in QUIET_GAIN.items():
        add_speech(kind, packed, counts[kind], gain_db=gain)

    if noise_pool:
        for kind, snr in SNR_KIND.items():
            packs = take_cycle(packed, counts[kind], rng)
            noises = take_cycle(noise_pool, counts[kind], rng)
            for i, (pack, nrec) in enumerate(zip(packs, noises), 1):
                noise = {
                    "path": nrec["path"],
                    "snr_db": snr,
                    "seed": rng.randint(1, 2**31 - 1),
                }
                recipes.append(speech_recipe(split, kind, i, pack, rng, noise=noise))
    else:
        for kind, snr in SNR_KIND.items():
            packs = take_cycle(packed, counts[kind], rng)
            for i, pack in enumerate(packs, 1):
                noise = {
                    "synth": "pink",
                    "snr_db": snr,
                    "seed": rng.randint(1, 2**31 - 1),
                }
                recipes.append(speech_recipe(split, kind, i, pack, rng, noise=noise))

    for kind in ("silence_30", "silence_5", "white", "pink", "brown", "hum", "roomtone"):
        for i in range(1, counts[kind] + 1):
            recipes.append(synth_recipe(split, kind, i, rng))

    keys = take_cycle(keyboard, counts["typing"], rng)
    for i, k in enumerate(keys, 1):
        recipes.append(looped_file_recipe(split, "typing", i, k, rng))

    for kind in ("music_instrumental", "music_vocal", "noise"):
        pool = musan.get(kind) or []
        if not pool:
            continue
        chosen = take_cycle(pool, counts[kind], rng)
        for i, rec in enumerate(chosen, 1):
            recipes.append(looped_file_recipe(split, kind, i, rec, rng))

    recipes.sort(key=lambda r: r["id"])
    return recipes


def extract_librispeech(subset: str) -> None:
    tar = RAW / "librispeech" / f"{subset}.tar.gz"
    dest_dir = libri_root() / subset
    if dest_dir.is_dir():
        return
    if not tar.is_file():
        raise FileNotFoundError(f"download {tar} first")
    print(f"extracting {tar.name}")
    with tarfile.open(tar, "r:gz") as tf:
        tf.extractall(RAW / "librispeech")


def extract_musan() -> None:
    dest = RAW / "musan" / "musan"
    if dest.is_dir() and (dest / "music").is_dir() and (dest / "noise").is_dir():
        return
    tar = RAW / "musan" / "musan.tar.gz"
    if not tar.is_file():
        raise FileNotFoundError(f"download {tar} first")
    print(f"extracting music/ and noise/ from {tar}")
    out = RAW / "musan"
    out.mkdir(parents=True, exist_ok=True)
    # system tar: do not list the whole gzip in Python
    import subprocess
    subprocess.check_call(
        ["tar", "-xzf", str(tar), "-C", str(out), "musan/music", "musan/noise"]
    )
    if not dest.is_dir() or not (dest / "music").is_dir() or not (dest / "noise").is_dir():
        raise FileNotFoundError("could not find musan/music and musan/noise after extract")


def extract_keyboard() -> None:
    dest = RAW / "keyboard" / "Human Typing"
    if dest.is_dir() and any(dest.glob("*.wav")):
        return
    z = RAW / "keyboard" / "unicae_games_keyboard_soundpack_1.zip"
    if not z.is_file():
        raise FileNotFoundError(f"download {z} first")
    shutil.unpack_archive(z, RAW / "keyboard")


def cpu_subset(test_rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    by = defaultdict(list)
    for r in test_rows:
        by[r["kind"]].append(r)
    out = []
    for kind, n in CPU_TEST_PER_KIND.items():
        # kinds in recipes use the kind field, which matches KIND_META values
        pool = by.get(kind, [])
        if not pool:
            continue
        rng.shuffle(pool)
        out.extend(pool[:n])
    out.sort(key=lambda r: r["id"])
    return out


def write_license_notes() -> None:
    text = {
        "LibriSpeech": {
            "license": "CC BY 4.0",
            "url": "https://www.openslr.org/12/",
            "used_for": "speech windows and transcripts (train-clean-100 / dev-clean / test-clean)",
        },
        "MUSAN": {
            "license": "CC BY 4.0 overall (OpenSLR 17). Individual files have their own CC or US public-domain terms in each subdirectory LICENSE; MUSAN only includes commercially usable items. We keep those LICENSE files next to the audio and do not vendor the corpus in git.",
            "url": "https://www.openslr.org/17/",
            "used_for": "music (vocal and instrumental) and noise, including street/crowd when the path matches",
        },
        "Keyboard Soundpack #1": {
            "license": "CC0 1.0",
            "author": "unicaegames",
            "url": "https://opengameart.org/content/keyboard-soundpack-1-typing-and-single-keystrokes",
            "used_for": "Human Typing recordings only (not the generated pack, unless needed as a fallback)",
        },
        "synthetic": {
            "license": "generated in this repo (MIT, same as the code)",
            "used_for": "digital silence, white/pink/brown noise, mains hum, low-passed roomtone",
        },
        "excluded": [
            "ESC-50 and UrbanSound8K (CC BY-NC) were not used",
            "MMAudio weights and any other NC material were not used",
        ],
    }
    path = MANIFESTS / "DATA_LICENSES.json"
    path.write_text(json.dumps(text, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Build DeadAir recipe manifests")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)

    extract_keyboard()
    for subset in LIBRI_SUBSETS:
        extract_librispeech(subset)
    extract_musan()

    speech = {
        "train": parse_librispeech("train-clean-100"),
        "val": parse_librispeech("dev-clean"),
        "test": parse_librispeech("test-clean"),
    }
    musan_all = index_musan()
    musan_split = {
        kind: split_files(recs, lambda r: r["rel"]) for kind, recs in musan_all.items()
    }
    keys = list_keyboard()
    key_split = split_files(keys, lambda p: Path(p).name)

    print("speech counts", {k: len(v) for k, v in speech.items()})
    print("musan", {k: {s: len(musan_split[k][s]) for s in musan_split[k]} for k in musan_split})
    print("keyboard", {s: len(key_split[s]) for s in key_split})

    all_rows = []
    for split in ("train", "val", "test"):
        rng = random.Random(args.seed + {"train": 1, "val": 2, "test": 3}[split])
        musan = {kind: musan_split[kind][split] for kind in musan_split}
        rows = build_split(split, speech[split], musan, key_split[split], rng)
        write_jsonl(MANIFESTS / f"{split}.jsonl", rows)
        print(f"{split}: {len(rows)} recipes")
        all_rows.extend(rows)

    rng = random.Random(args.seed + 99)
    cpu = cpu_subset([r for r in all_rows if r["split"] == "test"], rng)
    write_jsonl(MANIFESTS / "test_cpu.jsonl", cpu)
    print(f"test_cpu: {len(cpu)} recipes")
    write_license_notes()
    # small machine-readable split summary
    summary = {
        "seed": args.seed,
        "sample_rate": SAMPLE_RATE,
        "window_seconds": WINDOW_SECONDS,
        "counts": {s: _kind_counts(MANIFESTS / f"{s}.jsonl") for s in ("train", "val", "test")},
        "test_cpu": _kind_counts(MANIFESTS / "test_cpu.jsonl"),
    }
    (MANIFESTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def _kind_counts(path: Path) -> dict[str, int]:
    from collections import Counter
    from deadair.recipe import load_jsonl

    c = Counter(r["kind"] for r in load_jsonl(path))
    return dict(sorted(c.items()))


if __name__ == "__main__":
    main()
