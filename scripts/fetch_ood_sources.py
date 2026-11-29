#!/usr/bin/env python3
"""Download open-licence OOD audio (not used in DeadAir train/val/test).

ESC-50 / UrbanSound8K are CC BY-NC and are not used. Sources:
  BigSoundBank (Joseph SARDIN / others) — CC0 1.0
  Kevin MacLeod / incompetech.com — CC BY 3.0
  Wikimedia Commons files listed below — CC0 1.0 (as published on Commons)
LibriSpeech test-other / dev-other should already be extracted (CC BY 4.0).
"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ood"
UA = "DeadAirOOD/1.0 (research evaluation)"

BSB = {
    "rain": ["0740", "1019", "1289", "0124", "0464", "0555", "1293", "1295", "2679", "1290"],
    "traffic": ["0608", "0641", "0080", "0081", "0370", "1078", "1713", "2752", "0640", "0909"],
    "crowd": ["3515", "0108", "0130", "2728", "2729", "2968", "0825", "2486"],
    "fan": ["0032", "0078", "0079", "0126", "1032", "1232", "1233", "2434", "1471"],
    "applause": ["0019", "0020", "0021", "2363", "1765", "0812", "2479"],
    "roomtone": ["3203", "3204", "2388"],
}

# Kevin MacLeod, CC BY 3.0, instrumental
MACLEOD = [
    "Carefree.mp3",
    "Monkeys Spinning Monkeys.mp3",
    "Fluffing a Duck.mp3",
    "Sneaky Snitch.mp3",
    "Investigations.mp3",
    "Hidden Agenda.mp3",
    "Amazing Plan.mp3",
    "Easy Lemon.mp3",
    "Happy Boy Theme.mp3",
    "Midnight Tale.mp3",
    "Our Story Begins.mp3",
    "The Builder.mp3",
]

# Wikimedia Commons, CC0 singing / vocal music (not spoken pronunciation files)
COMMONS_VOCAL = [
    "Myra_Briggs_-_39_-_Voices_Love_it_All.ogg",
    "Demoiselle_Döner_-_04_-_Mais_vaincus.oga",
    "Demoiselle_Döner_-_05_-_Rien_na_vraiment_chang.oga",
    "Demoiselle_Döner_-_07_-_Enfin.oga",
    "St_joes_maundyThursday_kyrieEleison_2026.ogg",
    "Buddham_Saranam_Gacchami_-_Male_Voice,_with_Female_Chorus.oga",
    "Tuvan_Internationale_Vocal,_Self_Recorded.wav",
    "256277_the_sound_side_kids-chorus-singing-lebanese-national-anthem.ogg",
    "Jančiera.ogg",
    "Kanun_music_and_singing_during_the_5th_anniversary_of_Wikimedia_Armenia.ogg",
    "Anthem_of_the_Republic_of_the_Congo_(Vocal).ogg",
    "National_Anthem_of_Burkina_Faso_(Vocal).ogg",
    "Anthem_of_South_Ossetia_(vocal).ogg",
    "Himno_del_cantón_Portoviejo.ogg",
    "Fragmento_de_\"De_Curvo_Cuerpo\".wav",
]


def download(url: str, dest: Path, min_bytes: int = 20_000) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        return True
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            ctype = (resp.headers.get("content-type") or "").lower()
            if "html" in ctype:
                print("HTML not audio", url)
                return False
            with open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    f.write(chunk)
        if tmp.stat().st_size < min_bytes:
            tmp.unlink(missing_ok=True)
            print("too small", url, tmp.stat().st_size if tmp.exists() else 0)
            return False
        tmp.replace(dest)
        print("ok", dest.name, dest.stat().st_size)
        return True
    except Exception as e:
        tmp.unlink(missing_ok=True)
        print("FAIL", url, e)
        return False


def to_wav(src: Path, dest: Path) -> bool:
    if dest.is_file() and dest.stat().st_size > 1000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", str(src),
        "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
        str(dest),
    ]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if r.returncode != 0 or not dest.is_file():
        print("ffmpeg fail", src)
        return False
    return True


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    ledger = []

    for kind, ids in BSB.items():
        outdir = RAW / "bigsoundbank" / kind
        for sid in ids:
            url = f"https://bigsoundbank.com/UPLOAD/mp3/{sid}.mp3"
            mp3 = outdir / f"{sid}.mp3"
            wav = outdir / f"{sid}.wav"
            if download(url, mp3) and to_wav(mp3, wav):
                mp3.unlink(missing_ok=True)
                ledger.append({
                    "path": str(wav.relative_to(ROOT)),
                    "kind": kind,
                    "license": "CC0 1.0",
                    "source": "BigSoundBank",
                    "url": url,
                    "id": sid,
                })

    inst_dir = RAW / "music_instrumental"
    for name in MACLEOD:
        url = "https://incompetech.com/music/royalty-free/mp3-royaltyfree/" + urllib.parse.quote(name)
        stem = Path(name).stem.replace(" ", "_")
        mp3 = inst_dir / f"{stem}.mp3"
        wav = inst_dir / f"{stem}.wav"
        if download(url, mp3, min_bytes=50_000) and to_wav(mp3, wav):
            mp3.unlink(missing_ok=True)
            ledger.append({
                "path": str(wav.relative_to(ROOT)),
                "kind": "music_instrumental",
                "license": "CC BY 3.0",
                "source": "Kevin MacLeod, incompetech.com",
                "url": url,
                "title": name,
            })

    voc_dir = RAW / "music_vocal"
    for fn in COMMONS_VOCAL:
        url = "https://commons.wikimedia.org/wiki/Special:FilePath/" + urllib.parse.quote(fn)
        ext = Path(fn).suffix.lower() or ".bin"
        rawp = voc_dir / (fn.replace("/", "_").replace(" ", "_") + ext if not fn.endswith(ext) else fn.replace(" ", "_"))
        # keep a safe filename
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in fn)
        rawp = voc_dir / safe
        wav = voc_dir / (Path(safe).stem + ".wav")
        if download(url, rawp, min_bytes=20_000) and to_wav(rawp, wav):
            rawp.unlink(missing_ok=True)
            ledger.append({
                "path": str(wav.relative_to(ROOT)),
                "kind": "music_vocal",
                "license": "CC0 1.0",
                "source": "Wikimedia Commons",
                "url": url,
                "title": fn,
            })

    out = ROOT / "results" / "ood_licenses.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} n={len(ledger)}")
    kinds = {}
    for row in ledger:
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
    print("by kind", kinds)


if __name__ == "__main__":
    sys.exit(main() or 0)
