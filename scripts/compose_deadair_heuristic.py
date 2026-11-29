#!/usr/bin/env python3
"""Build the DeadAir + heuristic results from an already-finished four-system eval.

Equivalent to running the guard and then the confidence heuristic: a clip is
empty if DeadAir p_speech < the val-tuned threshold (copied from the four-system
JSON, never retuned on test); otherwise the text is the heuristic system's
already-computed transcript. Writes a separate JSON and CSV so the original
four-system file is left unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deadair.evaluate import score_row
from deadair.metrics import summarize
from deadair.recipe import load_jsonl


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--four-system", type=Path, required=True, help="gpu_tiny_en.json from the main eval")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    four = json.loads(args.four_system.read_text(encoding="utf-8"))
    threshold = float(four["threshold"])
    stem = args.four_system.with_suffix("")
    deadair_csv = Path(str(stem) + "_deadair.csv")
    heur_csv = Path(str(stem) + "_heuristics.csv")
    if not deadair_csv.is_file() or not heur_csv.is_file():
        raise SystemExit(f"need {deadair_csv} and {heur_csv}")

    def load_csv(path: Path) -> dict[str, dict]:
        with open(path, newline="", encoding="utf-8") as f:
            return {r["id"]: r for r in csv.DictReader(f)}

    da = load_csv(deadair_csv)
    hz = load_csv(heur_csv)
    recipes = {r["id"]: r for r in load_jsonl(args.manifest)}

    fieldnames = [
        "id", "split", "label", "kind", "duration", "text", "reference",
        "n_hyp", "wer", "word_drop", "n_ref", "hits", "substitutions",
        "deletions", "insertions", "p_speech", "seconds",
    ]
    rows = []
    missing = []
    for rid, recipe in recipes.items():
        if rid not in da or rid not in hz:
            missing.append(rid)
            continue
        p_speech = da[rid].get("p_speech")
        p = float(p_speech) if p_speech not in (None, "", "None") else None
        if p is None:
            raise SystemExit(f"missing p_speech for {rid}")
        text = "" if p < threshold else (hz[rid].get("text") or "")
        rec = score_row(recipe, text)
        rec["p_speech"] = p
        rec["seconds"] = 0.0
        rows.append(rec)

    if missing:
        raise SystemExit(f"missing {len(missing)} ids, e.g. {missing[:5]}")

    csv_path = args.out.with_name(args.out.stem + "_deadair_heuristic.csv")
    # cleaner name if stem already ends with deadair_heuristic
    if args.out.stem.endswith("deadair_heuristic"):
        csv_path = args.out.with_suffix(".csv")
        # still prefer *_deadair_heuristic.csv next to the json
        csv_path = args.out.parent / f"{args.out.stem}.csv"

    csv_path = args.out.parent / "gpu_tiny_en_deadair_heuristic.csv"
    if "gpu_tiny_en" not in args.four_system.stem:
        csv_path = args.out.parent / f"{args.four_system.stem}_deadair_heuristic.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for rec in rows:
            w.writerow(rec)

    summary = summarize(rows)
    summary["csv"] = str(csv_path)
    out = {
        "label": "DeadAir + heuristic",
        "note": (
            "Fifth system, reported separately. Suppress the clip if DeadAir "
            "p_speech < the val-tuned threshold already chosen for the DeadAir-only "
            "system; otherwise use the confidence-heuristic transcript. Thresholds "
            "were not retuned on test. Built from the four-system per-clip files "
            "(equivalent to running the guard then the heuristic decoder)."
        ),
        "manifest": four.get("manifest"),
        "asr_model": four.get("asr_model"),
        "device": four.get("device"),
        "threshold": threshold,
        "threshold_source": str(args.four_system),
        "heuristics": four.get("heuristics"),
        "systems": {"deadair_heuristic": summary},
        "seed": four.get("seed"),
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    ns = summary.get("non_speech") or {}
    sp = summary.get("speech") or {}
    q = summary.get("speech_quiet") or {}
    print(f"wrote {args.out} and {csv_path}")
    print(
        f"deadair_heuristic: hall={ns.get('hallucination_rate')} "
        f"wph={ns.get('words_per_hour')} "
        f"wer={sp.get('wer')} drop={sp.get('word_drop')} "
        f"quiet_wer={q.get('wer')} quiet_drop={q.get('word_drop')}"
    )


if __name__ == "__main__":
    main()
