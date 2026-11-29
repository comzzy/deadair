from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from deadair.budget import TimeBudget
from deadair.constants import HEUR_COMPRESSION, HEUR_LOGPROB, HEUR_NO_SPEECH, SEED
from deadair.features import Encoder, encode_recipe
from deadair.metrics import speech_scores, summarize, word_count
from deadair.model import DeadAirTemporal, pad_batch
from deadair.recipe import load_jsonl, render
from deadair.train import load_guard
from deadair.transcribe import WhisperEngine

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def guard_prob(model: DeadAirTemporal, frames: np.ndarray, device: torch.device) -> float:
    x, mask = pad_batch([frames], device)
    logit = model(x, mask)[0]
    return float(torch.sigmoid(logit).item())


def score_row(recipe: dict, text: str) -> dict:
    row = {
        "id": recipe["id"],
        "split": recipe["split"],
        "label": recipe["label"],
        "kind": recipe["kind"],
        "duration": recipe["duration"],
        "text": text,
        "reference": recipe.get("transcript") or "",
        "n_hyp": word_count(text),
    }
    if recipe["label"] == "speech":
        row.update(speech_scores(row["reference"], text))
    else:
        row.update({"wer": None, "word_drop": None, "n_ref": 0})
    return row


def tune_threshold(rows: list[dict], probs: dict[str, float]) -> float:
    """Pick t (suppress if p < t) on a scored list of val recipes with vanilla text.

    We don't re-transcribe: for each t, DeadAir text is empty if p<t else vanilla text.
    Candidates are 0.05, 0.10, ..., 0.95. First keep those with normal/short-speech
    word-drop <= 2% (or all candidates if none qualify). Among the remainder, pick
    the lowest hallucination rate, then the lowest quiet word-drop, then the lowest
    normal word-drop. Ties keep the smallest t, because candidates are sorted
    ascending and the sort is stable.
    """
    candidates = [i / 100 for i in range(5, 96, 5)]
    speech_normal = [r for r in rows if r["kind"] in {"speech_normal", "speech_short"}]
    quiet = [r for r in rows if r["kind"].startswith("quiet")]
    non = [r for r in rows if r["label"] == "non_speech"]

    def metrics_at(t: float) -> dict:
        def apply(r):
            p = probs[r["id"]]
            return "" if p < t else (r.get("text") or "")

        def drop(group):
            if not group:
                return 0.0
            scored = [speech_scores(g["reference"], apply(g)) for g in group]
            n_ref = sum(s["n_ref"] for s in scored)
            if not n_ref:
                return 0.0
            return sum(s["deletions"] for s in scored) / n_ref

        hall = 0.0
        if non:
            hall = sum(1 for r in non if word_count(apply(r)) > 0) / len(non)
        return {"t": t, "normal_drop": drop(speech_normal), "quiet_drop": drop(quiet), "hall": hall}

    measured = [metrics_at(t) for t in candidates]
    # first keep those with normal_drop <= 0.02, else the lowest normal_drop
    ok = [m for m in measured if m["normal_drop"] <= 0.02]
    pool = ok if ok else measured
    pool.sort(key=lambda m: (m["hall"], m["quiet_drop"], m["normal_drop"]))
    return pool[0]["t"]


def evaluate_system(
    name: str,
    recipes: list[dict],
    engine: WhisperEngine | None,
    guard: tuple[DeadAirTemporal, dict, Encoder] | None,
    threshold: float,
    cache_dir: Path | None,
    budget: TimeBudget | None,
    csv_path: Path,
    resume: bool,
) -> list[dict]:
    done = {}
    if resume and csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            for rec in csv.DictReader(f):
                done[rec["id"]] = rec
    fieldnames = [
        "id",
        "split",
        "label",
        "kind",
        "duration",
        "text",
        "reference",
        "n_hyp",
        "wer",
        "word_drop",
        "n_ref",
        "hits",
        "substitutions",
        "deletions",
        "insertions",
        "p_speech",
        "seconds",
    ]
    write_header = not (resume and csv_path.exists())
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(csv_path, "a" if resume and csv_path.exists() else "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            w.writeheader()
        for i, recipe in enumerate(recipes, 1):
            if budget is not None:
                budget.check(f"{name} {i}/{len(recipes)}")
            if recipe["id"] in done:
                rec = done[recipe["id"]]
                # restore numeric
                for k in ("duration", "n_hyp", "wer", "word_drop", "n_ref", "hits", "substitutions", "deletions", "insertions", "p_speech", "seconds"):
                    if rec.get(k) in (None, "", "None"):
                        rec[k] = None
                    else:
                        try:
                            rec[k] = float(rec[k]) if k in {"duration", "wer", "word_drop", "p_speech", "seconds"} else int(float(rec[k]))
                        except (TypeError, ValueError):
                            pass
                rows.append(rec)
                continue
            t0 = time.time()
            audio = render(recipe)
            p_speech = None
            if name in {"deadair", "deadair_heuristic"}:
                assert guard is not None
                model, meta, enc = guard
                frames = encode_recipe(enc, recipe, cache_dir, every=int(meta.get("every", 4)))
                p_speech = guard_prob(model, frames, next(model.parameters()).device)
                if p_speech < threshold:
                    text = ""
                else:
                    assert engine is not None
                    # DeadAir alone transcribes with vanilla settings.
                    # DeadAir + heuristic: same guard, then drop segments the
                    # confidence heuristic would drop. Thresholds are the
                    # val-tuned DeadAir t and the fixed heuristic constants.
                    decode_as = "heuristics" if name == "deadair_heuristic" else "vanilla"
                    text = engine.transcribe(audio, decode_as).text
            else:
                assert engine is not None
                text = engine.transcribe(audio, name).text
            rec = score_row(recipe, text)
            rec["p_speech"] = p_speech
            rec["seconds"] = time.time() - t0
            w.writerow(rec)
            f.flush()
            rows.append(rec)
            if i % 10 == 0 or i == len(recipes):
                print(f"  {name} {i}/{len(recipes)}", flush=True)
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--systems", default="vanilla,vad,heuristics")
    p.add_argument("--model", default="tiny.en")
    p.add_argument("--device", default="cpu")
    p.add_argument("--compute-type", default="")
    p.add_argument("--guard", type=Path, default=None)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--tune-manifest", type=Path, default=None, help="val recipes used to pick a threshold")
    p.add_argument("--cache", type=Path, default=ROOT / "data" / "features" / "tiny_en")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--time-budget", type=float, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-items", type=int, default=0)
    args = p.parse_args(argv)

    recipes = load_jsonl(args.manifest)
    if args.max_items:
        recipes = recipes[: args.max_items]
    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    budget = TimeBudget(args.time_budget) if args.time_budget > 0 else None
    compute = args.compute_type or None

    needs_guard = any(s in {"deadair", "deadair_heuristic"} for s in systems)
    engine = None
    if any(s != "deadair" for s in systems) or needs_guard:
        engine = WhisperEngine(args.model, device=args.device, compute_type=compute)

    guard = None
    threshold = args.threshold if args.threshold is not None else 0.5
    if needs_guard:
        if args.guard is None:
            raise SystemExit("--guard is required when evaluating deadair")
        model, meta = load_guard(args.guard, device=args.device)
        enc = Encoder(meta.get("encoder", "tiny.en"), device=args.device)
        guard = (model, meta, enc)
        if args.threshold is None and args.tune_manifest is not None:
            print("tuning threshold on", args.tune_manifest)
            tune_rows_recipes = load_jsonl(args.tune_manifest)
            # get vanilla transcripts + probs
            vanilla_rows = []
            probs = {}
            for i, r in enumerate(tune_rows_recipes, 1):
                if budget is not None:
                    budget.check(f"tune {i}")
                audio = render(r)
                text = engine.transcribe(audio, "vanilla").text
                rec = score_row(r, text)
                vanilla_rows.append(rec)
                frames = encode_recipe(enc, r, args.cache, every=int(meta.get("every", 4)))
                probs[r["id"]] = guard_prob(model, frames, next(model.parameters()).device)
                if i % 10 == 0:
                    print(f"  tune {i}/{len(tune_rows_recipes)}", flush=True)
            threshold = tune_threshold(vanilla_rows, probs)
            print(f"chosen threshold={threshold:.2f}")
        elif args.threshold is None:
            threshold = float(meta.get("threshold", 0.5))

    results = {
        "manifest": str(args.manifest),
        "asr_model": args.model,
        "device": args.device,
        "systems": {},
        "threshold": threshold,
        "heuristics": {
            "no_speech_prob": HEUR_NO_SPEECH,
            "avg_logprob": HEUR_LOGPROB,
            "compression_ratio": HEUR_COMPRESSION,
            "rule": "drop segment if any of the three fires",
        },
        "vanilla": {
            "vad_filter": False,
            "condition_on_previous_text": False,
            "thresholds": "disabled (raw decoder output)",
        },
        "vad": {
            "vad_filter": True,
            "backend": "faster-whisper Silero VAD",
            "condition_on_previous_text": False,
            "segment_thresholds": "library defaults",
        },
        "deadair_heuristic": {
            "label": "DeadAir + heuristic",
            "rule": "suppress the clip if DeadAir p_speech < val-tuned threshold; otherwise decode raw and drop any segment the confidence heuristic flags",
            "threshold_source": "same val-tuned DeadAir threshold as the DeadAir-only system; heuristic constants are fixed and not retuned on test",
        },
        "seed": SEED,
    }
    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in systems:
        print(f"system {name}", flush=True)
        csv_path = out_dir / f"{args.out.stem}_{name}.csv"
        rows = evaluate_system(
            name,
            recipes,
            engine,
            guard,
            threshold,
            args.cache,
            budget,
            csv_path,
            args.resume,
        )
        results["systems"][name] = summarize(rows)
        results["systems"][name]["csv"] = str(csv_path)

    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    for name, s in results["systems"].items():
        ns = s.get("non_speech") or {}
        sp = s.get("speech") or {}
        q = s.get("speech_quiet") or {}
        print(
            f"{name}: hall={ns.get('hallucination_rate')} "
            f"wph={ns.get('words_per_hour')} "
            f"wer={sp.get('wer')} drop={sp.get('word_drop')} "
            f"quiet_wer={q.get('wer')} quiet_drop={q.get('word_drop')}"
        )


if __name__ == "__main__":
    main()
