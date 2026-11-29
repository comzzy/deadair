from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from jiwer import process_words

_PUNCT = re.compile(r"[^\w\s']+", re.UNICODE)
_SPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    t = text.lower().replace("’", "'")
    t = _PUNCT.sub(" ", t)
    t = _SPACE.sub(" ", t).strip()
    return t


def word_count(text: str) -> int:
    t = normalize_text(text)
    return 0 if not t else len(t.split())


def speech_scores(reference: str, hypothesis: str) -> dict[str, float]:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return {"wer": 0.0, "word_drop": 0.0, "n_ref": 0, "n_hyp": word_count(hyp), "deletions": 0}
    out = process_words(ref, hyp)
    n_ref = out.hits + out.substitutions + out.deletions
    drop = (out.deletions / n_ref) if n_ref else 0.0
    return {
        "wer": float(out.wer),
        "word_drop": float(drop),
        "n_ref": int(n_ref),
        "n_hyp": word_count(hyp),
        "deletions": int(out.deletions),
        "hits": int(out.hits),
        "substitutions": int(out.substitutions),
        "insertions": int(out.insertions),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """rows need: label, kind, duration, text, reference? or already scored."""
    non = [r for r in rows if r["label"] == "non_speech"]
    speech = [r for r in rows if r["label"] == "speech"]

    def hall(group: list[dict[str, Any]]) -> dict[str, float]:
        if not group:
            return {"n": 0, "hallucination_rate": None, "words_per_hour": None, "hours": 0.0}
        n_hall = sum(1 for r in group if word_count(r.get("text") or "") > 0)
        words = sum(word_count(r.get("text") or "") for r in group)
        hours = sum(float(r["duration"]) for r in group) / 3600.0
        return {
            "n": len(group),
            "hallucination_rate": n_hall / len(group),
            "invented_words": words,
            "hours": hours,
            "words_per_hour": (words / hours) if hours > 0 else None,
        }

    def wrd(group: list[dict[str, Any]]) -> dict[str, float]:
        if not group:
            return {"n": 0, "wer": None, "word_drop": None, "empty_rate": None}
        n_ref = sum(r["n_ref"] for r in group)
        # micro-average WER
        # each row should have hits/sub/del/ins if scored; fall back to weighted wer
        if all("hits" in r for r in group):
            hits = sum(r["hits"] for r in group)
            sub = sum(r["substitutions"] for r in group)
            delete = sum(r["deletions"] for r in group)
            ins = sum(r["insertions"] for r in group)
            denom = hits + sub + delete
            wer = ((sub + delete + ins) / denom) if denom else 0.0
            drop = (delete / denom) if denom else 0.0
        else:
            wer = sum(r["wer"] * r["n_ref"] for r in group) / n_ref if n_ref else 0.0
            drop = sum(r["word_drop"] * r["n_ref"] for r in group) / n_ref if n_ref else 0.0
        empty = sum(1 for r in group if word_count(r.get("text") or "") == 0) / len(group)
        return {
            "n": len(group),
            "wer": wer,
            "word_drop": drop,
            "empty_rate": empty,
            "n_ref_words": n_ref,
        }

    by_kind: dict[str, Any] = {}
    kinds = sorted({r["kind"] for r in rows})
    for k in kinds:
        g = [r for r in rows if r["kind"] == k]
        if g[0]["label"] == "non_speech":
            by_kind[k] = {"label": "non_speech", **hall(g)}
        else:
            by_kind[k] = {"label": "speech", **wrd(g)}

    quiet = [r for r in speech if r["kind"].startswith("quiet")]
    normal = [r for r in speech if r["kind"] in {"speech_normal", "speech_short"}]
    noisy = [r for r in speech if r["kind"].startswith("snr")]

    return {
        "n": len(rows),
        "non_speech": hall(non),
        "speech": wrd(speech),
        "speech_normal": wrd(normal),
        "speech_quiet": wrd(quiet),
        "speech_noisy": wrd(noisy),
        "by_kind": by_kind,
    }


def group_append() -> defaultdict:
    return defaultdict(list)
