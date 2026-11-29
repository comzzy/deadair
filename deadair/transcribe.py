from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from deadair.constants import HEUR_COMPRESSION, HEUR_LOGPROB, HEUR_NO_SPEECH, SAMPLE_RATE


@dataclass
class Seg:
    text: str
    start: float
    end: float
    no_speech_prob: float
    avg_logprob: float
    compression_ratio: float


@dataclass
class Transcript:
    text: str
    segments: list[Seg] = field(default_factory=list)
    duration: float = 0.0
    system: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _join(segs: list[Seg]) -> str:
    return " ".join(s.text.strip() for s in segs if s.text.strip()).strip()


def apply_heuristics(segs: list[Seg]) -> list[Seg]:
    kept = []
    for s in segs:
        if s.no_speech_prob > HEUR_NO_SPEECH:
            continue
        if s.avg_logprob < HEUR_LOGPROB:
            continue
        if s.compression_ratio > HEUR_COMPRESSION:
            continue
        kept.append(s)
    return kept


class WhisperEngine:
    def __init__(
        self,
        model_name: str = "tiny.en",
        device: str = "cpu",
        compute_type: str | None = None,
    ) -> None:
        from faster_whisper import WhisperModel

        if compute_type is None:
            compute_type = "int8" if device == "cpu" else "float16"
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.model = WhisperModel(model_name, device=device, compute_type=compute_type)

    def _decode(self, audio: np.ndarray, vad_filter: bool, raw: bool) -> list[Seg]:
        kwargs: dict[str, Any] = {
            "language": "en",
            "task": "transcribe",
            "beam_size": 1,
            "vad_filter": vad_filter,
            "condition_on_previous_text": False,
        }
        if raw:
            kwargs["compression_ratio_threshold"] = None
            kwargs["log_prob_threshold"] = None
            kwargs["no_speech_threshold"] = None
        segments, _info = self.model.transcribe(audio, **kwargs)
        out: list[Seg] = []
        for s in segments:
            out.append(
                Seg(
                    text=s.text or "",
                    start=float(s.start),
                    end=float(s.end),
                    no_speech_prob=float(s.no_speech_prob),
                    avg_logprob=float(s.avg_logprob),
                    compression_ratio=float(s.compression_ratio),
                )
            )
        return out

    def transcribe(self, audio: np.ndarray, system: str) -> Transcript:
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        duration = len(audio) / SAMPLE_RATE
        if system == "vanilla":
            segs = self._decode(audio, vad_filter=False, raw=True)
            return Transcript(text=_join(segs), segments=segs, duration=duration, system=system)
        if system == "vad":
            segs = self._decode(audio, vad_filter=True, raw=False)
            return Transcript(text=_join(segs), segments=segs, duration=duration, system=system)
        if system == "heuristics":
            segs = self._decode(audio, vad_filter=False, raw=True)
            kept = apply_heuristics(segs)
            return Transcript(text=_join(kept), segments=kept, duration=duration, system=system)
        raise ValueError(f"unknown system: {system}")
