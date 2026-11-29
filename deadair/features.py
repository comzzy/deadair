from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from deadair.constants import SAMPLE_RATE
from deadair.recipe import render

N_MELS_TINY = 80


class Encoder:
    """Frozen OpenAI Whisper encoder. Features are frame-level (T x D)."""

    def __init__(self, model_name: str = "tiny.en", device: str = "cpu") -> None:
        import whisper

        self.device = device
        self.model_name = model_name
        self.model = whisper.load_model(model_name, device=device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.n_mels = self.model.dims.n_mels
        self.n_state = self.model.dims.n_audio_state

    @torch.no_grad()
    def encode(self, audio: np.ndarray) -> np.ndarray:
        import whisper

        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        # whisper expects 16 kHz
        audio_t = torch.from_numpy(audio)
        if audio_t.dim() == 2:
            audio_t = audio_t.mean(0)
        mel = whisper.log_mel_spectrogram(audio_t, n_mels=self.n_mels)
        mel = whisper.pad_or_trim(mel, length=whisper.audio.N_FRAMES)
        enc = self.model.encoder(mel.unsqueeze(0).to(self.device))
        return enc.squeeze(0).cpu().numpy().astype(np.float32)


def downsample(frames: np.ndarray, every: int = 4) -> np.ndarray:
    if every <= 1:
        return frames
    return frames[::every]


def pool(frames: np.ndarray) -> np.ndarray:
    mean = frames.mean(axis=0)
    std = frames.std(axis=0)
    mx = frames.max(axis=0)
    return np.concatenate([mean, std, mx], axis=0).astype(np.float32)


def cache_path(cache_dir: Path, recipe_id: str) -> Path:
    return cache_dir / f"{recipe_id}.npy"


def encode_recipe(enc: Encoder, recipe: dict, cache_dir: Path | None, every: int = 4) -> np.ndarray:
    if cache_dir is not None:
        path = cache_path(cache_dir, recipe["id"])
        if path.exists():
            return np.load(path)
    audio = render(recipe)
    frames = enc.encode(audio)
    frames = downsample(frames, every)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_path(cache_dir, recipe["id"]), frames)
    return frames
