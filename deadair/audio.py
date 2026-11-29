from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from deadair.constants import SAMPLE_RATE


def load_mono16k(path: str | Path, start: float | None = None, end: float | None = None) -> np.ndarray:
    path = str(path)
    info = sf.info(path)
    sr = info.samplerate
    if start is None and end is None:
        wav, sr = sf.read(path, always_2d=True, dtype="float32")
    else:
        start = 0.0 if start is None else start
        end = info.duration if end is None else end
        start = max(0.0, start)
        end = min(info.duration, max(start, end))
        frames = int(round((end - start) * sr))
        wav, sr = sf.read(
            path,
            start=int(round(start * sr)),
            frames=frames,
            always_2d=True,
            dtype="float32",
        )
    wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        t = torch.from_numpy(wav).unsqueeze(0)
        wav = torchaudio.functional.resample(t, sr, SAMPLE_RATE).squeeze(0).numpy()
    return np.ascontiguousarray(wav, dtype=np.float32)


def duration_seconds(path: str | Path) -> float:
    info = sf.info(str(path))
    return float(info.duration)


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def peak_normalize(x: np.ndarray, peak: float = 0.99) -> np.ndarray:
    m = np.max(np.abs(x)) if x.size else 0.0
    if m > peak:
        x = x * (peak / m)
    return x.astype(np.float32, copy=False)


def apply_gain_db(x: np.ndarray, gain_db: float) -> np.ndarray:
    if gain_db == 0:
        return x
    return (x * (10.0 ** (gain_db / 20.0))).astype(np.float32)


def scale_to_rms(x: np.ndarray, target_rms: float) -> np.ndarray:
    cur = rms(x)
    if cur < 1e-8:
        return x
    return (x * (target_rms / cur)).astype(np.float32)


def mix_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    n = len(speech)
    if len(noise) < n:
        reps = int(np.ceil(n / max(len(noise), 1)))
        noise = np.tile(noise, reps)
    noise = noise[:n]
    s = rms(speech)
    nrms = rms(noise)
    if nrms < 1e-8 or s < 1e-8:
        return peak_normalize(speech + noise)
    target = s / (10.0 ** (snr_db / 20.0))
    noise = noise * (target / nrms)
    return peak_normalize(speech + noise)


def colored_noise(num_samples: int, rng: np.random.Generator, beta: float) -> np.ndarray:
    """Gaussian noise with power spectral density proportional to 1/f^beta.
    beta=0 white, 1 pink, 2 brown."""
    n = int(num_samples)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = freqs[1] if freqs.size > 1 else 1.0
    phase = rng.uniform(0.0, 2.0 * np.pi, size=freqs.shape)
    mag = freqs ** (-beta / 2.0)
    mag[0] = 0.0
    spec = mag * np.exp(1j * phase)
    y = np.fft.irfft(spec, n=n).real
    scale = np.sqrt(np.mean(y * y)) + 1e-8
    return (y / scale).astype(np.float32)


def hum(num_samples: int, rng: np.random.Generator, f0: float = 60.0) -> np.ndarray:
    t = np.arange(num_samples, dtype=np.float64) / SAMPLE_RATE
    y = np.zeros(num_samples, dtype=np.float64)
    for k, amp in enumerate((1.0, 0.35, 0.18, 0.08), start=1):
        drift = rng.normal(0.0, 0.15)
        y += amp * np.sin(2 * np.pi * (f0 * k + drift) * t + rng.uniform(0, 2 * np.pi))
    y += 0.03 * rng.standard_normal(num_samples)
    scale = np.sqrt(np.mean(y * y)) + 1e-8
    return (y / scale).astype(np.float32)


def roomtone(num_samples: int, rng: np.random.Generator) -> np.ndarray:
    y = colored_noise(num_samples, rng, beta=2.0)
    # one-pole lowpass, cutoff roughly 300 Hz
    x = np.exp(-2.0 * np.pi * 300.0 / SAMPLE_RATE)
    out = np.empty_like(y)
    acc = 0.0
    for i, v in enumerate(y):
        acc = (1 - x) * v + x * acc
        out[i] = acc
    scale = np.sqrt(np.mean(out * out)) + 1e-8
    return (0.25 * out / scale).astype(np.float32)


def synthesize(kind: str, num_samples: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "silence":
        return np.zeros(num_samples, dtype=np.float32)
    if kind == "white":
        return rng.standard_normal(num_samples, dtype=np.float32)
    if kind == "pink":
        return colored_noise(num_samples, rng, 1.0)
    if kind == "brown":
        return colored_noise(num_samples, rng, 2.0)
    if kind == "hum":
        f0 = 50.0 if rng.random() < 0.5 else 60.0
        return hum(num_samples, rng, f0=f0)
    if kind == "roomtone":
        return roomtone(num_samples, rng)
    raise ValueError(f"unknown synth kind: {kind}")


def loop_to_length(x: np.ndarray, num_samples: int, rng: np.random.Generator | None = None) -> np.ndarray:
    if len(x) == 0:
        return np.zeros(num_samples, dtype=np.float32)
    if len(x) >= num_samples:
        off = 0 if rng is None else int(rng.integers(0, len(x) - num_samples + 1))
        return x[off : off + num_samples]
    reps = int(np.ceil(num_samples / len(x)))
    y = np.tile(x, reps)[:num_samples]
    return y.astype(np.float32, copy=False)
