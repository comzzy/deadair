from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class TimeBudget:
    seconds: float
    started: float = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.started = time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def remaining(self) -> float:
        return self.seconds - self.elapsed()

    def expired(self) -> bool:
        return self.remaining() <= 0

    def check(self, step: str) -> None:
        if self.expired():
            raise TimeoutError(
                f"time budget of {self.seconds:.0f}s exhausted at step: {step} "
                f"(elapsed {self.elapsed():.0f}s)"
            )
