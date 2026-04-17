"""Timing utilities."""

import time


class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, name: str = ""):
        self.name = name
        self.elapsed = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start

    def __str__(self):
        if self.name:
            return f"[{self.name}] {self.elapsed:.2f}s"
        return f"{self.elapsed:.2f}s"


class StepTimer:
    """Accumulating timer that tracks average step time."""

    def __init__(self):
        self.total = 0.0
        self.count = 0

    def step(self, elapsed: float) -> None:
        self.total += elapsed
        self.count += 1

    @property
    def avg(self) -> float:
        return self.total / max(self.count, 1)

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0
