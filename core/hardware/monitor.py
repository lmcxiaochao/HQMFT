"""Runtime GPU monitoring for memory and latency tracking."""

import time
from typing import Optional

import torch


class GPUMonitor:
    """Monitor GPU memory and compute utilization during inference/training."""

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self._peak_memory = 0.0

    def reset_peak_memory(self) -> None:
        """Reset peak memory tracking."""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        self._peak_memory = 0.0

    def get_current_memory_gb(self) -> float:
        """Get current GPU memory allocated in GB."""
        if not torch.cuda.is_available():
            return 0.0
        return torch.cuda.memory_allocated(self.device) / (1024 ** 3)

    def get_peak_memory_gb(self) -> float:
        """Get peak GPU memory allocated in GB."""
        if not torch.cuda.is_available():
            return 0.0
        return torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)

    def get_reserved_memory_gb(self) -> float:
        """Get total reserved GPU memory in GB."""
        if not torch.cuda.is_available():
            return 0.0
        return torch.cuda.memory_reserved(self.device) / (1024 ** 3)

    @torch.no_grad()
    def measure_inference_latency(
        self,
        model: torch.nn.Module,
        input_ids: torch.Tensor,
        n_warmup: int = 3,
        n_measure: int = 10,
    ) -> float:
        """Measure average inference latency in milliseconds.

        Args:
            model: Language model.
            input_ids: Input tensor of shape (batch_size, seq_len).
            n_warmup: Number of warmup iterations.
            n_measure: Number of measurement iterations.

        Returns:
            Average latency in milliseconds.
        """
        model.eval()
        input_ids = input_ids.to(self.device)

        # Warmup
        for _ in range(n_warmup):
            model(input_ids=input_ids)
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        # Measure
        times = []
        for _ in range(n_measure):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            model(input_ids=input_ids)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # Convert to ms

        return sum(times) / len(times)

    @torch.no_grad()
    def measure_tokens_per_second(
        self,
        model: torch.nn.Module,
        tokenizer,
        prompt: str = "The quick brown fox",
        max_new_tokens: int = 200,
        n_runs: int = 3,
    ) -> float:
        """Measure tokens per second (TPS) for generation.

        Args:
            model: Language model.
            tokenizer: Tokenizer.
            prompt: Text prompt.
            max_new_tokens: Number of tokens to generate.
            n_runs: Number of measurement runs.

        Returns:
            Average tokens per second.
        """
        model.eval()
        inputs = tokenizer(prompt, return_tensors="pt").to(self.device)

        tps_list = []
        for _ in range(n_runs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            n_generated = outputs.shape[1] - inputs["input_ids"].shape[1]
            tps = n_generated / elapsed if elapsed > 0 else 0
            tps_list.append(tps)

        return sum(tps_list) / len(tps_list)

    def summary(self) -> dict:
        """Return a summary of GPU memory usage."""
        return {
            "current_memory_gb": round(self.get_current_memory_gb(), 3),
            "peak_memory_gb": round(self.get_peak_memory_gb(), 3),
            "reserved_memory_gb": round(self.get_reserved_memory_gb(), 3),
        }
