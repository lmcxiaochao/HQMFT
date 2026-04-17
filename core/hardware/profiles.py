"""Hardware specification profiles for heterogeneous devices.

Registry of hardware configurations used in the HQMFT paper:
- Cloud: A100 (40GB HBM2)
- Vehicle: RTX 4090 (24GB), RTX 4060 (8GB), Jetson Orin NX (8GB)
"""

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class HardwareProfile:
    """Hardware specification for a compute device."""

    name: str
    memory_gb: float          # Total GPU memory in GB
    cuda_cores: int           # Number of CUDA cores
    flops_tflops: float       # Peak FP16 TFLOPS
    bandwidth_gbps: float     # Memory bandwidth in GB/s
    compute_utilization: float  # Typical utilization factor (0-1)
    clock_freq_ghz: float     # GPU clock frequency in GHz

    @property
    def compute_freq_hz(self) -> float:
        """Return compute frequency in Hz."""
        return self.clock_freq_ghz * 1e9

    @property
    def flops_per_second(self) -> float:
        """Return peak FLOPS as a raw number."""
        return self.flops_tflops * 1e12

    @property
    def effective_flops(self) -> float:
        """Return effective FLOPS considering utilization."""
        return self.flops_per_second * self.compute_utilization


# Pre-defined hardware profiles from the paper (Table II)
HARDWARE_PROFILES: Dict[str, HardwareProfile] = {
    "a100": HardwareProfile(
        name="A100",
        memory_gb=40.0,
        cuda_cores=6912,
        flops_tflops=312.0,
        bandwidth_gbps=2039.0,
        compute_utilization=0.8,
        clock_freq_ghz=1.41,
    ),
    "rtx4090": HardwareProfile(
        name="RTX 4090",
        memory_gb=24.0,
        cuda_cores=16384,
        flops_tflops=82.6,
        bandwidth_gbps=1008.0,
        compute_utilization=0.7,
        clock_freq_ghz=2.52,
    ),
    "rtx4060": HardwareProfile(
        name="RTX 4060",
        memory_gb=8.0,
        cuda_cores=3072,
        flops_tflops=15.1,
        bandwidth_gbps=272.0,
        compute_utilization=0.7,
        clock_freq_ghz=2.46,
    ),
    "jetson_orin": HardwareProfile(
        name="Jetson Orin NX",
        memory_gb=8.0,
        cuda_cores=1024,
        flops_tflops=5.3,
        bandwidth_gbps=102.4,
        compute_utilization=0.6,
        clock_freq_ghz=2.7,
    ),
}


def get_profile(name: str) -> HardwareProfile:
    """Retrieve a hardware profile by name.

    Args:
        name: Hardware profile name (e.g., 'a100', 'rtx4090').

    Returns:
        HardwareProfile instance.

    Raises:
        ValueError: If the profile name is not found.
    """
    key = name.lower().replace(" ", "_").replace("-", "")
    # Try direct lookup and common aliases
    for k, v in HARDWARE_PROFILES.items():
        if key == k or key == k.replace("_", ""):
            return v
    raise ValueError(
        f"Unknown hardware profile '{name}'. "
        f"Available: {list(HARDWARE_PROFILES.keys())}"
    )


def create_custom_profile(
    name: str,
    memory_gb: float,
    flops_tflops: float,
    bandwidth_gbps: float,
    cuda_cores: int = 0,
    compute_utilization: float = 0.7,
    clock_freq_ghz: float = 1.0,
) -> HardwareProfile:
    """Create a custom hardware profile."""
    return HardwareProfile(
        name=name,
        memory_gb=memory_gb,
        cuda_cores=cuda_cores,
        flops_tflops=flops_tflops,
        bandwidth_gbps=bandwidth_gbps,
        compute_utilization=compute_utilization,
        clock_freq_ghz=clock_freq_ghz,
    )
