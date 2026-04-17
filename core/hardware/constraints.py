"""Hardware constraint computation from paper equations (Eq. 13-21).

Memory Constraint:
    M_param = 12 * L * h^2 * p                        (Eq. 13)
    M_kv    = 2 * p * h * L * (len_in + len_out)       (Eq. 14)
    M_total = M_param + M_kv <= M_v                    (Eq. 15-16)

Latency Constraint:
    F1 = 8*h^2*(len_in+1) + 4*h*len_in^2
         + 4*(len_in*len_out + 0.5*len_out^2)*h        (Eq. 17)
    F2 = 16*h^2*len_in + 16*h^2                        (Eq. 18)
    F_total = F1 + F2 + 2*h*V*len_in                   (Eq. 19)
    T_total = F_total / (f_v * U_compute) <= T_v       (Eq. 20-21)
"""

from typing import Tuple

from core.hardware.profiles import HardwareProfile


def compute_memory_params(
    num_layers: int,
    hidden_size: int,
    avg_bits: float,
) -> float:
    """Compute memory for model parameters (Eq. 13).

    M_param = 12 * L * h^2 * p (in bits, converted to GB).
    """
    bits_total = 12 * num_layers * (hidden_size ** 2) * avg_bits
    bytes_total = bits_total / 8
    gb = bytes_total / (1024 ** 3)
    return gb


def compute_memory_kv_cache(
    num_layers: int,
    hidden_size: int,
    avg_bits: float,
    input_seq_len: int,
    output_seq_len: int,
) -> float:
    """Compute KV cache memory (Eq. 14).

    M_kv = 2 * p * h * L * (len_in + len_out) (in bits, converted to GB).
    """
    bits_total = (
        2 * avg_bits * hidden_size * num_layers * (input_seq_len + output_seq_len)
    )
    bytes_total = bits_total / 8
    gb = bytes_total / (1024 ** 3)
    return gb


def compute_total_memory(
    num_layers: int,
    hidden_size: int,
    avg_bits: float,
    input_seq_len: int = 512,
    output_seq_len: int = 512,
) -> float:
    """Compute total inference memory (Eq. 15): M_total = M_param + M_kv."""
    m_param = compute_memory_params(num_layers, hidden_size, avg_bits)
    m_kv = compute_memory_kv_cache(
        num_layers, hidden_size, avg_bits, input_seq_len, output_seq_len
    )
    return m_param + m_kv


def compute_mha_flops(
    hidden_size: int,
    input_seq_len: int,
    output_seq_len: int,
) -> float:
    """Compute FLOPs for multi-head attention (Eq. 17).

    F1 = 8*h^2*(len_in+1) + 4*h*len_in^2
         + 4*(len_in*len_out + 0.5*len_out^2)*h
    """
    h = hidden_size
    s_in = input_seq_len
    s_out = output_seq_len

    f1 = (
        8 * (h ** 2) * (s_in + 1)
        + 4 * h * (s_in ** 2)
        + 4 * (s_in * s_out + 0.5 * (s_out ** 2)) * h
    )
    return f1


def compute_ffn_flops(
    hidden_size: int,
    input_seq_len: int,
) -> float:
    """Compute FLOPs for feed-forward network (Eq. 18).

    F2 = 16 * h^2 * len_in + 16 * h^2
    """
    h = hidden_size
    f2 = 16 * (h ** 2) * input_seq_len + 16 * (h ** 2)
    return f2


def compute_total_flops(
    num_layers: int,
    hidden_size: int,
    vocab_size: int,
    input_seq_len: int = 512,
    output_seq_len: int = 512,
) -> float:
    """Compute total FLOPs for one inference (Eq. 19).

    F_total = L * (F1 + F2) + 2 * h * V * len_in
    """
    f1 = compute_mha_flops(hidden_size, input_seq_len, output_seq_len)
    f2 = compute_ffn_flops(hidden_size, input_seq_len)
    f_per_layer = f1 + f2
    f_embedding = 2 * hidden_size * vocab_size * input_seq_len
    f_total = num_layers * f_per_layer + f_embedding
    return f_total


def compute_inference_latency(
    total_flops: float,
    hw_profile: HardwareProfile,
) -> float:
    """Compute inference latency in milliseconds (Eq. 20).

    T_total = F_total / (f_v * U_compute)
    """
    effective_flops = hw_profile.effective_flops
    if effective_flops <= 0:
        return float("inf")
    latency_seconds = total_flops / effective_flops
    return latency_seconds * 1000  # Convert to ms


def check_memory_feasibility(
    num_layers: int,
    hidden_size: int,
    avg_bits: float,
    max_memory_gb: float,
    input_seq_len: int = 512,
    output_seq_len: int = 512,
) -> Tuple[bool, float]:
    """Check if model fits within memory constraint (Eq. 16).

    Returns:
        (is_feasible, total_memory_gb)
    """
    m_total = compute_total_memory(
        num_layers, hidden_size, avg_bits, input_seq_len, output_seq_len
    )
    return m_total <= max_memory_gb, m_total


def check_latency_feasibility(
    num_layers: int,
    hidden_size: int,
    vocab_size: int,
    hw_profile: HardwareProfile,
    max_latency_ms: float,
    input_seq_len: int = 512,
    output_seq_len: int = 512,
) -> Tuple[bool, float]:
    """Check if inference latency is within constraint (Eq. 21).

    Returns:
        (is_feasible, latency_ms)
    """
    f_total = compute_total_flops(
        num_layers, hidden_size, vocab_size, input_seq_len, output_seq_len
    )
    latency_ms = compute_inference_latency(f_total, hw_profile)
    return latency_ms <= max_latency_ms, latency_ms


def check_feasibility(
    num_layers: int,
    hidden_size: int,
    vocab_size: int,
    avg_bits: float,
    hw_profile: HardwareProfile,
    max_memory_gb: float,
    max_latency_ms: float,
    input_seq_len: int = 512,
    output_seq_len: int = 512,
) -> Tuple[bool, float, float]:
    """Check both memory and latency feasibility.

    Returns:
        (is_feasible, total_memory_gb, latency_ms)
    """
    mem_ok, mem_gb = check_memory_feasibility(
        num_layers, hidden_size, avg_bits, max_memory_gb,
        input_seq_len, output_seq_len,
    )
    lat_ok, lat_ms = check_latency_feasibility(
        num_layers, hidden_size, vocab_size, hw_profile, max_latency_ms,
        input_seq_len, output_seq_len,
    )
    return (mem_ok and lat_ok), mem_gb, lat_ms
