"""
HQMFT - Hardware-Aware Mixed-Precision Quantization and Memory-Efficient
Zeroth-Order Fine-Tuning for In-vehicle Deployment of LLM.

Global configuration defaults and model/hardware registries.
"""

# Supported models and their HuggingFace identifiers
MODEL_REGISTRY = {
    "llama2-7b": "meta-llama/Llama-2-7b-hf",
    "llama3-8b": "meta-llama/Meta-Llama-3-8B",
    "opt-6.7b": "facebook/opt-6.7b",
}

# Supported hardware profiles
HARDWARE_REGISTRY = {
    "a100": "configs/hardware/a100.yaml",
    "rtx4090": "configs/hardware/rtx4090.yaml",
    "rtx4060": "configs/hardware/rtx4060.yaml",
    "jetson_orin": "configs/hardware/jetson_orin.yaml",
}

# Default quantization candidate bit-widths
DEFAULT_CANDIDATE_BITS = [2, 3, 4, 6, 8]

# Default GPTQ group size
DEFAULT_GROUP_SIZE = 128

# Default calibration settings
DEFAULT_CALIB_SAMPLES = 128
DEFAULT_CALIB_SEQ_LEN = 512
