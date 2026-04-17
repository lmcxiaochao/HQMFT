from setuptools import setup, find_packages

setup(
    name="hqmft",
    version="1.0.0",
    description=(
        "Hardware-Aware Mixed-Precision Quantization and Memory-Efficient "
        "Zeroth-Order Fine-Tuning for In-vehicle Deployment of LLM"
    ),
    author="Chunlin Li, Mengchao Lei, Yong Zhang, Shaohua Wan",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=[
        "torch>=2.1.0",
        "transformers>=4.36.0",
        "accelerate>=0.25.0",
        "safetensors>=0.4.0",
        "auto-gptq>=0.6.0",
        "datasets>=2.16.0",
        "omegaconf>=2.3.0",
        "pyyaml>=6.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "tqdm>=4.66.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "pynvml>=11.5.0",
        "psutil>=5.9.0",
        "huggingface-hub>=0.20.0",
        "sentencepiece>=0.1.99",
    ],
    entry_points={
        "console_scripts": [
            "hqmft=run:main",
        ],
    },
)
