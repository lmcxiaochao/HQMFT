"""HQMFT Utilities."""

_LAZY_IMPORTS = {
    "set_seed": "utils.seed",
    "setup_logger": "utils.logger",
    "Timer": "utils.timer",
    "compute_perplexity": "utils.metrics",
    "compute_accuracy": "utils.metrics",
    "save_checkpoint": "utils.checkpoint",
    "load_checkpoint": "utils.checkpoint",
}


def __getattr__(name):
    if name in _LAZY_IMPORTS:
        module_path = _LAZY_IMPORTS[name]
        import importlib
        module = importlib.import_module(module_path)
        return getattr(module, name)
    raise AttributeError(f"module 'utils' has no attribute {name}")
