"""HQMFT Core Module."""


def __getattr__(name):
    if name == "HQCSQuantizer":
        from core.cloud.hqcs import HQCSQuantizer
        return HQCSQuantizer
    elif name == "ZOKCFinetuner":
        from core.vehicle.zo_kc import ZOKCFinetuner
        return ZOKCFinetuner
    raise AttributeError(f"module 'core' has no attribute {name}")
