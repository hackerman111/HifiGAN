from importlib import import_module


def __getattr__(name):
    modules = {
        "NISQAMetric": "NISQA",
        "NORESQAMOSMetric": "NORESQA_MOS",
        "UTMOSMetric": "UTMOS",
        "WVMOSMetric": "WVMOS",
    }
    if name not in modules:
        raise AttributeError(name)
    return getattr(import_module(f"{__name__}.{modules[name]}"), name)
