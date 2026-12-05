
# Minimal model registry, used as a fallback when timm isn't installed.
# The vision pipeline normally builds models via timm.models.create_model; the
# text families (src/models_text/*_txt.py) register through the same decorator so
# they work under either path. Previously this only stubbed register_model and
# had no create_model, which would break `from utility.registry import
# create_model` when timm is absent.

_MODEL_REGISTRY = {}


def register_model(func):
    """Register a model factory by its function name (mirrors timm's decorator)."""
    _MODEL_REGISTRY[func.__name__] = func
    return func


def create_model(name, **kwargs):
    """Build a registered model by name. timm's create_model accepts many extra
    kwargs (drop_rate, bn_*, etc.); the fallback forwards only what the factory
    accepts is the caller's responsibility -- text factories take num_classes,
    bottleneck_ratio, linear."""
    if name not in _MODEL_REGISTRY:
        raise ValueError(f"unknown model {name!r}; registered: {sorted(_MODEL_REGISTRY)}")
    return _MODEL_REGISTRY[name](**kwargs)
