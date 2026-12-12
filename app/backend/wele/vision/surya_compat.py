"""Run surya-ocr 0.17.1 (written for transformers 4.x) on transformers 5.

transformers 5 no longer gives every ``PretrainedConfig`` the old token defaults (``pad_token_id`` and friends
were ``None``). Surya's own config classes read them, so the defaults are put back on those classes only, as
class attributes: a value a checkpoint's config sets still wins. Applied once, before Surya loads a model.
"""

from __future__ import annotations

import logging

log = logging.getLogger("wele.vision")

_TOKEN_DEFAULTS = {"pad_token_id": None, "bos_token_id": None, "eos_token_id": None}
_applied = False


def _config_classes() -> list[type]:
    import importlib

    found: list[type] = []
    for module_name in ("surya.common.surya.config", "surya.common.surya.decoder.config", "surya.common.surya.encoder.config",
                        "surya.detection.model.config", "surya.common.donut.encoder"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for value in vars(module).values():
            if isinstance(value, type) and value.__name__.endswith("Config") and value.__module__ == module.__name__:
                found.append(value)
    return found


def _default_rope(config, device=None, seq_len=None, **_):  # type: ignore[no-untyped-def]
    """transformers 4's ``_compute_default_rope_parameters`` (plain RoPE), which transformers 5 dropped."""
    import torch

    base = float(getattr(config, "rope_theta", None) or 10000.0)
    partial = float(getattr(config, "partial_rotary_factor", None) or 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
    return inv_freq, 1.0


def apply() -> None:
    global _applied
    if _applied:
        return
    for cls in _config_classes():
        for name, default in _TOKEN_DEFAULTS.items():
            if not hasattr(cls, name):
                setattr(cls, name, default)
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    ROPE_INIT_FUNCTIONS.setdefault("default", _default_rope)
    _post_init_surya_model()
    _real_rotary_frequencies()
    _applied = True


def repair_loaded(model: object) -> int:
    """After loading: transformers 5 re-allocates non-persistent buffers without filling them, so the decoder's
    rotary ``inv_freq`` buffer holds uninitialized memory. Copy back the frequencies computed at construction
    (``original_inv_freq``). Returns how many buffers were repaired."""
    import torch

    repaired = 0
    for module in model.modules():  # type: ignore[attr-defined]
        original = getattr(module, "original_inv_freq", None)
        current = getattr(module, "inv_freq", None)
        if isinstance(original, torch.Tensor) and isinstance(current, torch.Tensor) and original.shape == current.shape:
            with torch.no_grad():
                current.copy_(original.to(device=current.device, dtype=current.dtype))
            repaired += 1
    return repaired


def _real_rotary_frequencies() -> None:
    """transformers 5 builds models on the ``meta`` device and then loads the checkpoint. Surya's rotary embeddings
    compute ``inv_freq`` in ``__init__`` and it is not in the checkpoint, so it stayed a meta tensor. They are built
    on the CPU instead (the decoder's buffer still moves to the GPU with the model)."""
    import functools

    import torch
    from surya.common.surya.decoder import Qwen2RotaryEmbedding
    from surya.common.surya.encoder import Qwen2_5_VisionRotaryEmbedding

    for cls in (Qwen2RotaryEmbedding, Qwen2_5_VisionRotaryEmbedding):
        original = cls.__init__
        if getattr(original, "_wele_cpu", False):
            continue

        def make(original):  # type: ignore[no-untyped-def]
            @functools.wraps(original)
            def init(self, *args, **kwargs):  # type: ignore[no-untyped-def]
                with torch.device("cpu"):
                    original(self, *args, **kwargs)
            init._wele_cpu = True  # type: ignore[attr-defined]
            return init

        cls.__init__ = make(original)  # type: ignore[method-assign]


def _post_init_surya_model() -> None:
    """transformers 5 sets ``all_tied_weights_keys`` (and friends) in ``post_init()``, which Surya's top-level
    ``SuryaModel.__init__`` never calls. The weights are loaded after ``__init__``, so calling it is safe."""
    import functools

    from surya.common.surya import SuryaModel

    original = SuryaModel.__init__
    if getattr(original, "_wele_post_init", False):
        return
    # transformers 5 describes tied weights as {target: source} and ties them itself; Surya 0.17 used a list
    # and its own tie_weights() built on a helper transformers 5 removed.
    SuryaModel._tied_weights_keys = {"lm_head.weight": "embedder.token_embed.weight"}
    for name in ("tie_weights", "_tie_weights"):
        if name in vars(SuryaModel):
            delattr(SuryaModel, name)

    @functools.wraps(original)
    def init(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        original(self, *args, **kwargs)
        if not hasattr(self, "all_tied_weights_keys"):
            self.post_init()

    init._wele_post_init = True  # type: ignore[attr-defined]
    SuryaModel.__init__ = init  # type: ignore[method-assign]
