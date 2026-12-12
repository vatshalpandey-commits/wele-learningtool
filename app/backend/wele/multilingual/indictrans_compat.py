"""Run IndicTrans2's remote code (written for transformers 4.32) on transformers 5.

* ``configuration_indictrans.py`` imports ``transformers.onnx`` (removed in transformers 5) only to define an ONNX
  export config that WeLe never uses. A stand-in module with those names is installed when the real one is missing.
* After loading, the sinusoidal position tables (non-persistent buffers) must be recomputed:
  :func:`wele.multilingual.translation.repair_positional_tables`.

Applied once, before the first IndicTrans2 load.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from typing import Any

_applied = False


class _OnnxConfigStub:
    """Only subclassed by IndicTransOnnxConfig, which nothing instantiates."""

    default_fixed_batch = 2
    default_fixed_sequence = 8

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError("ONNX export of IndicTrans2 is not supported on transformers 5")


class _OnnxSeq2SeqConfigWithPastStub(_OnnxConfigStub):
    pass


def _compute_effective_axis_dimension(dimension: int, fixed_dimension: int, num_token_to_add: int = 0) -> int:
    if dimension <= 0:
        dimension = fixed_dimension
    return dimension - num_token_to_add


def model_class(path: object) -> Any:
    """``IndicTransForConditionalGeneration`` from the checkpoint's own code, patched for transformers 5:
    ``post_init()`` now calls ``tie_weights(recompute_mapping=...)``, which the old signature rejects. IndicTrans2
    does not share its input and output embeddings (``share_decoder_input_output_embed`` is false), so the patched
    method only ties them when the config asks, as before."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    apply()
    cls: Any = get_class_from_dynamic_module("modeling_indictrans.IndicTransForConditionalGeneration", str(path),
                                        local_files_only=True)
    if not getattr(cls.tie_weights, "_wele_patched", False):
        def tie_weights(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            if self.config.share_decoder_input_output_embed:
                self._tie_or_clone_weights(self.model.decoder.embed_tokens, self.lm_head)

        tie_weights._wele_patched = True  # type: ignore[attr-defined]
        cls.tie_weights = tie_weights
    if not getattr(cls.forward, "_wele_patched", False):
        cls.forward = _legacy_cache_forward(cls.forward)
        original_reorder = cls.__dict__.get("_reorder_cache")

        def reorder(past_key_values, beam_idx):  # type: ignore[no-untyped-def]
            if isinstance(past_key_values, _legacy_box_class()):
                past_key_values.reorder_cache(beam_idx)
                return past_key_values
            if original_reorder is not None:
                return original_reorder.__func__(past_key_values, beam_idx)  # type: ignore[union-attr]
            return past_key_values

        cls._reorder_cache = staticmethod(reorder)
    return cls


def _legacy_box_class() -> Any:
    """An ``EncoderDecoderCache`` that carries IndicTrans2's tuple cache (one ``(k, v, cross_k, cross_v)`` per layer).
    transformers 5's ``generate`` hands the model a cache object, and reorders it between beam steps through
    ``reorder_cache``; IndicTrans2's code indexes the cache as nested tuples."""
    global _LegacyBox
    if _LegacyBox is None:
        from transformers.cache_utils import DynamicCache, EncoderDecoderCache

        class LegacyBox(EncoderDecoderCache):  # type: ignore[misc]
            def __init__(self, legacy: tuple) -> None:  # type: ignore[type-arg]
                super().__init__(DynamicCache(), DynamicCache())
                self.legacy = legacy

            def get_seq_length(self, layer_idx: int = 0) -> int:
                return int(self.legacy[0][0].shape[2]) if self.legacy else 0

            def reorder_cache(self, beam_idx):  # type: ignore[no-untyped-def]
                self.legacy = tuple(tuple(state.index_select(0, beam_idx.to(state.device)) for state in layer)
                                    for layer in self.legacy)

        _LegacyBox = LegacyBox
    return _LegacyBox


_LegacyBox: type | None = None


def _legacy_cache_forward(forward):  # type: ignore[no-untyped-def]
    import functools

    @functools.wraps(forward)
    def wrapped(self, *args, past_key_values=None, **kwargs):  # type: ignore[no-untyped-def]
        from transformers.cache_utils import Cache

        box = _legacy_box_class()
        if isinstance(past_key_values, box):
            past_key_values = past_key_values.legacy
        elif isinstance(past_key_values, Cache):
            past_key_values = None if past_key_values.get_seq_length() == 0 else past_key_values
        out = forward(self, *args, past_key_values=past_key_values, **kwargs)
        legacy = getattr(out, "past_key_values", None)
        if isinstance(legacy, tuple) and legacy:
            out.past_key_values = box(legacy)
        return out

    wrapped._wele_patched = True  # type: ignore[attr-defined]
    return wrapped


def apply() -> None:
    global _applied
    if _applied:
        return
    try:
        found = importlib.util.find_spec("transformers.onnx") is not None
    except (ImportError, ValueError):
        found = False
    if not found:
        onnx = types.ModuleType("transformers.onnx")
        onnx.OnnxConfig = _OnnxConfigStub  # type: ignore[attr-defined]
        onnx.OnnxSeq2SeqConfigWithPast = _OnnxSeq2SeqConfigWithPastStub  # type: ignore[attr-defined]
        utils = types.ModuleType("transformers.onnx.utils")
        utils.compute_effective_axis_dimension = _compute_effective_axis_dimension  # type: ignore[attr-defined]
        onnx.utils = utils  # type: ignore[attr-defined]
        onnx.__path__ = []  # a package, so "transformers.onnx.utils" resolves
        sys.modules["transformers.onnx"] = onnx
        sys.modules["transformers.onnx.utils"] = utils
    _applied = True
