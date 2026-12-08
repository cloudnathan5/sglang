"""QFuRA adapter serving support for SGLang (Mode 1 load-time merge & Mode 2 runtime)."""

from sglang.srt.qfura.qfura_adapter import (
    QFuRAAdapterStore,
    apply_moe_qfura_r,
    apply_moe_qfura_r_flat,
    dequantize_nvfp4,
    fast_block_svd,
    install_qfura_runtime_adapters,
    quantize_nvfp4,
    quantize_nvfp4_modelopt,
    resolve_qfura_config,
    swap_qfura_adapter,
)

__all__ = [
    "QFuRAAdapterStore",
    "apply_moe_qfura_r",
    "apply_moe_qfura_r_flat",
    "dequantize_nvfp4",
    "fast_block_svd",
    "install_qfura_runtime_adapters",
    "quantize_nvfp4",
    "quantize_nvfp4_modelopt",
    "resolve_qfura_config",
    "swap_qfura_adapter",
]
