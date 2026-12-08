"""NVFP4-native QFuRA serving support for SGLang (Mode 1: load-time merge, Mode 2: runtime adapter).

Matches NeMo-Automodel's QFuRA (FuRA: Full-Rank PEFT with Spectral Preconditioning,
Zhao et al., UCSB & Amazon Lab126, arXiv:2605.22869) factorization:

    W = L @ diag(S) @ R

where ``L`` is the frozen orthonormal block-SVD left basis (with canonical signs and
NVFP4 quantization) reconstructed deterministically from the base checkpoint at load
time, and ``(R, S)`` are loaded from the compact QFuRA ``adapter_model.safetensors``.

Two serving modes are supported:
- ``merge`` (Mode 1): Folds ``W' = L_q @ diag(S) @ R`` on-the-fly during checkpoint
  loading (re-quantizing MoE experts back to ModelOpt NVFP4 while preserving
  ``input_scale``). Zero inference overhead; uses all stock FlashInfer / Cutlass FP4
  MoE kernels and CUDA graphs without writing a merged checkpoint to disk.
- ``runtime`` (Mode 2): Loads frozen ``L_q`` into the model weights and applies
  pre-fused ``R_eff = R * S`` live before dense linear and Marlin NVFP4 MoE GEMMs,
  enabling sub-second in-place adapter hot-swapping (CUDA-graph compatible).
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open

logger = logging.getLogger(__name__)

NVFP4_BLOCK_SIZE = 16
_E2M1_MAX = 6.0
_E4M3_MAX = 448.0
_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_LUT_CACHE: dict[torch.device, torch.Tensor] = {}

_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>(?:model\.)?(?:language_model\.)?layers\.\d+\.mlp\.experts)\."
    r"(?P<eid>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\."
    r"(?P<suffix>weight|weight_scale|weight_scale_2|input_scale)$"
)

# Maps fused SGLang linear module suffixes to the ordered HF sub-projection names.
_FUSED_LINEAR_SUBPROJS: dict[str, tuple[str, ...]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
}


def resolve_qfura_config(
    load_config: Any = None,
) -> Tuple[Optional[str], str]:
    """Return ``(adapter_path, mode)`` from ``load_config`` or environment variables."""
    adapter = getattr(load_config, "qfura_adapter", None) if load_config is not None else None
    mode = getattr(load_config, "qfura_mode", None) if load_config is not None else None
    if not adapter:
        adapter = os.environ.get("SGLANG_QFURA_ADAPTER") or None
    if not mode:
        mode = os.environ.get("SGLANG_QFURA_MODE", "merge")
    mode = str(mode).lower()
    if adapter and mode not in ("merge", "runtime"):
        raise ValueError(f"Unsupported qfura_mode={mode!r}; expected 'merge' or 'runtime'.")
    return adapter, mode


# ---------------------------------------------------------------------------
# Deterministic block-SVD & NVFP4 quantization (exact parity with Automodel)
# ---------------------------------------------------------------------------


def _canonicalize_svd_signs(
    u: torch.Tensor, vh: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic sign convention matching Automodel ``_canonicalize_svd_signs``."""
    max_idx = u.abs().argmax(dim=1, keepdim=True)
    pivots = u.gather(1, max_idx)
    signs = torch.where(pivots < 0, -1.0, 1.0).to(u.dtype)
    return u * signs, vh * signs.transpose(-2, -1)


def _robust_svd(
    blocks: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    try:
        return torch.linalg.svd(blocks, full_matrices=False)
    except torch._C._LinAlgError:
        if blocks.is_cuda:
            try:
                return torch.linalg.svd(blocks, full_matrices=False, driver="gesvd")
            except torch._C._LinAlgError:
                u, s, vh = torch.linalg.svd(
                    blocks.cpu().to(torch.float64), full_matrices=False
                )
                return (
                    u.to(device=blocks.device, dtype=torch.float32),
                    s.to(device=blocks.device, dtype=torch.float32),
                    vh.to(device=blocks.device, dtype=torch.float32),
                )
        u, s, vh = torch.linalg.svd(blocks.to(torch.float64), full_matrices=False)
        return u.to(torch.float32), s.to(torch.float32), vh.to(torch.float32)


@torch.no_grad()
def fast_block_svd(
    blocks: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact full-rank batched SVD for blocks ``[B, a, b]`` with deterministic signs."""
    orig_blocks = blocks.to(torch.float32)
    _, a, b = orig_blocks.shape
    block_scale = orig_blocks.abs().amax(dim=(-2, -1), keepdim=True)
    nonzero = (block_scale > 0).squeeze(-1).squeeze(-1)
    safe_scale = block_scale.clamp_min(1e-30)
    scaled = orig_blocks / safe_scale

    if a >= 2 * b and b > 0:
        gram = torch.bmm(scaled.transpose(-2, -1), scaled)
        eigvals, v = torch.linalg.eigh(gram)
        eigvals = eigvals.flip(-1)
        v = v.flip(-1)
        s = eigvals.clamp_min(0.0).sqrt()
        s_max = s[:, :1].clamp_min(1e-12)
        cond_ok = (s[:, -1:] > s_max * 1e-2).squeeze(-1) & (s[:, 0] > 0) & nonzero
        u = torch.bmm(scaled, v) / s.clamp_min(1e-12).unsqueeze(1)
        vh = v.transpose(-2, -1)
        if not cond_ok.all():
            bad_idx = (~cond_ok).nonzero(as_tuple=False).squeeze(-1)
            u_bad, s_bad, vh_bad = _robust_svd(scaled[bad_idx])
            u[bad_idx] = u_bad
            s[bad_idx] = s_bad
            vh[bad_idx] = vh_bad
    else:
        u, s, vh = _robust_svd(scaled)
    s = s * block_scale.squeeze(-1)
    u, vh = _canonicalize_svd_signs(u, vh)
    return u, s.clamp_min(0.0), vh


def _get_lut(device: torch.device) -> torch.Tensor:
    lut = _E2M1_LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=device)
        _E2M1_LUT_CACHE[device] = lut
    return lut


def _quantize_e2m1_nibbles(values: torch.Tensor) -> torch.Tensor:
    sign = (values < 0).to(torch.uint8) << 3
    mag = values.abs()
    code = torch.zeros_like(sign)
    for t in _E2M1_THRESHOLDS:
        code += (mag > t).to(torch.uint8)
    # Round-to-nearest-even ties (matching Automodel nvfp4._quantize_e2m1)
    code -= ((mag == 0.25) | (mag == 1.25) | (mag == 2.5)).to(torch.uint8)
    return sign | code


@torch.no_grad()
def quantize_nvfp4(
    tensor: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-row global-scale NVFP4 quantization (exact match to Automodel ``quantize_nvfp4``)."""
    x = tensor.to(torch.float32)
    *leading, k = x.shape
    blocks = x.reshape(*leading, k // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
    row_amax = blocks.abs().amax(dim=(-2, -1))
    global_scale = row_amax / (_E4M3_MAX * _E2M1_MAX)
    safe_global = global_scale.clamp_min(1e-30)

    block_amax = blocks.abs().amax(dim=-1)
    block_scales_f32 = block_amax / (_E2M1_MAX * safe_global.unsqueeze(-1))
    block_scales_fp8 = block_scales_f32.clamp(0.0, _E4M3_MAX).to(torch.float8_e4m3fn)

    eff_scale = (block_scales_fp8.to(torch.float32) * safe_global.unsqueeze(-1)).clamp_min(1e-30)
    scaled = (blocks / eff_scale.unsqueeze(-1)).clamp(-_E2M1_MAX, _E2M1_MAX)
    nibbles = _quantize_e2m1_nibbles(scaled).reshape(*leading, k // 2, 2)
    packed = nibbles[..., 0] | (nibbles[..., 1] << 4)
    return packed.contiguous(), block_scales_fp8.contiguous(), global_scale.contiguous()


@torch.no_grad()
def quantize_nvfp4_modelopt(
    tensor: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-tensor global-scale ModelOpt NVFP4 quantization (for ModelOpt checkpoints)."""
    x = tensor.to(torch.float32)
    *leading, k = x.shape
    blocks = x.reshape(*leading, k // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
    amax = blocks.abs().amax()
    tensor_scale = (amax / (_E4M3_MAX * _E2M1_MAX)).to(torch.float32)
    safe_ts = tensor_scale.clamp_min(1e-30)

    block_amax = blocks.abs().amax(dim=-1)
    block_scales_fp8 = (block_amax / (_E2M1_MAX * safe_ts)).clamp(0.0, _E4M3_MAX).to(torch.float8_e4m3fn)

    eff_scale = (block_scales_fp8.to(torch.float32) * safe_ts).clamp_min(1e-30)
    scaled = (blocks / eff_scale.unsqueeze(-1)).clamp(-_E2M1_MAX, _E2M1_MAX)
    nibbles = _quantize_e2m1_nibbles(scaled).reshape(*leading, k // 2, 2)
    packed = nibbles[..., 0] | (nibbles[..., 1] << 4)
    return packed.contiguous(), block_scales_fp8.contiguous(), tensor_scale


@torch.no_grad()
def dequantize_nvfp4(
    packed: torch.Tensor,
    block_scales: torch.Tensor,
    global_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize ModelOpt/Automodel NVFP4 packed weights (even col in low nibble)."""
    u8 = packed.view(torch.uint8)
    lo = u8 & 0x0F
    hi = (u8 >> 4) & 0x0F
    nibbles = torch.stack((lo, hi), dim=-1).reshape(*u8.shape[:-1], u8.shape[-1] * 2)
    lut = _get_lut(u8.device)
    vals = lut[(nibbles & 0x07).long()]
    vals = torch.where((nibbles & 0x08) != 0, -vals, vals)

    *leading, k = vals.shape
    blocks = vals.reshape(*leading, k // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
    bs = block_scales.to(torch.float32)
    gs = global_scale.to(torch.float32)
    while gs.ndim < bs.ndim:
        gs = gs.unsqueeze(-1)
    out = (blocks * (bs * gs).unsqueeze(-1)).reshape(*leading, k)
    return out.to(out_dtype)


@torch.no_grad()
def _nvfp4_roundtrip_core(l_flat: torch.Tensor) -> torch.Tensor:
    """Apply Automodel's exact NVFP4 quantization error to a frozen ``L`` matrix ``[..., out, in]``."""
    if l_flat.shape[-1] % NVFP4_BLOCK_SIZE != 0:
        return l_flat
    packed, scales, gscale = quantize_nvfp4(l_flat)
    return dequantize_nvfp4(packed, scales, gscale, out_dtype=torch.float32)


# ---------------------------------------------------------------------------
# Fast Triton & CuBLAS kernels for Mode 2 (runtime adapter execution)
# ---------------------------------------------------------------------------


@triton.jit
def _qfura_moe_block_transform_kernel(
    x_ptr,
    expert_ids_ptr,
    r_eff_ptr,
    out_ptr,
    stride_x_m,
    stride_r_e,
    stride_r_n,
    stride_r_b0,
    stride_r_b1,
    stride_out_m,
    DIV_TOPK: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Zero-gather per-expert block-diagonal transform ``out[row, n, :] = x[row // DIV_TOPK, n, :] @ R_eff[e, n]``."""
    row = tl.program_id(0)
    blk = tl.program_id(1)
    tok = row // DIV_TOPK
    eid = tl.load(expert_ids_ptr + row).to(tl.int64)

    offs = tl.arange(0, BLOCK_B)
    x_vec = tl.load(x_ptr + tok * stride_x_m + blk * BLOCK_B + offs).to(tl.float32)
    r_ptrs = (
        r_eff_ptr
        + eid * stride_r_e
        + blk * stride_r_n
        + offs[:, None] * stride_r_b0
        + offs[None, :] * stride_r_b1
    )
    r_tile = tl.load(r_ptrs).to(tl.float32)
    # [B, 1] * [B, B] -> sum over axis 0 -> [B]
    acc = tl.sum(x_vec[:, None] * r_tile, axis=0)
    tl.store(out_ptr + row * stride_out_m + blk * BLOCK_B + offs, acc.to(tl.bfloat16))


def apply_moe_qfura_r(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    r_eff: torch.Tensor,
) -> torch.Tensor:
    """Transform ``hidden_states [M, K]`` into ``[M * topk, K]`` via per-expert ``r_eff [E, n, b, b]``."""
    m, k = hidden_states.shape
    topk = topk_ids.shape[1]
    _, n_blocks, b_dim, _ = r_eff.shape
    assert n_blocks * b_dim == k
    x = hidden_states.contiguous()
    eids = topk_ids.reshape(-1).contiguous()
    out = torch.empty((m * topk, k), device=x.device, dtype=x.dtype)
    if m == 0:
        return out
    if x.is_cuda and b_dim in (16, 32, 64) and x.dtype == torch.bfloat16:
        grid = (m * topk, n_blocks)
        _qfura_moe_block_transform_kernel[grid](
            x,
            eids,
            r_eff,
            out,
            x.stride(0),
            r_eff.stride(0),
            r_eff.stride(1),
            r_eff.stride(2),
            r_eff.stride(3),
            out.stride(0),
            DIV_TOPK=topk,
            BLOCK_B=b_dim,
        )
        return out
    # Generic fallback
    x_exp = x.unsqueeze(1).expand(m, topk, k).reshape(m * topk, n_blocks, 1, b_dim)
    r_sel = r_eff[eids.long()]
    return torch.matmul(x_exp, r_sel).reshape(m * topk, k)


def apply_moe_qfura_r_flat(
    activations: torch.Tensor,
    flat_expert_ids: torch.Tensor,
    r_eff: torch.Tensor,
) -> torch.Tensor:
    """Transform flat per-expert activations ``[M * topk, K]`` via ``r_eff [E, n, b, b]``."""
    rows, k = activations.shape
    _, n_blocks, b_dim, _ = r_eff.shape
    assert n_blocks * b_dim == k
    x = activations.contiguous()
    eids = flat_expert_ids.reshape(-1).contiguous()
    out = torch.empty_like(x)
    if rows == 0:
        return out
    if x.is_cuda and b_dim in (16, 32, 64) and x.dtype == torch.bfloat16:
        grid = (rows, n_blocks)
        _qfura_moe_block_transform_kernel[grid](
            x,
            eids,
            r_eff,
            out,
            x.stride(0),
            r_eff.stride(0),
            r_eff.stride(1),
            r_eff.stride(2),
            r_eff.stride(3),
            out.stride(0),
            DIV_TOPK=1,
            BLOCK_B=b_dim,
        )
        return out
    r_sel = r_eff[eids.long()]
    return torch.matmul(x.view(rows, n_blocks, 1, b_dim), r_sel).reshape(rows, k)


def _apply_dense_r_eff(x: torch.Tensor, r_eff: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal ``r_eff [n, b, b]`` to ``x [..., n*b]`` via one batched GEMM."""
    orig_shape = x.shape
    n, b, _ = r_eff.shape
    x_2d = x.reshape(-1, n, b).transpose(0, 1).contiguous()  # [n, T, b]
    z = torch.bmm(x_2d, r_eff)  # [n, T, b]
    return z.transpose(0, 1).contiguous().reshape(orig_shape)


# ---------------------------------------------------------------------------
# Adapter store & weight-stream interceptor (Mode 1 & Mode 2)
# ---------------------------------------------------------------------------


def _canonical_module_key(key: str) -> str:
    """Normalize Automodel/HF/SGLang module prefixes to a canonical ``layers.{L}.<rest>`` key."""
    k = key
    if k.startswith("base_model.model."):
        k = k[len("base_model.model.") :]
    if k.startswith("model.language_model."):
        k = k[len("model.language_model.") :]
    elif k.startswith("language_model.model."):
        k = k[len("language_model.model.") :]
    elif k.startswith("model."):
        k = k[len("model.") :]
    elif k.startswith("language_model."):
        k = k[len("language_model.") :]
    k = k.replace(".mlp.shared_experts.", ".mlp.shared_expert.")
    return k


class QFuRAAdapterStore:
    """Loads an Automodel QFuRA adapter and transforms base weights for Mode 1 or Mode 2."""

    _EXPERT_CHUNK = 32

    def __init__(self, adapter_dir: str) -> None:
        self.adapter_dir = self._resolve_adapter_dir(adapter_dir)
        self.safetensors_path = self.adapter_dir / "adapter_model.safetensors"
        if not self.safetensors_path.is_file():
            raise FileNotFoundError(
                f"QFuRA adapter_model.safetensors not found at {self.safetensors_path}"
            )

        # Canonical module key -> dict of adapter tensors on CPU
        self.dense: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
        self.experts: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
        # Recorded sub-projection output sizes during weight loading (for Mode 2 fused linears)
        self.recorded_out_features: dict[str, int] = {}

        t0 = time.perf_counter()
        with safe_open(str(self.safetensors_path), framework="pt", device="cpu") as f:
            for raw_key in f.keys():
                canon = _canonical_module_key(raw_key)
                if "." not in canon:
                    continue
                mod_key, param_name = canon.rsplit(".", 1)
                tensor = f.get_tensor(raw_key)
                if param_name in ("fura_r", "fura_s", "fura_l"):
                    self.dense[mod_key][param_name] = tensor
                elif param_name in (
                    "fura_gate_and_up_r",
                    "fura_gate_and_up_s",
                    "fura_down_r",
                    "fura_down_s",
                ):
                    self.experts[mod_key][param_name] = tensor
        logger.info(
            "[QFuRA] Loaded adapter from %s in %.2fs (%d dense modules, %d MoE expert layers)",
            self.adapter_dir,
            time.perf_counter() - t0,
            len(self.dense),
            len(self.experts),
        )

    @staticmethod
    def _resolve_adapter_dir(path_str: str) -> Path:
        p = Path(path_str)
        if (p / "adapter_model.safetensors").is_file():
            return p
        if (p / "model" / "adapter_model.safetensors").is_file():
            return p / "model"
        return p

    @torch.no_grad()
    def _compute_dense_weight(
        self,
        mod_key: str,
        base_weight: torch.Tensor,
        mode: str,
        compute_device: torch.device,
    ) -> torch.Tensor:
        """Compute either merged ``W' = L_q S R`` (Mode 1) or frozen ``L_q`` (Mode 2) for a dense layer."""
        orig_device = base_weight.device
        orig_dtype = base_weight.dtype
        out_features, in_features = base_weight.shape
        self.recorded_out_features[mod_key] = out_features

        adp = self.dense[mod_key]
        r_tensor = adp["fura_r"].to(device=compute_device, dtype=torch.float32)  # [n, b, rank]
        s_tensor = (
            adp["fura_s"].to(device=compute_device, dtype=torch.float32)
            if "fura_s" in adp
            else None
        )
        n, b, rank = r_tensor.shape
        assert n * b == in_features, (
            f"QFuRA shape mismatch for {mod_key}: n*b={n * b} != in_features={in_features}"
        )

        w_dev = base_weight.to(device=compute_device, dtype=torch.float32)
        blocks = w_dev.view(out_features, n, b).permute(1, 0, 2).contiguous()  # [n, out, b]
        u, _, _ = fast_block_svd(blocks)  # [n, out, rank]
        l_flat = u[:, :, :rank].permute(1, 0, 2).reshape(out_features, n * rank).contiguous()
        # Match Automodel's exact NVFP4 quantization on frozen L
        l_q_flat = _nvfp4_roundtrip_core(l_flat)

        if mode == "runtime":
            return l_q_flat.to(device=orig_device, dtype=orig_dtype)

        # Mode 1 (merge): W' = L_q @ diag(S) @ R
        l_blocks = l_q_flat.view(out_features, n, rank).permute(1, 0, 2)  # [n, out, rank]
        if s_tensor is not None:
            r_eff = s_tensor.squeeze(0).unsqueeze(-1) * r_tensor.transpose(-1, -2)  # [n, rank, b]
        else:
            r_eff = r_tensor.transpose(-1, -2)  # [n, rank, b]
        # Note: in Automodel LinearQFuRA, forward is (x_n @ R_n) * S_n @ L_n^T
        # => W'_n = L_n @ diag(S_n) @ R_n^T  (shape [out, b])
        w_merged = torch.bmm(l_blocks, r_eff)  # [n, out, b]
        w_merged = w_merged.permute(1, 0, 2).reshape(out_features, in_features).contiguous()
        return w_merged.to(device=orig_device, dtype=orig_dtype)

    @torch.no_grad()
    def _process_moe_layer_experts(
        self,
        raw_prefix: str,
        canon_prefix: str,
        buffered: dict[tuple[int, str], dict[str, torch.Tensor]],
        mode: str,
        compute_device: torch.device,
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        """Process all routed experts of one MoE layer in chunks and yield updated NVFP4 tensors."""
        adp = self.experts[canon_prefix]
        gu_r = adp["fura_gate_and_up_r"]  # [E, gu_n, gu_b, gu_r]
        gu_s = adp.get("fura_gate_and_up_s")  # [E, gu_n, gu_r]
        dn_r = adp["fura_down_r"]  # [E, dn_n, dn_b, dn_r]
        dn_s = adp.get("fura_down_s")  # [E, dn_n, dn_r]
        num_experts = gu_r.shape[0]
        gu_n, gu_b, gu_rank = gu_r.shape[1:]
        dn_n, dn_b, dn_rank = dn_r.shape[1:]

        for start in range(0, num_experts, self._EXPERT_CHUNK):
            end = min(start + self._EXPERT_CHUNK, num_experts)
            chunk_e = end - start

            # --- gate_proj + up_proj ---
            gate_list, up_list, dn_list = [], [], []
            for eid in range(start, end):
                g_rec = buffered[(eid, "gate_proj")]
                u_rec = buffered[(eid, "up_proj")]
                d_rec = buffered[(eid, "down_proj")]
                gate_list.append(
                    dequantize_nvfp4(
                        g_rec["weight"].to(compute_device),
                        g_rec["weight_scale"].to(compute_device),
                        g_rec["weight_scale_2"].to(compute_device),
                        out_dtype=torch.float32,
                    )
                )
                up_list.append(
                    dequantize_nvfp4(
                        u_rec["weight"].to(compute_device),
                        u_rec["weight_scale"].to(compute_device),
                        u_rec["weight_scale_2"].to(compute_device),
                        out_dtype=torch.float32,
                    )
                )
                dn_list.append(
                    dequantize_nvfp4(
                        d_rec["weight"].to(compute_device),
                        d_rec["weight_scale"].to(compute_device),
                        d_rec["weight_scale_2"].to(compute_device),
                        out_dtype=torch.float32,
                    )
                )

            inter = gate_list[0].shape[0]
            hidden = gate_list[0].shape[1]
            # Automodel stacks [gate, up] along out dim -> [chunk_e, 2*inter, hidden]
            w_gu = torch.stack(
                [torch.cat((g, u), dim=0) for g, u in zip(gate_list, up_list)], dim=0
            )
            w_dn = torch.stack(dn_list, dim=0)  # [chunk_e, hidden, inter]
            del gate_list, up_list, dn_list

            # Block-SVD on gate_and_up: [chunk_e * gu_n, 2*inter, gu_b]
            gu_blocks = (
                w_gu.view(chunk_e, 2 * inter, gu_n, gu_b)
                .permute(0, 2, 1, 3)
                .reshape(chunk_e * gu_n, 2 * inter, gu_b)
                .contiguous()
            )
            u_gu, _, _ = fast_block_svd(gu_blocks)
            l_gu_flat = (
                u_gu[:, :, :gu_rank]
                .view(chunk_e, gu_n, 2 * inter, gu_rank)
                .permute(0, 2, 1, 3)
                .reshape(chunk_e, 2 * inter, gu_n * gu_rank)
                .contiguous()
            )
            # Match Automodel's per-row NVFP4 quantization of frozen L
            l_gu_q = _nvfp4_roundtrip_core(l_gu_flat)

            # Block-SVD on down: [chunk_e * dn_n, hidden, dn_b]
            dn_blocks = (
                w_dn.view(chunk_e, hidden, dn_n, dn_b)
                .permute(0, 2, 1, 3)
                .reshape(chunk_e * dn_n, hidden, dn_b)
                .contiguous()
            )
            u_dn, _, _ = fast_block_svd(dn_blocks)
            l_dn_flat = (
                u_dn[:, :, :dn_rank]
                .view(chunk_e, dn_n, hidden, dn_rank)
                .permute(0, 2, 1, 3)
                .reshape(chunk_e, hidden, dn_n * dn_rank)
                .contiguous()
            )
            l_dn_q = _nvfp4_roundtrip_core(l_dn_flat)
            del w_gu, w_dn, gu_blocks, dn_blocks, u_gu, u_dn, l_gu_flat, l_dn_flat

            if mode == "merge":
                r_gu_c = gu_r[start:end].to(device=compute_device, dtype=torch.float32)
                s_gu_c = (
                    gu_s[start:end].to(device=compute_device, dtype=torch.float32)
                    if gu_s is not None
                    else None
                )
                r_gu_t = (
                    s_gu_c.unsqueeze(-1) * r_gu_c.transpose(-1, -2)
                    if s_gu_c is not None
                    else r_gu_c.transpose(-1, -2)
                )  # [chunk_e, gu_n, gu_rank, gu_b]
                l_gu_b = (
                    l_gu_q.view(chunk_e, 2 * inter, gu_n, gu_rank)
                    .permute(0, 2, 1, 3)
                    .reshape(chunk_e * gu_n, 2 * inter, gu_rank)
                )
                out_gu = (
                    torch.bmm(l_gu_b, r_gu_t.reshape(chunk_e * gu_n, gu_rank, gu_b))
                    .view(chunk_e, gu_n, 2 * inter, gu_b)
                    .permute(0, 2, 1, 3)
                    .reshape(chunk_e, 2 * inter, hidden)
                    .contiguous()
                )

                r_dn_c = dn_r[start:end].to(device=compute_device, dtype=torch.float32)
                s_dn_c = (
                    dn_s[start:end].to(device=compute_device, dtype=torch.float32)
                    if dn_s is not None
                    else None
                )
                r_dn_t = (
                    s_dn_c.unsqueeze(-1) * r_dn_c.transpose(-1, -2)
                    if s_dn_c is not None
                    else r_dn_c.transpose(-1, -2)
                )
                l_dn_b = (
                    l_dn_q.view(chunk_e, hidden, dn_n, dn_rank)
                    .permute(0, 2, 1, 3)
                    .reshape(chunk_e * dn_n, hidden, dn_rank)
                )
                out_dn = (
                    torch.bmm(l_dn_b, r_dn_t.reshape(chunk_e * dn_n, dn_rank, dn_b))
                    .view(chunk_e, dn_n, hidden, dn_b)
                    .permute(0, 2, 1, 3)
                    .reshape(chunk_e, hidden, inter)
                    .contiguous()
                )
            else:
                # Mode 2 (runtime): store frozen orthonormal L_q in ModelOpt NVFP4 weights
                out_gu = l_gu_q
                out_dn = l_dn_q

            # Re-quantize each expert projection to ModelOpt NVFP4 and yield back to SGLang loader.
            # Quantize [gate; up] jointly so gate_proj and up_proj share an identical weight_scale_2
            # (required by FlashInfer CUTLASS and Marlin NVFP4 kernels).
            for local_i, eid in enumerate(range(start, end)):
                p_gu, s_gu, s2_gu = quantize_nvfp4_modelopt(out_gu[local_i])
                p_dn, s_dn, s2_dn = quantize_nvfp4_modelopt(out_dn[local_i])
                for proj_name, p_u8, s_fp8, s2_f32 in (
                    ("gate_proj", p_gu[:inter].contiguous(), s_gu[:inter].contiguous(), s2_gu),
                    ("up_proj", p_gu[inter:].contiguous(), s_gu[inter:].contiguous(), s2_gu.clone()),
                    ("down_proj", p_dn, s_dn, s2_dn),
                ):
                    orig_dev = buffered[(eid, proj_name)]["weight"].device
                    base_key = f"{raw_prefix}.{eid}.{proj_name}"
                    yield f"{base_key}.weight", p_u8.to(orig_dev)
                    yield f"{base_key}.weight_scale", s_fp8.to(orig_dev)
                    yield f"{base_key}.weight_scale_2", s2_f32.to(orig_dev)
                    buffered.pop((eid, proj_name), None)

    def wrap_weights_iterator(
        self,
        weights: Iterable[Tuple[str, torch.Tensor]],
        *,
        mode: str = "merge",
        compute_device: torch.device | None = None,
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        """Intercept HF checkpoint weights to apply QFuRA Mode 1 (merge) or Mode 2 (frozen L)."""
        dev = compute_device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        t0 = time.perf_counter()
        n_dense_done = 0
        n_moe_layers_done = 0

        # Buffer per-layer expert NVFP4 triplets until all 256 experts of a layer arrive
        moe_buffers: dict[str, dict[tuple[int, str], dict[str, torch.Tensor]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        moe_raw_prefixes: dict[str, str] = {}
        moe_expected_projs: dict[str, int] = {
            k: int(v["fura_gate_and_up_r"].shape[0]) * 3 for k, v in self.experts.items()
        }
        moe_ready_projs: dict[str, int] = defaultdict(int)

        for name, tensor in weights:
            # 1. Check dense QFuRA target
            if name.endswith(".weight"):
                canon_mod = _canonical_module_key(name[: -len(".weight")])
                if canon_mod in self.dense:
                    new_w = self._compute_dense_weight(canon_mod, tensor, mode, dev)
                    n_dense_done += 1
                    yield name, new_w
                    continue

            # 2. Check routed MoE NVFP4 expert target
            m = _EXPERT_KEY_RE.match(name)
            if m is not None:
                raw_prefix = m.group("prefix")
                canon_prefix = _canonical_module_key(raw_prefix)
                if canon_prefix in self.experts:
                    suffix = m.group("suffix")
                    if suffix == "input_scale":
                        # Always pass calibration input_scale through untouched
                        yield name, tensor
                        continue
                    eid = int(m.group("eid"))
                    proj = m.group("proj")
                    moe_raw_prefixes[canon_prefix] = raw_prefix
                    rec = moe_buffers[canon_prefix][(eid, proj)]
                    rec[suffix] = tensor
                    if len(rec) == 3:
                        moe_ready_projs[canon_prefix] += 1
                        if moe_ready_projs[canon_prefix] == moe_expected_projs[canon_prefix]:
                            yield from self._process_moe_layer_experts(
                                raw_prefix,
                                canon_prefix,
                                moe_buffers.pop(canon_prefix),
                                mode,
                                dev,
                            )
                            n_moe_layers_done += 1
                    continue

            yield name, tensor

        # Flush any partially-buffered MoE layers (e.g. partial test checkpoints)
        for canon_prefix, buf in list(moe_buffers.items()):
            if buf:
                yield from self._process_moe_layer_experts(
                    moe_raw_prefixes[canon_prefix], canon_prefix, buf, mode, dev
                )
                n_moe_layers_done += 1

        logger.info(
            "[QFuRA] Weight transform (mode=%s) finished in %.2fs: %d dense projections, %d MoE layers",
            mode,
            time.perf_counter() - t0,
            n_dense_done,
            n_moe_layers_done,
        )

    def build_dense_r_eff(
        self, mod_key: str, device: torch.device, dtype: torch.dtype = torch.bfloat16
    ) -> torch.Tensor:
        """Compute fused ``R_eff = R * S`` of shape ``[n, b, rank]`` for runtime Mode 2."""
        adp = self.dense[mod_key]
        r = adp["fura_r"].to(device=device, dtype=torch.float32)  # [n, b, rank]
        if "fura_s" in adp:
            s = adp["fura_s"].to(device=device, dtype=torch.float32).squeeze(0).unsqueeze(1)
            r = r * s
        return r.to(dtype=dtype).contiguous()

    def build_moe_r_eff(
        self, canon_prefix: str, device: torch.device, dtype: torch.dtype = torch.bfloat16
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute fused ``(R1_eff, R2_eff)`` of shapes ``[E, n, b, rank]`` for runtime Mode 2."""
        adp = self.experts[canon_prefix]
        r1 = adp["fura_gate_and_up_r"].to(device=device, dtype=torch.float32)
        if "fura_gate_and_up_s" in adp:
            r1 = r1 * adp["fura_gate_and_up_s"].to(device=device, dtype=torch.float32).unsqueeze(2)
        r2 = adp["fura_down_r"].to(device=device, dtype=torch.float32)
        if "fura_down_s" in adp:
            r2 = r2 * adp["fura_down_s"].to(device=device, dtype=torch.float32).unsqueeze(2)
        return r1.to(dtype=dtype).contiguous(), r2.to(dtype=dtype).contiguous()


# ---------------------------------------------------------------------------
# Mode 2 runtime wrappers & live hot-swap
# ---------------------------------------------------------------------------


class _QFuRADenseRuntimeWrapper(nn.Module):
    """Wraps an unfused SGLang linear layer holding frozen ``L_q`` with live ``R_eff``."""

    def __init__(self, inner: nn.Module, r_eff: torch.Tensor, canon_key: str) -> None:
        super().__init__()
        self.inner = inner
        self.canon_key = canon_key
        self.register_buffer("r_eff", r_eff, persistent=False)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        z = _apply_dense_r_eff(x, self.r_eff)
        return self.inner(z, *args, **kwargs)


class _QFuRAFusedDenseRuntimeWrapper(nn.Module):
    """Wraps a fused SGLang linear (``qkv_proj``, ``gate_up_proj``, ``in_proj_qkvz``) holding ``L_q``."""

    def __init__(
        self,
        inner: nn.Module,
        sub_keys: Tuple[str, ...],
        sub_out_sizes: Tuple[int, ...],
        r_effs: list[torch.Tensor],
    ) -> None:
        super().__init__()
        self.inner = inner
        self.sub_keys = sub_keys
        self.sub_out_sizes = sub_out_sizes
        self.same_block_shape = len({tuple(r.shape) for r in r_effs}) == 1
        if self.same_block_shape:
            # Stack [P, n, b, b] so all P sub-projections' R transforms run in ONE bmm!
            self.register_buffer("r_eff_stack", torch.stack(r_effs, dim=0).contiguous(), persistent=False)
            self._r_n = r_effs[0].shape[0]
            self._r_b = r_effs[0].shape[1]
        else:
            self.r_eff_stack = None
            for i, r in enumerate(r_effs):
                self.register_buffer(f"r_eff_{i}", r.contiguous(), persistent=False)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)

    def update_r_effs_inplace(self, new_r_effs: list[torch.Tensor]) -> None:
        if self.same_block_shape:
            for i, r in enumerate(new_r_effs):
                self.r_eff_stack[i].copy_(r)
        else:
            for i, r in enumerate(new_r_effs):
                getattr(self, f"r_eff_{i}").copy_(r)

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        weight = self.inner.weight
        bias = getattr(self.inner, "bias", None)
        orig_prefix = x.shape[:-1]
        t = x.reshape(-1, x.shape[-1]).shape[0]
        p = len(self.sub_out_sizes)

        if self.same_block_shape:
            # x: [T, n, b] -> [P*n, T, b] @ [P*n, b, b] -> [P, T, K]
            n, b = self._r_n, self._r_b
            x_nb = x.reshape(t, n, b).transpose(0, 1).contiguous()  # [n, T, b]
            x_rep = x_nb.unsqueeze(0).expand(p, n, t, b).reshape(p * n, t, b).contiguous()
            r_flat = self.r_eff_stack.reshape(p * n, b, b)
            z_all = torch.bmm(x_rep, r_flat).view(p, n, t, b).permute(0, 2, 1, 3).contiguous().reshape(p, t, n * b)
            w_splits = weight.split(self.sub_out_sizes, dim=0)
            b_splits = bias.split(self.sub_out_sizes, dim=0) if bias is not None else (None,) * p
            outs = [F.linear(z_all[i], w_splits[i], b_splits[i]) for i in range(p)]
        else:
            w_splits = weight.split(self.sub_out_sizes, dim=0)
            b_splits = bias.split(self.sub_out_sizes, dim=0) if bias is not None else (None,) * p
            outs = [
                F.linear(_apply_dense_r_eff(x.reshape(t, -1), getattr(self, f"r_eff_{i}")), w_splits[i], b_splits[i])
                for i in range(p)
            ]

        out = torch.cat(outs, dim=-1).reshape(*orig_prefix, -1)
        # Preserve SGLang LinearBase return convention: (output, output_bias)
        skip_bias_add = getattr(self.inner, "skip_bias_add", False)
        return out, (bias if skip_bias_add else None)


def _infer_fused_sub_out_sizes(
    module: nn.Module,
    sub_keys: Tuple[str, ...],
    store: QFuRAAdapterStore,
) -> Tuple[int, ...]:
    sizes = [store.recorded_out_features.get(k) for k in sub_keys]
    if all(s is not None for s in sizes):
        return tuple(int(s) for s in sizes)  # type: ignore[arg-type]
    if hasattr(module, "output_sizes"):
        raw = list(module.output_sizes)
        if len(raw) == len(sub_keys):
            return tuple(int(s) for s in raw)
        # Qwen3.5 / Qwen4 in_proj_qkvz has [key_dim, key_dim, value_dim, value_dim]
        if len(raw) == 4 and len(sub_keys) == 2:
            return (int(raw[0] + raw[1] + raw[2]), int(raw[3]))
    total = int(module.weight.shape[0])
    even = total // len(sub_keys)
    return tuple(even for _ in sub_keys)


@torch.no_grad()
def install_qfura_runtime_adapters(
    model: nn.Module,
    store: QFuRAAdapterStore,
    device: torch.device,
) -> int:
    """Attach Mode 2 runtime QFuRA wrappers and MoE ``R_eff`` buffers to ``model``."""
    t0 = time.perf_counter()
    n_dense = 0
    n_fused = 0
    n_moe = 0

    for full_name, module in list(model.named_modules()):
        if not full_name:
            continue
        canon = _canonical_module_key(full_name)
        parent_name, _, child_name = full_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model

        # 1. MoE FusedMoE layer
        if canon in store.experts:
            r1_eff, r2_eff = store.build_moe_r_eff(canon, device=device, dtype=torch.bfloat16)
            module._qfura_canon_key = canon
            module.register_buffer("_qfura_r1_eff", r1_eff, persistent=False)
            module.register_buffer("_qfura_r2_eff", r2_eff, persistent=False)
            n_moe += 1
            continue

        # 2. Unfused dense linear layer
        # Note: SGLang Qwen3.5/Qwen4AttentionDecoderLayer places `o_proj` directly on the
        # decoder layer (`layers.{L}.o_proj`) rather than `layers.{L}.self_attn.o_proj`.
        if hasattr(module, "weight"):
            dense_key = None
            if canon in store.dense:
                dense_key = canon
            else:
                canon_parent = canon.rsplit(".", 1)[0] if "." in canon else ""
                alt_key = f"{canon_parent}.self_attn.{child_name}" if canon_parent else f"self_attn.{child_name}"
                if alt_key in store.dense:
                    dense_key = alt_key
            if dense_key is not None:
                r_eff = store.build_dense_r_eff(dense_key, device=device, dtype=module.weight.dtype)
                setattr(parent, child_name, _QFuRADenseRuntimeWrapper(module, r_eff, dense_key))
                n_dense += 1
                continue

        # 3. Fused dense linear layer (qkv_proj, gate_up_proj, in_proj_qkvz)
        sub_names = _FUSED_LINEAR_SUBPROJS.get(child_name)
        if sub_names is not None and hasattr(module, "weight"):
            canon_parent = canon.rsplit(".", 1)[0] if "." in canon else ""
            sub_keys = tuple(f"{canon_parent}.{s}" if canon_parent else s for s in sub_names)
            if not all(k in store.dense for k in sub_keys):
                alt_keys = tuple(
                    f"{canon_parent}.self_attn.{s}" if canon_parent else f"self_attn.{s}"
                    for s in sub_names
                )
                if all(k in store.dense for k in alt_keys):
                    sub_keys = alt_keys
            if all(k in store.dense for k in sub_keys):
                out_sizes = _infer_fused_sub_out_sizes(module, sub_keys, store)
                assert sum(out_sizes) == module.weight.shape[0], (
                    f"Fused QFuRA output size mismatch on {full_name}: {out_sizes} vs {module.weight.shape[0]}"
                )
                r_effs = [
                    store.build_dense_r_eff(k, device=device, dtype=module.weight.dtype)
                    for k in sub_keys
                ]
                setattr(
                    parent,
                    child_name,
                    _QFuRAFusedDenseRuntimeWrapper(module, sub_keys, out_sizes, r_effs),
                )
                # Disable GatedDeltaNet's cached fused (in_proj_qkvz + in_proj_ba) weight bypass
                # so forward always calls our wrapped `in_proj_qkvz(hidden_states)`.
                if child_name == "in_proj_qkvz" and hasattr(parent, "_fused_in_proj_weight"):
                    parent._fused_in_proj_weight = None
                n_fused += 1

    model._qfura_runtime_installed = True
    logger.info(
        "[QFuRA] Installed Mode 2 runtime adapters in %.2fs: %d unfused dense, %d fused dense, %d MoE layers",
        time.perf_counter() - t0,
        n_dense,
        n_fused,
        n_moe,
    )
    return n_dense + n_fused + n_moe


@torch.no_grad()
def swap_qfura_adapter(model: nn.Module, new_adapter_dir: str) -> float:
    """Hot-swap QFuRA adapter weights in-place (Mode 2 only; CUDA-graph compatible).

    Returns elapsed wall-clock seconds.
    """
    if not getattr(model, "_qfura_runtime_installed", False):
        raise RuntimeError(
            "swap_qfura_adapter requires a model loaded with --qfura-mode runtime."
        )
    t0 = time.perf_counter()
    store = QFuRAAdapterStore(new_adapter_dir)
    for module in model.modules():
        if isinstance(module, _QFuRADenseRuntimeWrapper):
            new_r = store.build_dense_r_eff(
                module.canon_key, device=module.r_eff.device, dtype=module.r_eff.dtype
            )
            module.r_eff.copy_(new_r)
        elif isinstance(module, _QFuRAFusedDenseRuntimeWrapper):
            dev = module.r_eff_stack.device if module.same_block_shape else module.r_eff_0.device
            dt = module.r_eff_stack.dtype if module.same_block_shape else module.r_eff_0.dtype
            new_rs = [store.build_dense_r_eff(k, device=dev, dtype=dt) for k in module.sub_keys]
            module.update_r_effs_inplace(new_rs)
        elif hasattr(module, "_qfura_r1_eff") and hasattr(module, "_qfura_canon_key"):
            new_r1, new_r2 = store.build_moe_r_eff(
                module._qfura_canon_key,
                device=module._qfura_r1_eff.device,
                dtype=module._qfura_r1_eff.dtype,
            )
            module._qfura_r1_eff.copy_(new_r1)
            module._qfura_r2_eff.copy_(new_r2)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    logger.info("[QFuRA] Hot-swapped adapter %s in %.3fs", new_adapter_dir, elapsed)
    return elapsed
