"""Unit tests for QFuRA adapter serving in SGLang (Mode 1 merge & Mode 2 runtime + hot-swap)."""

from __future__ import annotations

from pathlib import Path
import unittest
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.qfura import (
    QFuRAAdapterStore,
    dequantize_nvfp4,
    fast_block_svd,
    install_qfura_runtime_adapters,
    quantize_nvfp4,
    quantize_nvfp4_modelopt,
    swap_qfura_adapter,
)
from sglang.srt.qfura.qfura_adapter import (
    _QFuRADenseRuntimeWrapper,
    _QFuRAFusedDenseRuntimeWrapper,
)


def _block_svd_2d(w: torch.Tensor, n_blocks: int):
    m, k = w.shape
    b = k // n_blocks
    blocks = w.float().view(m, n_blocks, b).permute(1, 0, 2).contiguous()
    u, s, vh = fast_block_svd(blocks)
    l_mat = u.permute(1, 0, 2).reshape(m, k).contiguous()
    return l_mat, s.unsqueeze(0), vh.transpose(1, 2).contiguous()


def _make_synthetic_adapter(
    path: Path,
    base_weights: dict[str, torch.Tensor],
    *,
    scale_mult: float = 1.2,
    n_blocks_dense: int = 4,
    n_blocks_gu: int = 4,
    n_blocks_dn: int = 2,
) -> Path:
    tensors: dict[str, torch.Tensor] = {}
    for key, w in base_weights.items():
        if ".experts." in key:
            continue
        _, s_mat, r_mat = _block_svd_2d(w, n_blocks=n_blocks_dense)
        mod = key[: -len(".weight")]
        tensors[f"base_model.model.{mod}.fura_r"] = r_mat.to(torch.bfloat16)
        tensors[f"base_model.model.{mod}.fura_s"] = (s_mat * scale_mult).to(torch.bfloat16)

    eids = sorted(
        {
            int(k.split(".experts.")[1].split(".")[0])
            for k in base_weights
            if ".experts." in k and k.endswith(".weight")
        }
    )
    if eids:
        r_gu_list, s_gu_list, r_dn_list, s_dn_list = [], [], [], []
        for eid in eids:
            w_g = base_weights[f"model.language_model.layers.0.mlp.experts.{eid}.gate_proj.weight"]
            w_u = base_weights[f"model.language_model.layers.0.mlp.experts.{eid}.up_proj.weight"]
            w_d = base_weights[f"model.language_model.layers.0.mlp.experts.{eid}.down_proj.weight"]
            _, s_gu, r_gu = _block_svd_2d(torch.cat([w_g, w_u], dim=0), n_blocks=n_blocks_gu)
            _, s_dn, r_dn = _block_svd_2d(w_d, n_blocks=n_blocks_dn)
            r_gu_list.append(r_gu)
            s_gu_list.append(s_gu.squeeze(0) * scale_mult)
            r_dn_list.append(r_dn)
            s_dn_list.append(s_dn.squeeze(0) * (2.0 - scale_mult))
        prefix = "base_model.model.model.language_model.layers.0.mlp.experts"
        tensors[f"{prefix}.fura_gate_and_up_r"] = torch.stack(r_gu_list, 0).to(torch.bfloat16)
        tensors[f"{prefix}.fura_gate_and_up_s"] = torch.stack(s_gu_list, 0).to(torch.bfloat16)
        tensors[f"{prefix}.fura_down_r"] = torch.stack(r_dn_list, 0).to(torch.bfloat16)
        tensors[f"{prefix}.fura_down_s"] = torch.stack(s_dn_list, 0).to(torch.bfloat16)

    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "adapter_model.safetensors"))
    return path


class _MockSglLinear(nn.Module):
    def __init__(self, out_features: int, in_features: int, output_sizes=None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.bfloat16))
        self.bias = None
        self.skip_bias_add = False
        if output_sizes is not None:
            self.output_sizes = output_sizes

    def forward(self, x: torch.Tensor):
        return F.linear(x, self.weight, self.bias), None


class _MockFusedMoE(nn.Module):
    def __init__(self, num_experts: int, inter: int, hidden: int) -> None:
        super().__init__()
        self.w13_weight = nn.Parameter(
            torch.zeros(num_experts, 2 * inter, hidden // 2, dtype=torch.uint8),
            requires_grad=False,
        )
        self.w2_weight = nn.Parameter(
            torch.zeros(num_experts, hidden, inter // 2, dtype=torch.uint8),
            requires_grad=False,
        )


class _MockSglQwen4(nn.Module):
    def __init__(self, hidden: int = 64, inter: int = 32, num_experts: int = 4) -> None:
        super().__init__()
        self.model = nn.Module()
        layer0 = nn.Module()
        layer0.self_attn = nn.Module()
        layer0.self_attn.qkv_proj = _MockSglLinear(64 + 32 + 32, hidden, [64, 32, 32])
        layer0.self_attn.o_proj = _MockSglLinear(hidden, hidden)
        layer0.mlp = nn.Module()
        layer0.mlp.shared_expert = nn.Module()
        layer0.mlp.shared_expert.gate_up_proj = _MockSglLinear(2 * inter, hidden, [inter, inter])
        layer0.mlp.shared_expert.down_proj = _MockSglLinear(hidden, inter)
        layer0.mlp.experts = _MockFusedMoE(num_experts, inter, hidden)
        self.model.layers = nn.ModuleList([layer0])


class TestQFuRAAdapter(unittest.TestCase):
    def test_fast_block_svd_and_nvfp4(self):
        torch.manual_seed(0)
        w = torch.randn(64, 128, dtype=torch.float32) * 0.1
        l1, s1, r1 = _block_svd_2d(w, n_blocks=4)
        l2, s2, r2 = _block_svd_2d(w, n_blocks=4)
        self.assertTrue(torch.allclose(l1, l2))
        self.assertTrue(torch.allclose(s1, s2))
        self.assertTrue(torch.allclose(r1, r2))

        p, s_fp8, s_g = quantize_nvfp4(w)
        w_hat = dequantize_nvfp4(p, s_fp8, s_g)
        self.assertGreater(F.cosine_similarity(w.flatten(), w_hat.flatten(), dim=0).item(), 0.99)

        pm, sm, s2m = quantize_nvfp4_modelopt(w)
        w_hat_m = dequantize_nvfp4(pm, sm, s2m)
        self.assertEqual(s2m.ndim, 0)
        self.assertGreater(F.cosine_similarity(w.flatten(), w_hat_m.flatten(), dim=0).item(), 0.99)

    def test_load_config_fields(self):
        cfg = LoadConfig()
        self.assertIsNone(cfg.qfura_adapter)
        self.assertEqual(cfg.qfura_mode, "merge")
        cfg_rt = LoadConfig(qfura_adapter="/tmp/adp", qfura_mode="runtime")
        self.assertEqual(cfg_rt.qfura_adapter, "/tmp/adp")
        self.assertEqual(cfg_rt.qfura_mode, "runtime")

    def test_merge_vs_runtime_and_hotswap(self):
        torch.manual_seed(11)
        hidden, inter, num_experts = 64, 32, 4
        base_dense = {
            "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(64, hidden) * 0.05,
            "model.language_model.layers.0.self_attn.k_proj.weight": torch.randn(32, hidden) * 0.05,
            "model.language_model.layers.0.self_attn.v_proj.weight": torch.randn(32, hidden) * 0.05,
            "model.language_model.layers.0.self_attn.o_proj.weight": torch.randn(hidden, hidden) * 0.05,
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": torch.randn(inter, hidden) * 0.05,
            "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": torch.randn(inter, hidden) * 0.05,
            "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": torch.randn(hidden, inter) * 0.05,
        }
        base_all = dict(base_dense)
        stream = [(k, v.to(torch.bfloat16)) for k, v in base_dense.items()]
        for eid in range(num_experts):
            for proj, shape in (
                ("gate_proj", (inter, hidden)),
                ("up_proj", (inter, hidden)),
                ("down_proj", (hidden, inter)),
            ):
                w = torch.randn(*shape, dtype=torch.float32) * 0.05
                base_key = f"model.language_model.layers.0.mlp.experts.{eid}.{proj}"
                base_all[f"{base_key}.weight"] = w
                p, s_fp8, s2 = quantize_nvfp4_modelopt(w)
                stream.extend(
                    [
                        (f"{base_key}.weight", p),
                        (f"{base_key}.weight_scale", s_fp8),
                        (f"{base_key}.weight_scale_2", s2),
                        (f"{base_key}.input_scale", torch.tensor(0.25, dtype=torch.float32)),
                    ]
                )

        with tempfile.TemporaryDirectory() as td:
            adp_a = _make_synthetic_adapter(Path(td) / "a", base_all, scale_mult=1.25)
            adp_b = _make_synthetic_adapter(Path(td) / "b", base_all, scale_mult=0.70)

            store_a = QFuRAAdapterStore(str(adp_a))
            merged = dict(store_a.wrap_weights_iterator(stream, mode="merge", compute_device=torch.device("cpu")))
            runtime_w = dict(store_a.wrap_weights_iterator(stream, mode="runtime", compute_device=torch.device("cpu")))

            m1 = _MockSglQwen4(hidden, inter, num_experts)
            m2 = _MockSglQwen4(hidden, inter, num_experts)
            for m, wmap in ((m1, merged), (m2, runtime_w)):
                l0 = m.model.layers[0]
                l0.self_attn.qkv_proj.weight.data.copy_(
                    torch.cat(
                        [
                            wmap["model.language_model.layers.0.self_attn.q_proj.weight"],
                            wmap["model.language_model.layers.0.self_attn.k_proj.weight"],
                            wmap["model.language_model.layers.0.self_attn.v_proj.weight"],
                        ],
                        dim=0,
                    )
                )
                l0.self_attn.o_proj.weight.data.copy_(
                    wmap["model.language_model.layers.0.self_attn.o_proj.weight"]
                )
                l0.mlp.shared_expert.gate_up_proj.weight.data.copy_(
                    torch.cat(
                        [
                            wmap["model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"],
                            wmap["model.language_model.layers.0.mlp.shared_expert.up_proj.weight"],
                        ],
                        dim=0,
                    )
                )
                l0.mlp.shared_expert.down_proj.weight.data.copy_(
                    wmap["model.language_model.layers.0.mlp.shared_expert.down_proj.weight"]
                )

            installed = install_qfura_runtime_adapters(m2, store_a, torch.device("cpu"))
            self.assertEqual(installed, 5)
            l0_2 = m2.model.layers[0]
            self.assertIsInstance(l0_2.self_attn.qkv_proj, _QFuRAFusedDenseRuntimeWrapper)
            self.assertIsInstance(l0_2.self_attn.o_proj, _QFuRADenseRuntimeWrapper)

            x = torch.randn(3, hidden, dtype=torch.bfloat16)
            qkv1, _ = m1.model.layers[0].self_attn.qkv_proj(x)
            qkv2, _ = l0_2.self_attn.qkv_proj(x)
            self.assertGreater(
                F.cosine_similarity(qkv1.float().flatten(), qkv2.float().flatten(), dim=0).item(),
                0.9999,
            )

            # In-place hot-swap preserves tensor storage addresses (CUDA graph compatible)
            o_ptr = l0_2.self_attn.o_proj.r_eff.data_ptr()
            qkv_ptr = l0_2.self_attn.qkv_proj.r_eff_stack.data_ptr()
            moe_ptr = l0_2.mlp.experts._qfura_r1_eff.data_ptr()
            o_before, _ = l0_2.self_attn.o_proj(x)

            swap_qfura_adapter(m2, str(adp_b))
            self.assertEqual(l0_2.self_attn.o_proj.r_eff.data_ptr(), o_ptr)
            self.assertEqual(l0_2.self_attn.qkv_proj.r_eff_stack.data_ptr(), qkv_ptr)
            self.assertEqual(l0_2.mlp.experts._qfura_r1_eff.data_ptr(), moe_ptr)

            o_after, _ = l0_2.self_attn.o_proj(x)
            self.assertFalse(torch.allclose(o_before, o_after, atol=1e-2))


if __name__ == "__main__":
    unittest.main()
