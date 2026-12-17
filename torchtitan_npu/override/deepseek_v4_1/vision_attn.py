# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek-V4.1 ViT inner attention override backed by ``cann_ops_transformer.flash_attn``."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
from torchtitan.config import derive, override
from torchtitan.tools.logging import logger

from torchtitan_npu.models.deepseek_v4_1.vision.encoder import VisionInnerAttention
from torchtitan_npu.patches.torch_npu.device import is_a5

_SUPPORTED_HEAD_DIMS = frozenset({64, 72, 128, 256})
_SUPPORTED_DTYPES = frozenset({torch.bfloat16, torch.float16})
_MASK_MODE_DENSE = 0
_LAYOUT_BSND = "BSND"
_FALLBACK_TO_SDPA = object()


def _is_npu_a5_device(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "npu" and is_a5()


def _load_flash_attn_ops():
    try:
        import cann_ops_transformer  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("vision_attn.asc requires cann_ops_transformer on Ascend 950") from exc
    ops_ns = getattr(torch.ops, "cann_ops_transformer", None)
    flash_attn = None if ops_ns is None else getattr(ops_ns, "flash_attn", None)
    flash_attn_metadata = None if ops_ns is None else getattr(ops_ns, "flash_attn_metadata", None)
    if flash_attn is None or flash_attn_metadata is None:
        raise RuntimeError(
            "vision_attn.asc requires torch.ops.cann_ops_transformer.flash_attn and "
            "flash_attn_metadata, which are missing from the installed cann_ops_transformer build"
        )
    return flash_attn, flash_attn_metadata


def _prefix_seqused(valid: torch.Tensor) -> tuple[bool, torch.Tensor | None]:
    if bool(valid.all().item()):
        return True, None
    lengths = valid.sum(dim=-1, dtype=torch.int32)
    prefix_mask = torch.arange(valid.shape[-1], device=valid.device)[None, :] < lengths[:, None]
    if not bool(torch.equal(valid.to(torch.bool), prefix_mask)):
        return False, None
    return True, lengths


class _FlashAttentionContext(NamedTuple):
    flash_attn: Callable
    seqused: torch.Tensor | None
    metadata: torch.Tensor


def _build_context(
    *,
    num_heads: int,
    head_dim: int,
    seqused: torch.Tensor | None,
    batch_size: int,
    seqlen: int,
    grad_enabled: bool,
) -> _FlashAttentionContext:
    flash_attn, flash_attn_metadata = _load_flash_attn_ops()
    metadata = flash_attn_metadata(
        num_heads_q=num_heads,
        num_heads_kv=num_heads,
        head_dim=head_dim,
        seqused_q=seqused,
        seqused_kv=seqused,
        batch_size=batch_size,
        max_seqlen_q=seqlen,
        max_seqlen_kv=seqlen,
        mask_mode=_MASK_MODE_DENSE,
        win_left=-1,
        win_right=-1,
        layout_q=_LAYOUT_BSND,
        layout_kv=_LAYOUT_BSND,
        layout_out=_LAYOUT_BSND,
        is_grad_enabled=grad_enabled,
    )
    return _FlashAttentionContext(flash_attn, seqused, metadata)


class AscVisionInnerAttention(VisionInnerAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(VisionInnerAttention.Config):
        pass

    def __init__(self, config: Config):
        super().__init__(config)
        self._warned_fallback_reasons: set[str] = set()

    def _warn_once(self, reason_key: str, message: str) -> None:
        if reason_key not in self._warned_fallback_reasons:
            self._warned_fallback_reasons.add(reason_key)
            logger.warning("vision_attn.asc falling back to SDPA: %s", message)

    def _can_use_flash_attn(self, tensor: torch.Tensor, head_dim: int, *, check_device: bool = True) -> bool:
        if check_device and not _is_npu_a5_device(tensor):
            self._warn_once(
                f"device:{tensor.device.type}",
                f"expected Ascend 950 NPU device, got device={tensor.device}",
            )
            return False
        if tensor.dtype not in _SUPPORTED_DTYPES:
            self._warn_once(
                f"dtype:{tensor.dtype}",
                f"expected bfloat16/float16, got dtype={tensor.dtype}",
            )
            return False
        if head_dim not in _SUPPORTED_HEAD_DIMS:
            self._warn_once(
                f"head_dim:{head_dim}",
                f"head_dim={head_dim} not in supported {sorted(_SUPPORTED_HEAD_DIMS)}",
            )
            return False
        return True

    def prepare_context(
        self,
        x: torch.Tensor,
        grids: torch.Tensor,
        valid: torch.Tensor,
        *,
        num_heads: int,
        head_dim: int,
        grad_enabled: bool,
    ) -> Any:
        del valid
        if not self._can_use_flash_attn(x, head_dim):
            return _FALLBACK_TO_SDPA
        if x.ndim == 2:
            batch_size = 1
            seqlen = x.shape[0]
            seqused = None
        else:
            batch_size = x.shape[0]
            seqlen = x.shape[1]
            lengths = (grids[:, 0] * grids[:, 1]).to(torch.long).clamp(0, seqlen)
            # Dense BSND path is faster than variable-length seqused when all images fill seqlen.
            seqused = None if bool(lengths.eq(seqlen).all().item()) else lengths.to(device=x.device, dtype=torch.int32)
        return _build_context(
            num_heads=num_heads,
            head_dim=head_dim,
            seqused=seqused,
            batch_size=batch_size,
            seqlen=seqlen,
            grad_enabled=grad_enabled,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        valid: torch.Tensor,
        *,
        unbatched: bool = False,
        attn_context: Any = None,
    ) -> torch.Tensor:
        batch_size, seqlen, num_heads, head_dim = q.shape
        if attn_context is _FALLBACK_TO_SDPA or not self._can_use_flash_attn(
            q, head_dim, check_device=attn_context is None
        ):
            return super().forward(q, k, v, valid, unbatched=unbatched)

        if attn_context is None:
            if unbatched:
                seqused = None
            else:
                is_prefix, seqused = _prefix_seqused(valid)
                if not is_prefix:
                    self._warn_once("mask:non_prefix", "non-prefix valid mask cannot be represented by seqused")
                    return super().forward(q, k, v, valid, unbatched=False)
            grad_enabled = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
            attn_context = _build_context(
                num_heads=num_heads,
                head_dim=head_dim,
                seqused=seqused,
                batch_size=batch_size,
                seqlen=seqlen,
                grad_enabled=grad_enabled,
            )

        flash_attn, seqused, metadata = attn_context
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        out, _ = flash_attn(
            q,
            k,
            v,
            seqused_q=seqused,
            seqused_kv=seqused,
            attn_mask=None,
            metadata=metadata,
            softmax_scale=head_dim**-0.5,
            mask_mode=_MASK_MODE_DENSE,
            win_left=-1,
            win_right=-1,
            max_seqlen_q=seqlen,
            max_seqlen_kv=seqlen,
            layout_q=_LAYOUT_BSND,
            layout_kv=_LAYOUT_BSND,
            layout_out=_LAYOUT_BSND,
            return_softmax_lse=False,
        )
        if not unbatched and seqused is not None:
            out = out.masked_fill(~valid[:, :, None, None], 0.0)
        return out


@override(
    target=VisionInnerAttention.Config,
    exact=True,
    description="Use cann_ops_transformer.flash_attn for DeepSeek-V4.1 ViT on Ascend 950",
)
def asc(cfg: VisionInnerAttention.Config) -> AscVisionInnerAttention.Config:
    return derive(cfg, AscVisionInnerAttention.Config)
