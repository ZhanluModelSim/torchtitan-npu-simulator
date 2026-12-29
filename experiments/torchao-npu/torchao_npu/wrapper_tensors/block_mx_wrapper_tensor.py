# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from threading import Lock
from typing import Any, cast

import torch
from torch import nn
from torch.distributed._tensor import DTensor
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torchao.prototype.moe_training.utils import unwrap_weight

from torchao_npu.ops.block_mx_ops import (
    to_block_mx_then_bmm,
    to_block_mx_then_grouped_mm,
    to_block_mx_then_mm,
)
from torchao_npu.quantization import _SUPPORTED_HP_DTYPES
from torchao_npu.quantization.quant_configs import (
    BlockMXQuantizeConfig,
    MXQuantizeConfig,
)
from torchao_npu.quantization.transform import register_parameter_swap_handler
from torchao_npu.quantized_tensors.base_quantized_tensor import BaseQuantizedTensor
from torchao_npu.quantized_tensors.block_mx_tensor import BlockMXTensor
from torchao_npu.quantized_tensors.mx_tensor import MXTensor
from torchao_npu.wrapper_tensors.base_wrapper_tensor import (
    BaseTrainingWeightWrapperTensor,
    _pad_uneven_shard_dim0,
)

_logger = logging.getLogger(__name__)
_warning_lock = Lock()


def _prequantize_fallback(
    shape: torch.Size, outer_size: torch.Size, world_size: int, config: BlockMXQuantizeConfig
) -> tuple[tuple[int, ...], str] | None:
    """Decide from dimensions common to the entire FSDP shard group."""
    dtype = config.fsdp_prequantize_dtype
    if dtype not in ("fp8", "mxfp4"):
        raise ValueError(f"Unsupported fsdp_prequantize_dtype value '{dtype}'")
    # FSDP only permits uneven shards on dim 0. A change to any trailing
    # extent identifies a matrix-axis split, even for stacked [E, 2, F, D].
    if shape[1:] != outer_size[1:]:
        return tuple(shape), f"non-dim-0 sharding of {tuple(outer_size)} cannot reassemble multiple components"
    if dtype == "fp8" and len(shape) == 2 and outer_size[0] % world_size:
        # scale2 counts packed row blocks. Padding it to the weight row count
        # corrupts the layout even when every individual chunk is aligned.
        return tuple(outer_size), "uneven dim-0 sharding of a 2D FP8 weight cannot preserve scale2 layout"
    chunk = -(-outer_size[0] // world_size)
    if chunk * (world_size - 1) >= outer_size[0]:
        return tuple(outer_size), "dim-0 sharding would produce an empty shard"
    if dtype == "mxfp4":
        assert config.mxfp4_fake_quantize_config is not None
        alignment = 2 * config.mxfp4_fake_quantize_config.block_size
        if shape[-1] % alignment:
            return tuple(shape), f"last dimension must be divisible by {alignment}"
    else:
        alignment = 2 * config.block_size
        if shape[-2] % alignment or shape[-1] % alignment:
            return tuple(shape), f"last two dimensions must be divisible by {alignment}"
    return None


def _warn_fallback_once(module, mesh, dtype, shape, reason):
    # Offload can replace the local wrapper between calls. Keep the registry
    # on the owning module, shared across equivalent layers by the trainer.
    context = getattr(module, "_fsdp_prequantize_diagnostics", None)
    if context is None:
        if isinstance(mesh, DeviceMesh) and mesh.get_local_rank() != 0:
            return
        name = type(module).__qualname__ if module is not None else "<unknown>"
        seen = vars(module).setdefault("_fsdp_prequantize_warned", set()) if module is not None else set()
    else:
        name, seen = context
        if seen is None:
            return
    key = (name, dtype, shape, mesh.size(), reason)
    with _warning_lock:
        if key in seen:
            return
        seen.add(key)
    _logger.warning(
        "[FSDP Prequantize] module=%s dtype=%s shard_mesh_size=%d shape=%s: "
        "%s; using high-precision all-gather, compute quantization unchanged",
        name,
        dtype,
        mesh.size(),
        shape,
        reason,
    )


def _managed_inner_tensors(tensor: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return the storage-owning tensors FSDP must free on reshard.

    For quantized inner tensors FSDP cannot resize a wrapper subclass's own
    storage, so return its flattened component tensors instead. For a plain
    high-precision tensor the tensor itself owns the storage.
    """
    if isinstance(tensor, BaseQuantizedTensor):
        names, _ = tensor.__tensor_flatten__()
        return tuple(getattr(tensor, name) for name in names)
    return (tensor,)


def _same_tensor_elements(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    """Whether two tensors are the same object/storage view.

    A size-1 non-offload mesh reuses the sharded parameter itself as the
    unsharded parameter. ``copy_(self)`` still bumps the version counter and
    breaks autograd, so callers must skip that no-op.
    """
    if lhs is rhs:
        return True
    if lhs.device.type == "meta" or rhs.device.type == "meta":
        return False
    return bool(
        lhs.shape == rhs.shape
        and lhs.dtype == rhs.dtype
        and lhs.stride() == rhs.stride()
        and lhs.storage_offset() == rhs.storage_offset()
        and lhs.untyped_storage().data_ptr() == rhs.untyped_storage().data_ptr()
    )


def _shares_storage(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    """Whether two tensors (or their quantized components) share storage."""
    if lhs is rhs:
        return True
    lhs_parts = _managed_inner_tensors(lhs) if isinstance(lhs, BaseQuantizedTensor) else (lhs,)
    rhs_parts = _managed_inner_tensors(rhs) if isinstance(rhs, BaseQuantizedTensor) else (rhs,)
    for lhs_part in lhs_parts:
        for rhs_part in rhs_parts:
            if lhs_part.device.type == "meta" or rhs_part.device.type == "meta":
                continue
            if lhs_part.untyped_storage().data_ptr() == rhs_part.untyped_storage().data_ptr():
                return True
    return False


def _copy_tensor_elements_(dst: torch.Tensor, src: torch.Tensor, *, non_blocking: bool = False) -> None:
    """Copy matching tensor elements, routing sub-byte FP4 through uint8.

    ``aclnnInplaceCopy`` does not support ``DT_FLOAT4_E2M1`` on Ascend, so a
    direct ``copy_`` on MXFP4 ``qdata`` raises error 161002. Copy the packed
    bytes instead; a uint8 view needs no conversion.
    """
    if dst.dtype is torch.float4_e2m1fn_x2:
        dst.view(torch.uint8).copy_(src.view(torch.uint8), non_blocking=non_blocking)
    else:
        dst.copy_(src, non_blocking=non_blocking)


def _copy_tensor_data_in_place_(dst: torch.Tensor, src: torch.Tensor) -> bool:
    """Copy ``src`` into FSDP-managed ``dst`` storage if layouts match."""
    if type(dst) is not type(src) or dst.shape != src.shape or dst.dtype != src.dtype:
        return False
    if isinstance(dst, BaseQuantizedTensor):
        src_quant = cast("BaseQuantizedTensor", src)
        dst_names, _ = dst.__tensor_flatten__()
        src_names, _ = src_quant.__tensor_flatten__()
        if dst_names != src_names:
            return False
        for name in dst_names:
            dst_part = getattr(dst, name)
            src_part = getattr(src_quant, name)
            if dst_part.shape != src_part.shape or dst_part.dtype != src_part.dtype:
                return False
        for name in dst_names:
            dst_part = getattr(dst, name)
            src_part = getattr(src_quant, name)
            if not _same_tensor_elements(dst_part, src_part):
                _copy_tensor_elements_(dst_part, src_part)
        return True
    if not _same_tensor_elements(dst, src):
        _copy_tensor_elements_(dst, src, non_blocking=True)
    return True


class BlockMXTrainingWeightWrapperTensor(BaseTrainingWeightWrapperTensor):
    """Applies block MX quantized matmul on NPU.

    Performs a **real** block MX matmul using
    ``to_block_mx_then_mm`` / ``to_block_mx_then_grouped_mm``.

    When ``weight_config.mxfp4_fake_quantize_config`` is set, weights are
    pre-quantized to MXFP4 before the block MX matmul.

    When ``weight_config.fsdp_prequantize`` is set, the sharded weight is
    quantized prior to FSDP communication when the shard layout and alignment
    allow it; otherwise the high-precision shard is gathered and quantized at
    compute time.
    """

    _data: torch.Tensor
    weight_config: BlockMXQuantizeConfig
    activation_config: MXQuantizeConfig

    def __init__(
        self,
        tensor: torch.Tensor,
        weight_config: BlockMXQuantizeConfig | None = None,
        activation_config: MXQuantizeConfig | None = None,
    ):
        if weight_config is None:
            raise ValueError(f"`weight_config` is required for {type(self).__name__}.")

        if activation_config is None:
            raise ValueError(f"`activation_config` is required for {type(self).__name__}.")

        if type(weight_config) is not BlockMXQuantizeConfig:
            raise ValueError(f"Only `BlockMXQuantizeConfig` is supported for `weight_config` in {type(self).__name__}.")

        if type(activation_config) is not MXQuantizeConfig:
            raise ValueError(f"Only `MXQuantizeConfig` is supported for `activation_config` in {type(self).__name__}.")

        super().__init__(tensor, weight_config=weight_config, activation_config=activation_config)

    def to_inference_weight(self) -> MXTensor:
        """Quantize the master weight into its inference-time :class:`MXTensor`.

        Training quantizes the stored weight's last axis (``block_mx_quantize``
        runs on the transposed operand along axis -2, i.e. the stored last axis),
        so quantizing axis -1 here reproduces the quantized weight used in
        training's forward.

        With mxfp4-QAT enabled the weight is served as MXFP4: training's QAT
        pre-pass quantizes the same stored last axis, so an
        :class:`MXTensor` built from the nested FP4 config matches it exactly.
        Otherwise the block-MX FP8 quantization is converted to the equivalent
        single-axis :class:`MXTensor` along the stored last dim (see
        :meth:`~torchao_npu.quantized_tensors.block_mx_tensor.BlockMXTensor.to_mx_tensor`).
        """
        mxfp4_config = self.weight_config.mxfp4_fake_quantize_config
        if mxfp4_config is not None:
            return MXTensor.from_hp(
                self._data,
                quant_config=mxfp4_config,
                axis=-1,
                act_quant_config=self.activation_config,
            )
        else:
            return BlockMXTensor.from_hp(
                self._data,
                quant_config=self.weight_config,
                act_quant_config=self.activation_config,
            ).to_mx_tensor(quant_axis=-1)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}

        if func in (torch.mm, torch.matmul):
            # 2D matmul: A @ B where B is the wrapped weight [K, N]
            return cls._block_mx_mm(args, kwargs)

        elif func is torch._grouped_mm:
            # Grouped matmul: A @ B[E,K,N] with offs=group_list
            return cls._block_mx_grouped_mm(args, kwargs)

        elif func is torch.nn.functional.linear:
            # Linear: A @ weight.T + bias, weight is [N, K]
            return cls._block_mx_linear(args, kwargs)

        elif func is torch.addmm:
            # addmm: bias + A @ B where B is the wrapped weight
            return cls._block_mx_addmm(args, kwargs)

        elif func is torch.bmm:
            # bmm: A @ B where both are 3D and B is the wrapped weight
            return cls._block_mx_bmm(args, kwargs)

        else:
            with torch._C.DisableTorchFunctionSubclass():
                return func(*args, **kwargs)

    def fsdp_pre_all_gather(
        self,
        mesh: DeviceMesh,
        outer_size: torch.Size,
        outer_stride: tuple[int, ...],
        module: nn.Module,
        mp_policy: MixedPrecisionPolicy,
    ):
        """Pre-quantize the local shard before all_gather.

        On a multi-rank mesh with ``fsdp_prequantize`` set, the shard is
        quantized and the quantized results instead of the high precision shard
        are all-gathered and reassembled in :meth:`fsdp_post_all_gather`.
        Otherwise (without this flag, or on a size-1 mesh where no true
        all-gather communication is executed), the high precision shard is
        all-gathered.

        Unsupported layouts use the same high-precision path as an unselected
        weight. Metadata distinguishes this from the size-1 post quantization.
        """
        prequantize = self.weight_config.fsdp_prequantize and mesh.size() > 1
        fallback = (
            _prequantize_fallback(self._data.shape, outer_size, mesh.size(), self.weight_config)
            if prequantize
            else None
        )
        if prequantize and fallback is None:
            if self.weight_config.fsdp_prequantize_dtype == "fp8":
                quantized = BlockMXTensor.from_hp(
                    self._data,
                    quant_config=self.weight_config,
                    axis=-1,
                    act_quant_config=self.activation_config,
                )

            else:
                assert self.weight_config.mxfp4_fake_quantize_config is not None, "mxfp4_fake_quantize_config is None"
                quantized = MXTensor.from_hp(
                    self._data,
                    quant_config=self.weight_config.mxfp4_fake_quantize_config,
                    axis=-1,
                    act_quant_config=self.activation_config,
                )

            quantized = quantized.to(mp_policy.param_dtype)
            tensor_names, tensor_attrs = quantized.__tensor_flatten__()
            all_gather_inputs = tuple(getattr(quantized, name) for name in tensor_names)

            # Uneven dim-0 sharding (e.g. 3 experts over 2 ranks): every
            # component shares the leading expert dim, so pad all of them to the
            # largest chunk and stash the logical dim0 for post to trim back.
            if outer_size[0] % mesh.size() != 0:
                all_gather_inputs = _pad_uneven_shard_dim0(all_gather_inputs, outer_size, mesh.size())
                tensor_attrs = {**tensor_attrs, "_uneven_logical_dim0": outer_size[0]}

            return all_gather_inputs, tensor_attrs

        elif mesh.size() == 1:
            # A size-1 mesh runs no collective: FSDP would only copy the payload
            # into an all-gather buffer. Return an empty payload so that buffer
            # stays at zero bytes; ``fsdp_post_all_gather`` rebuilds the unsharded
            # weight from the full sharded weight and stages it to the payload device.
            dtype = mp_policy.param_dtype or self._data.dtype
            return (torch.empty(0, dtype=dtype, device=self._data.device),), ()

        all_gather_inputs, all_gather_metadata = super().fsdp_pre_all_gather(
            mesh, outer_size, outer_stride, module, mp_policy
        )
        # For one row over multiple ranks the first shard has the full row
        # count but still needs to trim its peers' padding. Non-leading shards
        # must omit the marker so post can restore the original view.
        if mesh.size() > 1 and self._data.shape[1:] == outer_size[1:]:
            all_gather_metadata = {"_uneven_logical_dim0": outer_size[0]}
        if fallback is not None:
            _warn_fallback_once(module, mesh, self.weight_config.fsdp_prequantize_dtype, *fallback)
            all_gather_metadata = {**dict(all_gather_metadata), "_fsdp_prequantize_fallback": True}
        return all_gather_inputs, all_gather_metadata

    def fsdp_singleton_payload_is_empty(self, mesh: DeviceMesh) -> bool:
        """Declare support for the singleton full-shard copy-in substitution.

        Returns ``True`` only for a size-1 mesh, where both halves of the
        contract used by ``grad_accum._collect_cpu_ag_inputs`` hold:

        * ``fsdp_pre_all_gather`` returns an empty payload and empty metadata
          so FSDP allocates no all-gather buffer;
        * ``fsdp_post_all_gather`` accepts the complete source shard in that
          payload with ``metadata=()`` and
          ``all_gather_input_sizes=[padded_sharded_param_size]``, rebuilding
          the wrapper exactly as the non-offload size-1 path does (including
          keeping the master dtype when ``fsdp_prequantize`` is off).

        The batch path bypasses ``FSDPParam.all_gather_inputs`` and therefore
        relies on both halves; a wrapper that only satisfies the first half
        must return ``False`` here.
        """
        return mesh.size() == 1

    def fsdp_post_all_gather(
        self,
        all_gather_outputs: tuple[torch.Tensor, ...],
        metadata: Any,
        param_dtype: torch.dtype,
        *,
        out: torch.Tensor | None = None,
    ):
        """Rebuild the wrapper tensor from the gathered and potentially quantized components.

        An empty payload marks a size-1 mesh: no collective ran and the sharded
        weight is the full weight. When step 0 has to allocate a fresh
        full-size weight (CPU offload or prequantize), it returns that
        allocation's backing tensors in FSDP's ``_unsharded_inner_tensors`` so
        their storage is freed on reshard; subsequent steps copy the rebuilt
        shard into that managed storage via ``out`` instead of retaining a
        fresh full-size tensor. When the shard already lives on the payload
        device, the rebuilt wrapper aliases it and the empty payload stays
        FSDP's inner tensor, as before. With
        ``fsdp_prequantize`` set the weight is quantized here from that shard
        and retagged to ``param_dtype``; on a multi-rank mesh the gathered
        payload is already quantized unless pre-all-gather fell back to high
        precision for an unsupported shard layout, in which case the fallback
        weight stays in high precision until the compute op, including on out
        reuse. Without the flag the high-precision payload is used as-is; on a
        size-1 mesh that keeps the master dtype instead of casting to
        ``param_dtype``, since the matmul quantizes the weight anyway and the
        cast would only add a full-size copy.
        """
        out_local: BlockMXTrainingWeightWrapperTensor | None = None
        if out is not None:
            if isinstance(out, BlockMXTrainingWeightWrapperTensor):
                out_local = out
            elif isinstance(out, DTensor) and isinstance(out._local_tensor, BlockMXTrainingWeightWrapperTensor):
                # Bind to a local: pyrefly doesn't propagate isinstance narrowing
                # through attribute accesses reliably.
                local: BlockMXTrainingWeightWrapperTensor = out._local_tensor
                out_local = local
            else:
                raise RuntimeError(
                    f"expected out to be {type(self).__name__} or DTensor with "
                    f"local_tensor={type(self).__name__}, but got {type(out)}"
                )

        singleton_payload = False
        reused_out_data = False
        inner_tensor: torch.Tensor | None = None
        # A fresh full-size allocation must be handed to FSDP for release on
        # reshard. That covers the empty-payload size-1 path and a size-1
        # batched high-precision payload that this hook quantizes into new
        # component tensors (FSDP only knows about ``all_gather_outputs``).
        needs_managed_storage = False
        if len(all_gather_outputs) == 1:
            (data,) = all_gather_outputs
            fallback = isinstance(metadata, dict) and metadata.get("_fsdp_prequantize_fallback", False)
            if data.numel() == 0:
                # Size-1 mesh: the payload is FSDP's empty gather buffer, and the
                # sharded weight is the full weight. Under CPU offload, FSDP runs
                # pre-gather on a device copy but invokes this hook on the original
                # CPU shard, so stage it to the gather buffer's device here.
                singleton_payload = True
                if (
                    out_local is not None
                    and self.weight_config.fsdp_prequantize is not True
                    and _copy_tensor_data_in_place_(out_local._data, self._data)
                ):
                    inner_tensor = out_local._data
                    reused_out_data = True
                else:
                    data = self._data.to(device=data.device, non_blocking=True)
            else:
                assert data.dtype in _SUPPORTED_HP_DTYPES, (
                    f"When only one tensor is gathered, it is expected to be in high precision "
                    f"{_SUPPORTED_HP_DTYPES}, got a {data.dtype} tensor."
                )
            needs_managed_storage = singleton_payload

            if inner_tensor is None:
                if self.weight_config.fsdp_prequantize and not fallback:
                    if self.weight_config.fsdp_prequantize_dtype == "fp8":
                        inner_tensor = BlockMXTensor.from_hp(
                            data,
                            quant_config=self.weight_config,
                            axis=-1,
                            act_quant_config=self.activation_config,
                        )
                    elif self.weight_config.fsdp_prequantize_dtype == "mxfp4":
                        mxfp4_config = self.weight_config.mxfp4_fake_quantize_config
                        assert mxfp4_config is not None, "mxfp4_fake_quantize_config is None"
                        inner_tensor = MXTensor.from_hp(
                            data,
                            quant_config=mxfp4_config,
                            axis=-1,
                            act_quant_config=self.activation_config,
                        )
                    else:
                        raise ValueError(
                            f"Unsupported fsdp_prequantize_dtype value '{self.weight_config.fsdp_prequantize_dtype}'"
                        )
                    needs_managed_storage = True
                else:
                    # Trim to the stashed EP-local dim-0; ``out.size(0)`` is the
                    # global count when ``out`` is an outer DTensor, which underflows.
                    logical_dim0 = metadata.get("_uneven_logical_dim0") if isinstance(metadata, dict) else None
                    if logical_dim0 is not None and data.size(0) > logical_dim0:
                        inner_tensor = data.narrow(0, 0, logical_dim0)
                    else:
                        inner_tensor = data
                    # FSDP2 hands non-dim-0 shards a dim-0-flattened gather view on
                    # out-reuse; the buffer is logical row-major, so a plain view
                    # restores the local shape. dim-0 shards can't empty here: the
                    # FSDP plan moves sharding off dim 0 once shards > experts.
                    if out is not None and logical_dim0 is None:
                        restore_out = out._local_tensor if isinstance(out, DTensor) else out
                        if inner_tensor.shape != restore_out.shape:
                            inner_tensor = inner_tensor.view(restore_out.shape)
                    singleton_full_weight = singleton_payload or (
                        isinstance(metadata, dict) and metadata.get("_singleton_batch_full_weight") is True
                    )
                    if not singleton_full_weight:
                        assert inner_tensor.dtype == param_dtype, (
                            f"HP gather dtype {inner_tensor.dtype} != param_dtype {param_dtype}"
                        )

        else:
            # Trim the zero pad tail that ``fsdp_pre_all_gather`` added under uneven
            # dim-0 sharding, before rebuilding.
            logical_dim0 = metadata.get("_uneven_logical_dim0") if isinstance(metadata, dict) else None
            if logical_dim0 is not None:
                gathered: tuple[torch.Tensor, ...] = tuple(t.narrow(0, 0, logical_dim0) for t in all_gather_outputs)
            else:
                gathered = all_gather_outputs

            if len(all_gather_outputs) == 2:
                inner_tensor = MXTensor.__tensor_unflatten__(
                    dict(zip(MXTensor.tensor_data_names, gathered, strict=True)), metadata, None, None
                )

            elif len(all_gather_outputs) == 3:
                # Inverse of ``fsdp_pre_all_gather``'s flatten. ``outer_size`` /
                # ``outer_stride`` are unused by the class's unflatten. So None is passed.
                inner_tensor = BlockMXTensor.__tensor_unflatten__(
                    dict(zip(BlockMXTensor.tensor_data_names, gathered, strict=True)),
                    metadata,
                    None,
                    None,
                )

            else:
                raise RuntimeError(
                    "Expect `len(all_gather_outputs)` in (1, 2, 3), got "
                    f"`len(all_gather_outputs)` == {len(all_gather_outputs)}"
                )

        assert inner_tensor is not None

        # Quantized tensors only retag their logical dtype here. A high-precision
        # tensor is used as-is: on a size-1 mesh a cast to ``param_dtype`` would add a
        # full-size copy that the matmul quantizes away anyway.
        if isinstance(inner_tensor, BaseQuantizedTensor):
            inner_tensor = inner_tensor.to(param_dtype)

        if out_local is None:
            # Training step 0: build a new wrapper. On a multi-rank mesh the
            # returned ``all_gather_outputs`` become FSDP's inner tensors: it
            # frees and re-allocates their storage as the gather buffers, so
            # ``_data`` aliases them because it is rewritten on every step. The
            # size-1 payload is empty: if we allocated a fresh full-size weight,
            # hand FSDP its storage owners so reshard() can release it. If the
            # unsharded wrapper aliases the sharded parameter (no-offload), keep
            # the empty payload; freeing that storage would corrupt the shard.
            output = type(self)(
                inner_tensor,
                activation_config=self.activation_config,
                weight_config=self.weight_config,
            )
            inner_tensors = all_gather_outputs
            if needs_managed_storage and not _shares_storage(inner_tensor, self._data):
                inner_tensors = _managed_inner_tensors(inner_tensor)
            return output, inner_tensors

        # Training step 1+: the pre-allocated unsharded param, bare or wrapped
        # in DTensor. Reuse its storage when possible; the configs are restored
        # from the sharded wrapper (FSDP2 hands over a shallow copy of it).
        if needs_managed_storage and not reused_out_data and _copy_tensor_data_in_place_(out_local._data, inner_tensor):
            inner_tensor = out_local._data
        out_local._data = inner_tensor
        out_local.activation_config = self.activation_config
        out_local.weight_config = self.weight_config
        return None

    # ------------------------------------------------------------------
    # Per-op helpers
    # ------------------------------------------------------------------

    @classmethod
    def _block_mx_mm(cls, args, kwargs):
        A, B = args[0], args[1]
        assert not isinstance(A, cls), f"A should not be a {cls.__name__}"
        assert isinstance(B, cls), f"B should be a {cls.__name__}"

        B_data = unwrap_weight(B)

        with torch._C.DisableTorchFunctionSubclass():
            return to_block_mx_then_mm(A, B_data, B.activation_config, B.weight_config)  # type: ignore

    @classmethod
    def _block_mx_grouped_mm(cls, args, kwargs):
        A, B = args[0], args[1]
        assert not isinstance(A, cls), f"A should not be a {cls.__name__}"
        assert isinstance(B, cls), f"B should be a {cls.__name__}"

        group_list = args[2] if len(args) > 2 else kwargs.get("offs")
        B_data = unwrap_weight(B)

        with torch._C.DisableTorchFunctionSubclass():
            return to_block_mx_then_grouped_mm(A, B_data, group_list, B.activation_config, B.weight_config)  # type: ignore

    @classmethod
    def _block_mx_linear(cls, args, kwargs):
        # F.linear(A, weight, bias) — weight is [N, K], A @ weight.T + bias
        A, B = args[0], args[1]
        assert not isinstance(A, cls), f"A should not be a {cls.__name__}"
        assert isinstance(B, cls), f"B should be a {cls.__name__}"

        B_data = unwrap_weight(B)
        bias = args[2] if len(args) > 2 else kwargs.get("bias")

        with torch._C.DisableTorchFunctionSubclass():
            result = to_block_mx_then_mm(A, B_data.T, B.activation_config, B.weight_config)  # type: ignore
            if bias is not None:
                result = result + bias
            return result

    @classmethod
    def _block_mx_addmm(cls, args, kwargs):
        # addmm(bias, A, B) — bias + A @ B
        bias, A, B = args[0], args[1], args[2]
        assert not isinstance(A, cls), f"A should not be a {cls.__name__}"
        assert isinstance(B, cls), f"B should be a {cls.__name__}"

        B_data = unwrap_weight(B)

        with torch._C.DisableTorchFunctionSubclass():
            result = to_block_mx_then_mm(A, B_data, B.activation_config, B.weight_config)  # type: ignore
            result = result + bias
            return result

    @classmethod
    def _block_mx_bmm(cls, args, kwargs):
        # bmm(A, B) — both 3D batched matmul, B is the wrapped weight
        A, B = args[0], args[1]
        assert not isinstance(A, cls), f"A should not be a {cls.__name__}"
        assert isinstance(B, cls), f"B should be a {cls.__name__}"

        B_data = unwrap_weight(B)

        with torch._C.DisableTorchFunctionSubclass():
            return to_block_mx_then_bmm(A, B_data, B.activation_config, B.weight_config)  # type: ignore


@register_parameter_swap_handler(BlockMXQuantizeConfig)
def _(
    module: nn.Module,
    param_fqn: str,
    param: nn.Parameter,
    extra_args: tuple[Any, ...] = (),
):
    from torchao_npu.configs import ParamSwapConfig

    config: ParamSwapConfig = extra_args[0]

    if not isinstance(config, ParamSwapConfig):
        raise ValueError(f"extra_args[0] must be a ParamSwapConfig, got {type(config).__name__}.")

    if config.activation_config is not None and type(config.activation_config) is not MXQuantizeConfig:
        raise ValueError(
            f"activation_config must be {MXQuantizeConfig.__name__}, got {type(config.activation_config).__name__}."
        )

    if config.weight_config is not None and type(config.weight_config) is not BlockMXQuantizeConfig:
        raise ValueError(
            f"weight_config must be {BlockMXQuantizeConfig.__name__}, got {type(config.weight_config).__name__}."
        )

    return nn.Parameter(
        data=BlockMXTrainingWeightWrapperTensor(
            param.data.detach(),
            activation_config=config.activation_config,
            weight_config=config.weight_config,
        ),
        requires_grad=param.requires_grad,
    )


# Safe-unpickling allowlist: DCP loads checkpoints with torch.load(weights_only=True).
torch.serialization.add_safe_globals([BlockMXTrainingWeightWrapperTensor])
