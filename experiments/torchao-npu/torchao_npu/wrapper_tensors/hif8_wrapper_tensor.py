# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.utils._pytree as pytree
from torch import nn
from torch.distributed._tensor import DTensor
from torchao.prototype.moe_training.utils import unwrap_weight

from torchao_npu.ops import hif8_delayed
from torchao_npu.ops.hif8_ops import to_hif8_then_bmm, to_hif8_then_grouped_mm, to_hif8_then_mm
from torchao_npu.quantization.quant_configs import HiF8QuantizeConfig
from torchao_npu.quantization.transform import register_parameter_swap_handler
from torchao_npu.wrapper_tensors.base_wrapper_tensor import BaseTrainingWeightWrapperTensor

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.fsdp import MixedPrecisionPolicy


class HiF8TrainingWeightWrapperTensor(BaseTrainingWeightWrapperTensor):
    """Applies real per-tensor HiF8 quantized matmul on NPU."""

    @property
    def _hif8_weight_config(self) -> HiF8QuantizeConfig:
        return cast("HiF8QuantizeConfig", self.weight_config)

    @property
    def _hif8_activation_config(self) -> HiF8QuantizeConfig:
        return cast("HiF8QuantizeConfig", self.activation_config)

    # Persistent per-parameter HiF8 scale state, present only under delayed
    # scaling (DTS) -- ``None`` is current scaling, and then nothing here is
    # read or allocated. Plain tensor attributes rather than fields of a state
    # object: the tensor-subclass flatten protocol tracks named attributes, so
    # a wrapping object would have to be flattened out through properties
    # anyway, while *also* being reachable through ``__tensor_flatten__``'s
    # metadata dict -- which Dynamo's guard building inspects for embedded
    # tensors and crashes on. See ``_hif8_state_names`` below.
    #
    # Slot layout, matching ``torchao_npu.ops.hif8_delayed``: weight ``(1,)``
    # is ``[weight scale]``; activation ``(2,)`` is
    # ``[activation scale, grad scale]``.
    _hif8_weight_scale: torch.Tensor | None = None
    _hif8_activation_scale: torch.Tensor | None = None

    @staticmethod
    def __new__(
        cls,
        tensor: torch.Tensor,
        weight_config: HiF8QuantizeConfig | None = None,
        activation_config: HiF8QuantizeConfig | None = None,
        hif8_weight_scale: torch.Tensor | None = None,
        hif8_activation_scale: torch.Tensor | None = None,
    ):
        # Python hands the same arguments to __new__ and __init__, and the base
        # class's __new__ takes only the two configs, so the scale tensors have
        # to be swallowed here. The wrapper's metadata comes from ``tensor``
        # alone, so there is nothing for them to contribute.
        del hif8_weight_scale, hif8_activation_scale
        return BaseTrainingWeightWrapperTensor.__new__(
            cls, tensor, weight_config=weight_config, activation_config=activation_config
        )

    def __init__(
        self,
        tensor: torch.Tensor,
        weight_config: HiF8QuantizeConfig | None = None,
        activation_config: HiF8QuantizeConfig | None = None,
        hif8_weight_scale: torch.Tensor | None = None,
        hif8_activation_scale: torch.Tensor | None = None,
    ):
        if weight_config is None:
            raise ValueError(f"`weight_config` is required for {type(self).__name__}.")

        if activation_config is None:
            raise ValueError(f"`activation_config` is required for {type(self).__name__}.")

        if not isinstance(weight_config, HiF8QuantizeConfig):
            raise ValueError(f"Only `HiF8QuantizeConfig` is supported for `weight_config` in {type(self).__name__}.")

        if not isinstance(activation_config, HiF8QuantizeConfig):
            raise ValueError(
                f"Only `HiF8QuantizeConfig` is supported for `activation_config` in {type(self).__name__}."
            )

        if weight_config.quant_mode != "pertensor":
            raise ValueError(
                f"`weight_config.quant_mode` must be 'pertensor' for {type(self).__name__}, "
                f"got {weight_config.quant_mode!r}."
            )

        if activation_config.quant_mode != "pertensor":
            raise ValueError(
                f"`activation_config.quant_mode` must be 'pertensor' for {type(self).__name__}, "
                f"got {activation_config.quant_mode!r}."
            )

        if weight_config != activation_config:
            raise ValueError(
                f"`weight_config` and `activation_config` must be equal in {type(self).__name__}, "
                f"got weight_config={weight_config}, activation_config={activation_config}."
            )

        if (hif8_weight_scale is None) != (hif8_activation_scale is None):
            raise ValueError(
                f"{type(self).__name__} needs both HiF8 scale tensors or neither (both absent = current scaling)."
            )

        super().__init__(
            tensor,
            weight_config=weight_config,
            activation_config=activation_config,
        )
        self._hif8_weight_scale = hif8_weight_scale
        self._hif8_activation_scale = hif8_activation_scale

    def _hif8_state_names(self) -> list[str]:
        """Tensor attributes beyond ``_data`` that this wrapper has to keep.

        Every place below that carries HiF8 state across a wrapper rebuild
        (``__torch_dispatch__``, ``__deepcopy__``, the flatten protocol, the
        FSDP2 hooks) goes through this list, so a new attribute is added in
        one place.

        Conditional, so a current-scaling wrapper flattens to exactly
        ``["_data"]`` as it did before DTS existed. ``__init__`` keeps the two
        scale tensors from ever being half-present.

        These names must also reach ``__tensor_flatten__``'s *first* return
        value and nowhere else. The ``metadata`` dict is for non-tensor,
        guard-comparable attributes: Dynamo's ``TENSOR_SUBCLASS_METADATA_MATCH``
        guard ``deepcopy()``s it, which crashes if it holds a live tensor that
        happens to be a ``FunctionalTensor`` outside its
        ``FunctionalTensorMode``. Reaching the same tensor a second time
        through metadata fails several different ways depending on the code
        path ("Attempting to use FunctionalTensor on its own", "Cannot wrap a
        Tensor that has already been wrapped by this instance of Dynamo",
        spurious guard-comparison failures).
        """
        if self._hif8_weight_scale is None:
            return []
        return ["_hif8_weight_scale", "_hif8_activation_scale"]

    def _carry_hif8_state_from(self, src: "HiF8TrainingWeightWrapperTensor | None") -> None:
        """Copy ``src``'s HiF8 state onto this freshly built wrapper, by
        reference.

        Not optional on any of its call sites. ``detach`` alone fires on
        ``nn.Parameter`` construction, ``param.data``, DTensor plumbing and
        FSDP, so a rebuild that drops these would silently empty the
        persistent state on the first such call, and a scale of zero trains
        without complaining.
        """
        if src is None:
            return
        for name in src._hif8_state_names():
            setattr(self, name, getattr(src, name))

    def _hif8_scales_for_metadata(self) -> tuple[torch.Tensor, ...]:
        """The scale tensors, on the real device, as FSDP2's all-gather
        metadata.

        Metadata rather than ``all_gather_inputs``: ``hif8_delayed``
        MAX-all-reduces these, so every rank holds the same values and no
        collective is wanted, while FSDP2 would try to *shard* anything in
        ``all_gather_inputs``. Going through this protocol is also what makes
        them visible to FSDP2's *compiled* unshard path, which only produces
        real-device fake tensors for state that arrives this way.

        Also the materialization point, once per run: a parameter-swap
        handler's scale tensors are born on the meta device (torchtitan builds
        the model under ``with torch.device("meta")``), and by the time this
        first runs ``_data`` is on the real one. ``zeros_like`` rather than
        ``.to(device)``, which has no data to copy and raises.
        """
        names = self._hif8_state_names()
        if not names:
            return ()
        device = self._data.device  # pyrefly: ignore [missing-attribute]
        materialized = []
        for name in names:
            value = getattr(self, name)
            if value.is_meta:
                value = torch.zeros_like(value, device=device)
                setattr(self, name, value)
            elif value.device != device:
                value = value.to(device)
                setattr(self, name, value)
            materialized.append(value)
        return tuple(materialized)

    def __deepcopy__(self, memo):
        result = type(self)(
            self._data.clone(),  # pyrefly: ignore [missing-attribute]
            activation_config=copy.deepcopy(self._hif8_activation_config),
            weight_config=copy.deepcopy(self._hif8_weight_config),
        )
        # Cloned, not shared: a deep copy is taken for things like an EMA or a
        # checkpoint snapshot, which must not write through to the live
        # tensor's scales.
        for name in self._hif8_state_names():
            setattr(result, name, getattr(self, name).clone())
        result.requires_grad_(self.requires_grad)  # pyrefly: ignore [missing-attribute]
        return result

    def __tensor_flatten__(self):
        inner, metadata = super().__tensor_flatten__()
        return [*inner, *self._hif8_state_names()], metadata

    @classmethod
    def __tensor_unflatten__(cls, tensor_data_dict, tensor_attributes, outer_size, outer_stride):
        result = cast(
            "HiF8TrainingWeightWrapperTensor",
            super().__tensor_unflatten__(tensor_data_dict, tensor_attributes, outer_size, outer_stride),
        )
        result._hif8_weight_scale = tensor_data_dict.get("_hif8_weight_scale")
        result._hif8_activation_scale = tensor_data_dict.get("_hif8_activation_scale")
        return result

    def _hif8_scales(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """``(act_state, weight_state)`` for the ``to_hif8_then_*`` ops.

        ``(None, None)`` under current scaling, which is what every op treats
        as "recompute the scale from this tensor".
        """
        return self._hif8_activation_scale, self._hif8_weight_scale

    def fsdp_pre_all_gather(
        self,
        mesh: "DeviceMesh",
        outer_size: torch.Size,
        outer_stride: tuple[int, ...],
        module: nn.Module,
        mp_policy: "MixedPrecisionPolicy",
    ) -> tuple[tuple[torch.Tensor, ...], Any]:
        # The base hook sends the bf16 shard and no metadata; the scales still
        # have to ride along, so only the metadata half is replaced.
        all_gather_inputs, _ = super().fsdp_pre_all_gather(mesh, outer_size, outer_stride, module, mp_policy)
        return all_gather_inputs, self._hif8_scales_for_metadata()

    def fsdp_post_all_gather(
        self,
        all_gather_outputs: tuple[torch.Tensor, ...],
        metadata: Any,
        param_dtype: torch.dtype,
        *,
        out: torch.Tensor | None = None,
    ):
        result = super().fsdp_post_all_gather(all_gather_outputs, metadata, param_dtype, out=out)
        if metadata:
            # By reference, never copied: `self` is the sharded wrapper
            # (nn.Parameter.data), the one object that persists unchanged for
            # the whole run, while the wrapper used in compute is rebuilt here
            # every step. Sharing the tensors means a scale refresh made during
            # this step's forward is still on `self` next step.
            scales = dict(zip(self._hif8_state_names(), metadata, strict=True))
            if out is None:
                assert result is not None
                target = result[0]
            else:
                target = out._local_tensor if isinstance(out, DTensor) else out
            for name, value in scales.items():
                setattr(target, name, value)
        return result

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        """Carry a DTS wrapper's scale tensors across every wrapper rebuild.

        The base class rebuilds each wrapper in the output from ``_data`` and
        the configs alone, so without this the persistent scale state would be
        dropped by the first ``detach`` -- which fires on ``nn.Parameter``
        construction, ``param.data``, DTensor plumbing and FSDP -- and a scale
        of zero trains without complaining.
        """
        kwargs = kwargs or {}
        # Taken from the first operand that has state, the way the base class
        # takes its configs. A current-scaling wrapper has none and this is
        # then a pure pass-through.
        state_src = None
        for leaf in pytree.tree_leaves((args, kwargs)):
            if isinstance(leaf, cls) and leaf._hif8_state_names():
                state_src = leaf
                break

        out = BaseTrainingWeightWrapperTensor.__torch_dispatch__.__func__(cls, func, types, args, kwargs)

        # Preserved as-is rather than replayed: a per-tensor scale does not
        # track the operand's shape, so a view or a transpose leaves it alone.
        if state_src is not None:
            for leaf in pytree.tree_leaves(out):
                if isinstance(leaf, cls):
                    leaf._carry_hif8_state_from(state_src)
        return out

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}

        if func in (torch.mm, torch.matmul):
            return cls._hif8_mm(args, kwargs)

        if func is torch._grouped_mm:
            return cls._hif8_grouped_mm(args, kwargs)

        if func is torch.nn.functional.linear:
            return cls._hif8_linear(args, kwargs)

        if func is torch.addmm:
            return cls._hif8_addmm(args, kwargs)

        if func is torch.bmm:
            return cls._hif8_bmm(args, kwargs)

        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    @classmethod
    def _hif8_mm(cls, args, kwargs):
        A, B = args[0], args[1]
        assert not isinstance(A, cls), f"A should not be a {cls.__name__}"
        assert isinstance(B, cls), f"B should be a {cls.__name__}"

        B_data = unwrap_weight(B)

        with torch._C.DisableTorchFunctionSubclass():
            act_state, weight_state = B._hif8_scales()
            return to_hif8_then_mm(  # type: ignore
                A,
                B_data,
                B._hif8_activation_config,
                B._hif8_weight_config,
                act_state=act_state,
                weight_state=weight_state,
            )

    @classmethod
    def _hif8_bmm(cls, args, kwargs):
        A, B = args[0], args[1]
        assert not isinstance(A, cls), f"A should not be a {cls.__name__}"
        assert isinstance(B, cls), f"B should be a {cls.__name__}"

        B_data = unwrap_weight(B)

        with torch._C.DisableTorchFunctionSubclass():
            act_state, weight_state = B._hif8_scales()
            return to_hif8_then_bmm(  # type: ignore
                A,
                B_data,
                B._hif8_activation_config,
                B._hif8_weight_config,
                act_state=act_state,
                weight_state=weight_state,
            )

    @classmethod
    def _hif8_grouped_mm(cls, args, kwargs):
        A, B = args[0], args[1]
        assert not isinstance(A, cls), f"A should not be a {cls.__name__}"
        assert isinstance(B, cls), f"B should be a {cls.__name__}"

        group_list = args[2] if len(args) > 2 else kwargs.get("offs")
        B_data = unwrap_weight(B)

        act_state, weight_state = B._hif8_scales()

        with torch._C.DisableTorchFunctionSubclass():
            return to_hif8_then_grouped_mm(
                A,
                B_data,
                group_list,
                B._hif8_activation_config,  # type: ignore
                B._hif8_weight_config,  # type: ignore
                act_state=act_state,
                weight_state=weight_state,
            )

    @classmethod
    def _hif8_linear(cls, args, kwargs):
        A, B = args[0], args[1]
        assert not isinstance(A, cls), f"A should not be a {cls.__name__}"
        assert isinstance(B, cls), f"B should be a {cls.__name__}"

        B_data = unwrap_weight(B)
        bias = args[2] if len(args) > 2 else kwargs.get("bias")

        with torch._C.DisableTorchFunctionSubclass():
            act_state, weight_state = B._hif8_scales()
            result = to_hif8_then_mm(  # type: ignore
                A,
                B_data.T,
                B._hif8_activation_config,
                B._hif8_weight_config,
                act_state=act_state,
                weight_state=weight_state,
            )
            if bias is not None:
                result = result + bias
            return result

    @classmethod
    def _hif8_addmm(cls, args, kwargs):
        # addmm(input, mat1, mat2, *, beta=1, alpha=1) -> beta * input + alpha * (mat1 @ mat2)
        bias, A, B = args[0], args[1], args[2]
        assert not isinstance(A, cls), f"A should not be a {cls.__name__}"
        assert isinstance(B, cls), f"B should be a {cls.__name__}"

        beta = kwargs.get("beta", 1)
        alpha = kwargs.get("alpha", 1)
        B_data = unwrap_weight(B)

        with torch._C.DisableTorchFunctionSubclass():
            act_state, weight_state = B._hif8_scales()
            matmul = to_hif8_then_mm(  # type: ignore
                A,
                B_data,
                B._hif8_activation_config,
                B._hif8_weight_config,
                act_state=act_state,
                weight_state=weight_state,
            )
            if beta == 1 and alpha == 1:
                # addmm's default scaling: skip two multiply-by-one kernels
                # over the full [M, N] result (x * 1 is the identity for every
                # IEEE value, so this is bit-identical).
                return bias + matmul
            return beta * bias + alpha * matmul


@register_parameter_swap_handler(HiF8QuantizeConfig)
def _(
    module: nn.Module,
    param_fqn: str,
    param: nn.Parameter,
    extra_args: tuple[Any, ...] = (),
):
    from ..configs import ParamSwapConfig

    config: ParamSwapConfig = extra_args[0]

    if not isinstance(config, ParamSwapConfig):
        raise ValueError(f"extra_args[0] must be a ParamSwapConfig, got {type(config).__name__}.")

    if config.activation_config is not None and not isinstance(config.activation_config, HiF8QuantizeConfig):
        raise ValueError(
            f"activation_config must be {HiF8QuantizeConfig.__name__}, got {type(config.activation_config).__name__}."
        )

    if config.weight_config is not None and not isinstance(config.weight_config, HiF8QuantizeConfig):
        raise ValueError(
            f"weight_config must be {HiF8QuantizeConfig.__name__}, got {type(config.weight_config).__name__}."
        )

    if hif8_delayed.enabled():
        # Delayed scaling: one persistent scale slot per quantization point of
        # this parameter -- weight (1,), activation (2,) = [activation, grad].
        # Real inner tensors of the subclass, so they are graph inputs that
        # hif8::delayed_scale can mutate in place at run time.
        #
        # Zero-initialized and allocated with no ``device=``, so they inherit
        # whatever device is active here -- typically meta, since torchtitan
        # builds the model under ``with torch.device("meta")``.
        # ``_hif8_scales_for_metadata`` re-creates them on the real
        # device at the first all-gather, and ``_DelayedScaler.scale_for``
        # refuses to run against an unmaterialized one rather than writing
        # into nothing.
        hif8_weight_scale = torch.zeros(1, dtype=torch.float32)
        hif8_activation_scale = torch.zeros(2, dtype=torch.float32)
    else:
        # Current scaling: no per-parameter scale state at all, so the wrapper
        # is bit-for-bit the one this branch shipped before DTS existed.
        hif8_weight_scale = None
        hif8_activation_scale = None

    return nn.Parameter(
        data=HiF8TrainingWeightWrapperTensor(
            param.data,
            activation_config=config.activation_config,
            weight_config=config.weight_config,
            hif8_weight_scale=hif8_weight_scale,
            hif8_activation_scale=hif8_activation_scale,
        ),
        requires_grad=param.requires_grad,
    )
