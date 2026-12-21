"""Base layer and shared configuration definitions for zero_pax.praxis."""

from __future__ import annotations

import contextlib
import inspect
from collections.abc import Iterator, Sequence
from contextvars import ContextVar
from typing import Literal, Protocol, TypeAlias, TypeVar, runtime_checkable

from ml_switcheroo_ir import AttributeValue
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from zero_pax import _tensor_ops as _ops
from zero_pax.types import (
    ActivationSharding,
    BaseParameter,
    CallableLayer,
    CallableLayerProtocol,
    DType,
    LayerOutput,
    PaxConfig,
    StrictCallableLayerProtocol,
    Tensor,
    TensorOrScalar,
    WeightInit,
    WeightSharding,
)

_SHARED_WEIGHT_REGISTRY: dict[tuple[str, str, tuple[int, ...]], Tensor] = {}
_FUNCTIONAL_BUFFER_SINK: ContextVar[dict[int, dict[str, Tensor]] | None] = ContextVar(
    "zero_pax_functional_buffer_sink",
    default=None,
)
_SelfLayerT = TypeVar("_SelfLayerT", bound="BasePraxisLayer")
_LayerT = TypeVar("_LayerT", bound="BasePraxisLayer")


@contextlib.contextmanager
def capture_functional_buffer_updates() -> Iterator[dict[int, dict[str, Tensor]]]:
    """Capture `BasePraxisLayer.update_buffer` transitions functionally without mutating layer state.

    Yields:
        Dictionary keyed by `id(layer)` mapping buffer names to updated `Tensor` values.
    """
    sink: dict[int, dict[str, Tensor]] = {}
    token = _FUNCTIONAL_BUFFER_SINK.set(sink)
    try:
        yield sink
    finally:
        _FUNCTIONAL_BUFFER_SINK.reset(token)


class BasePraxisLayer(BaseModel):
    """Base class for all Praxis neural network layers.

    Attributes:
        dtype: Default parameter weight data type.
        fprop_dtype: Forward pass activation data type (defaults to `dtype` when None).
        params_init: Weight initialization configuration.
        skip_lp_regularization: Whether to skip L1/L2 regularization on parameters.
        ici_mesh_shape: Intra-chip interconnect device mesh shape.
        dcn_mesh_shape: Data-center network device mesh shape.
        contiguous_submeshes: Whether submeshes are contiguous.
        mesh_axis_names: Logical names for each device mesh axis.
        shared_weight_layer_id: Identifier for weight sharing across layers.
        weight_split_dims_mapping: Sharding specification for layer parameters.
        activation_split_dims_mapping: Activation sharding specification.
        parent: Optional parent layer in the module hierarchy.
        name: Optional instance name of the layer.
        eval_mode: Whether evaluation/inference mode is active on this layer and its sublayers.
        params: Dictionary of trainable `BaseParameter` instances on this layer.
        non_trainable_buffers: Dictionary of non-trainable mutable state buffers on this layer.
        sublayers: Dictionary of instantiated child `BasePraxisLayer` or `StrictCallableLayerProtocol` instances keyed by name.
        _is_setup: Private boolean tracking whether `setup()` has been invoked on this instance.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    dtype: DType = "float32"
    fprop_dtype: DType = None
    params_init: WeightInit | None = Field(default_factory=lambda: WeightInit(method="zeros"))
    skip_lp_regularization: bool | None = None
    ici_mesh_shape: Sequence[int] | None = None
    dcn_mesh_shape: Sequence[int] | None = None
    contiguous_submeshes: bool | None = None
    mesh_axis_names: Sequence[str] | None = None
    shared_weight_layer_id: str | None = None
    weight_split_dims_mapping: WeightSharding | None = Field(default_factory=WeightSharding)
    activation_split_dims_mapping: ActivationSharding | None = Field(
        default_factory=ActivationSharding
    )
    parent: BasePraxisLayer | None = Field(default=None, repr=False)
    name: str | None = None
    eval_mode: bool = False
    params: dict[str, BaseParameter] = Field(default_factory=dict, exclude=True)
    non_trainable_buffers: dict[str, BaseParameter] = Field(default_factory=dict, exclude=True)
    sublayers: dict[str, BasePraxisLayer | StrictCallableLayerProtocol] = Field(
        default_factory=dict,
        exclude=True,
    )
    _is_setup: bool = PrivateAttr(default=False)

    def model_post_init(self, context: dict[str, str] | None, /) -> None:
        """Run eager `setup()` and synchronize declared child sublayers on layer construction.

        Args:
            context: Optional Pydantic validation context mapping.
        """
        _ = context
        self._ensure_setup()

    def _propagate_child_variables(self, child: BasePraxisLayer, fallback_scope: str) -> None:
        """Propagate `child.params` and `child.non_trainable_buffers` into `self` under `child.name`.

        Args:
            child: Linked child `BasePraxisLayer` instance.
            fallback_scope: Fallback scope key when `child.name` is empty.
        """
        if self.eval_mode and not child.eval_mode:
            child.set_eval_mode(True)
        scope = child.name if child.name else fallback_scope
        prefix = f"{scope}/" if scope else ""
        for p_name, p_val in list(child.params.items()):
            scoped = f"{prefix}{p_name}"
            if scoped not in self.params:
                self.register_parameter(scoped, p_val())
        for b_name, b_val in list(child.non_trainable_buffers.items()):
            scoped_b = f"{prefix}{b_name}"
            if scoped_b not in self.non_trainable_buffers:
                self.register_buffer(scoped_b, b_val())

    def _link_declared_child(self, child_key: str, child: BasePraxisLayer) -> None:
        """Parent-link and setup a declared `BasePraxisLayer` field into `self.sublayers`.

        Args:
            child_key: Sublayer registration key.
            child: Child `BasePraxisLayer` instance declared on `self`.
        """
        if all(existing is not child for existing in self.sublayers.values()):
            child.parent = self
            if child.name is None:
                child.name = child_key
            self.sublayers[child_key] = child
        child._ensure_setup()
        self._propagate_child_variables(child, child_key)

    def _sync_declared_sublayers(self) -> None:
        """Discover non-template `BasePraxisLayer` fields (and sequences thereof) and register them in `self.sublayers`."""
        for field_name, field_val in self:
            if field_name in (
                "parent",
                "params",
                "non_trainable_buffers",
                "sublayers",
            ) or field_name.endswith("_tpl"):
                continue
            if isinstance(field_val, BasePraxisLayer):
                self._link_declared_child(field_name, field_val)
            elif isinstance(field_val, (list, tuple)):
                for idx, item in enumerate(field_val):
                    if isinstance(item, BasePraxisLayer):
                        self._link_declared_child(f"{field_name}_{idx}", item)

    def _ensure_setup(self) -> None:
        """Invoke `self.setup()` once in eager scope and synchronize declared child layers."""
        if not self._is_setup:
            self._is_setup = True
            with _ops.eager_execution_scope():
                self.setup()
                self._sync_declared_sublayers()

    def _build_ir_metadata(self) -> dict[str, AttributeValue]:
        """Collect sharding, mesh, and regularization metadata for IR node annotations.

        Returns:
            Dictionary of serializable `AttributeValue` metadata entries.
        """
        meta: dict[str, AttributeValue] = {}
        if self.skip_lp_regularization is not None:
            meta["skip_lp_regularization"] = bool(self.skip_lp_regularization)
        if self.ici_mesh_shape is not None:
            meta["ici_mesh_shape"] = [int(d) for d in self.ici_mesh_shape]
        if self.dcn_mesh_shape is not None:
            meta["dcn_mesh_shape"] = [int(d) for d in self.dcn_mesh_shape]
        if self.contiguous_submeshes is not None:
            meta["contiguous_submeshes"] = bool(self.contiguous_submeshes)
        if self.mesh_axis_names is not None:
            meta["mesh_axis_names"] = [str(ax) for ax in self.mesh_axis_names]
        if self.shared_weight_layer_id is not None:
            meta["shared_weight_layer_id"] = self.shared_weight_layer_id
        if (
            self.weight_split_dims_mapping is not None
            and self.weight_split_dims_mapping.wt is not None
        ):
            meta["weight_sharding"] = str(list(self.weight_split_dims_mapping.wt))
        if (
            self.activation_split_dims_mapping is not None
            and self.activation_split_dims_mapping.out is not None
        ):
            meta["activation_sharding"] = str(list(self.activation_split_dims_mapping.out))
        return meta

    @property
    def effective_fprop_dtype(self) -> DType:
        """Return `fprop_dtype` if set, otherwise fall back to `dtype`.

        Returns:
            Resolved forward-pass `DType`.
        """
        return self.fprop_dtype if self.fprop_dtype is not None else self.dtype

    def _to_tensor(self, x: TensorOrScalar) -> Tensor:
        """Convert `x` to a `Tensor` using `fprop_dtype` when explicitly configured.

        Args:
            x: Input tensor or scalar.

        Returns:
            Converted `Tensor`.
        """
        self._ensure_setup()
        if self.fprop_dtype is not None:
            return _ops.asarray(x, dtype=self.fprop_dtype)
        return _ops.asarray(x)

    def register_parameter(self, name: str, value: TensorOrScalar) -> None:
        """Register a named trainable parameter in `self.params` and propagate to `self.parent`.

        Args:
            name: Parameter identifier string.
            value: Initial parameter value wrapped in a `BaseParameter`.
        """
        self.params[name] = BaseParameter(value)
        if self.parent is not None:
            prefix = f"{self.name}/" if self.name else ""
            self.parent.register_parameter(f"{prefix}{name}", value)

    def register_buffer(self, name: str, value: TensorOrScalar) -> None:
        """Register a non-trainable state buffer in `self.non_trainable_buffers` and propagate to `self.parent`.

        Args:
            name: Buffer identifier string.
            value: Initial buffer value wrapped in a `BaseParameter`.
        """
        self.non_trainable_buffers[name] = BaseParameter(value)
        if self.parent is not None:
            prefix = f"{self.name}/" if self.name else ""
            self.parent.register_buffer(f"{prefix}{name}", value)

    def update_buffer(self, name: str, value: TensorOrScalar) -> None:
        """Update a non-trainable buffer in eager mode or record a functional update during `pure_forward`.

        Never mutates `self.params`, and never overwrites `self.non_trainable_buffers` with
        `ProxyTensor`s during AoT graph tracing.

        Args:
            name: Buffer identifier string.
            value: Updated buffer tensor or scalar value.
        """
        val_t = _ops.asarray(value)
        sink = _FUNCTIONAL_BUFFER_SINK.get()
        if sink is not None:
            layer_updates = sink.setdefault(id(self), {})
            layer_updates[name] = val_t
            return
        if _ops.get_eager_mode() and not _ops.is_traced_tensor(val_t):
            self.register_buffer(name, val_t)

    def create_variable(
        self,
        name: str,
        shape: Sequence[int],
        init: WeightInit | None = None,
    ) -> Tensor:
        """Create and register a named trainable tensor parameter in `self.params`.

        Args:
            name: Parameter identifier string.
            shape: Target tensor dimensions.
            init: Optional explicit `WeightInit` override.

        Returns:
            Initialized `Tensor` stored in `self.params[name]` (registered as graph input if tracing).
        """
        self._ensure_setup()
        target_shape = tuple(int(d) for d in shape)
        initializer = init if init is not None else (self.params_init or WeightInit(method="zeros"))
        tensor = initializer.init_tensor(target_shape, dtype=self.dtype)
        if self.shared_weight_layer_id:
            _SHARED_WEIGHT_REGISTRY[(self.shared_weight_layer_id, name, target_shape)] = tensor
        self.register_parameter(name, tensor)
        return _ops.register_graph_input(tensor, name=name, metadata=self._build_ir_metadata())

    def create_buffer(
        self,
        name: str,
        shape: Sequence[int],
        init: WeightInit | None = None,
    ) -> Tensor:
        """Create and register a named non-trainable state buffer in `self.non_trainable_buffers`.

        Args:
            name: Buffer identifier string.
            shape: Target buffer dimensions.
            init: Optional explicit `WeightInit` override.

        Returns:
            Initialized `Tensor` stored in `self.non_trainable_buffers[name]`.
        """
        self._ensure_setup()
        target_shape = tuple(int(d) for d in shape)
        initializer = init if init is not None else WeightInit(method="zeros")
        tensor = initializer.init_tensor(target_shape, dtype=self.dtype)
        self.register_buffer(name, tensor)
        return _ops.register_graph_input(tensor, name=name, metadata=self._build_ir_metadata())

    def get_variable(
        self,
        name: str,
        shape: Sequence[int],
        explicit: TensorOrScalar | None = None,
        init: WeightInit | None = None,
    ) -> Tensor:
        """Resolve a trainable weight tensor from override, `self.params`, parent scope, or initializer.

        Args:
            name: Parameter identifier string.
            shape: Target tensor shape if initialization is required.
            explicit: Optional caller-supplied tensor override.
            init: Optional explicit `WeightInit` strategy.

        Returns:
            Resolved `Tensor` parameter.
        """
        self._ensure_setup()
        target_shape = tuple(int(d) for d in shape)
        if explicit is not None:
            exp_t = _ops.asarray(explicit)
            return _ops.register_graph_input(exp_t, name=name, metadata=self._build_ir_metadata())
        if name in self.params:
            cached = _ops.asarray(self.params[name]())
            if cached.shape == target_shape:
                return _ops.register_graph_input(
                    cached, name=name, metadata=self._build_ir_metadata()
                )
        if self.shared_weight_layer_id:
            shared_key = (self.shared_weight_layer_id, name, target_shape)
            if shared_key in _SHARED_WEIGHT_REGISTRY:
                shared_t = _SHARED_WEIGHT_REGISTRY[shared_key]
                self.params[name] = BaseParameter(shared_t)
                return _ops.register_graph_input(
                    shared_t, name=name, metadata=self._build_ir_metadata()
                )
        if self.parent is not None:
            curr: BasePraxisLayer | None = self
            scoped_name = name
            while curr is not None and curr.parent is not None:
                prefix = f"{curr.name}/" if curr.name else ""
                scoped_name = f"{prefix}{scoped_name}"
                curr = curr.parent
                if scoped_name in curr.params:
                    resolved = _ops.asarray(curr.params[scoped_name]())
                    if resolved.shape == target_shape:
                        self.params[name] = BaseParameter(resolved)
                        return _ops.register_graph_input(
                            resolved, name=name, metadata=self._build_ir_metadata()
                        )
        return self.create_variable(name, shape, init=init)

    def get_buffer(
        self,
        name: str,
        shape: Sequence[int],
        explicit: TensorOrScalar | None = None,
        init: WeightInit | None = None,
    ) -> Tensor:
        """Resolve a non-trainable state buffer from override, `self.non_trainable_buffers`, parent scope, or initializer.

        Args:
            name: Buffer identifier string.
            shape: Target buffer shape if initialization is required.
            explicit: Optional caller-supplied buffer tensor override.
            init: Optional explicit `WeightInit` strategy.

        Returns:
            Resolved `Tensor` state buffer.
        """
        self._ensure_setup()
        target_shape = tuple(int(d) for d in shape)
        if explicit is not None:
            exp_t = _ops.asarray(explicit)
            return _ops.register_graph_input(exp_t, name=name, metadata=self._build_ir_metadata())
        if name in self.non_trainable_buffers:
            cached = _ops.asarray(self.non_trainable_buffers[name]())
            if cached.shape == target_shape:
                return _ops.register_graph_input(
                    cached, name=name, metadata=self._build_ir_metadata()
                )
        if self.parent is not None:
            curr: BasePraxisLayer | None = self
            scoped_name = name
            while curr is not None and curr.parent is not None:
                prefix = f"{curr.name}/" if curr.name else ""
                scoped_name = f"{prefix}{scoped_name}"
                curr = curr.parent
                if scoped_name in curr.non_trainable_buffers:
                    resolved = _ops.asarray(curr.non_trainable_buffers[scoped_name]())
                    if resolved.shape == target_shape:
                        self.non_trainable_buffers[name] = BaseParameter(resolved)
                        return _ops.register_graph_input(
                            resolved, name=name, metadata=self._build_ir_metadata()
                        )
        return self.create_buffer(name, shape, init=init)

    def register_sublayer(self, name: str, layer: _LayerT) -> _LayerT:
        """Register, parent-link, and synchronize a typed child `BasePraxisLayer` under `self.sublayers[name]`.

        Args:
            name: Sub-layer registration name.
            layer: Concrete `BasePraxisLayer` subclass instance to register.

        Returns:
            Registered `layer` instance with preserved static type `_LayerT`.
        """
        layer.parent = self
        if layer.name is None:
            layer.name = name
        if layer.dtype == "float32" and self.dtype != "float32":
            layer.dtype = self.dtype
        if layer.fprop_dtype is None and self.fprop_dtype is not None:
            layer.fprop_dtype = self.fprop_dtype
        self.sublayers[name] = layer
        layer._ensure_setup()
        self._propagate_child_variables(layer, name)
        return layer

    def set_eval_mode(self: _SelfLayerT, enabled: bool = True) -> _SelfLayerT:
        """Recursively set `eval_mode = enabled` across `self` and all child `BasePraxisLayer` sublayers.

        Args:
            enabled: Whether evaluation mode should be enabled (`True`) or disabled (`False`).

        Returns:
            `self` for fluent method chaining.
        """
        self._ensure_setup()
        self.eval_mode = bool(enabled)
        for sub in self.sublayers.values():
            if isinstance(sub, BasePraxisLayer):
                sub.set_eval_mode(enabled)
        return self

    def eval(self: _SelfLayerT) -> _SelfLayerT:
        """Switch `self` and all nested `sublayers` into evaluation mode (`eval_mode=True`).

        Returns:
            `self` in evaluation mode.
        """
        return self.set_eval_mode(True)

    def train(self: _SelfLayerT, mode: bool = True) -> _SelfLayerT:
        """Switch `self` and all nested `sublayers` into training mode (`mode=True`) or eval mode (`mode=False`).

        Args:
            mode: Whether training mode is active (`True` sets `eval_mode=False`).

        Returns:
            `self` in the requested mode.
        """
        return self.set_eval_mode(not mode)

    def get_sublayer(
        self,
        name: str,
        tpl: LayerTpl,
        default: BasePraxisLayer | StrictCallableLayerProtocol,
    ) -> BasePraxisLayer | StrictCallableLayerProtocol:
        """Resolve, cache, and parent-link a named sub-layer in `self.sublayers`.

        Args:
            name: Sub-layer scope name.
            tpl: Optional layer template override.
            default: Default callable layer when `tpl` is `None`.

        Returns:
            Cached or newly resolved and parent-linked `BasePraxisLayer` or `StrictCallableLayerProtocol`.
        """
        self._ensure_setup()
        if name in self.sublayers:
            return self.sublayers[name]
        resolved = instantiate_layer(tpl, default, parent=self, name=name)
        if isinstance(resolved, BasePraxisLayer):
            return self.register_sublayer(name, resolved)
        self.sublayers[name] = resolved
        return resolved

    def setup(self) -> None:
        """Initialize sub-layers and stateful parameters prior to forward evaluation."""

    def __call__(
        self,
        inputs: TensorOrScalar,
        *args: TensorOrScalar,
        **kwargs: TensorOrScalar,
    ) -> Tensor:
        """Execute the forward pass of the layer on `inputs`.

        Args:
            inputs: Input tensor or array.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            Output `Tensor` resulting from the forward computation.
        """
        return self._to_tensor(inputs)

    def fprop(
        self,
        inputs: TensorOrScalar,
        *args: TensorOrScalar,
        **kwargs: TensorOrScalar,
    ) -> Tensor:
        """Execute the forward pass (`fprop`) by delegating to `__call__`.

        Args:
            inputs: Input tensor or array.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            Output `Tensor` resulting from the forward computation.
        """
        return self(inputs, *args, **kwargs)


def as_tensor_if_present(val: TensorOrScalar | None) -> Tensor | None:
    """Convert `val` to a `Tensor` if it is not None.

    Args:
        val: Optional tensor or scalar value.

    Returns:
        Converted `Tensor` or `None`.
    """
    if val is None:
        return None
    return _ops.asarray(val)


LayerTpl: TypeAlias = (
    PaxConfig[BasePraxisLayer] | type[BasePraxisLayer] | BasePraxisLayer | CallableLayer | None
)
BasePraxisLayer.model_rebuild()


@runtime_checkable
class _UnaryFnProtocol(Protocol):
    """Protocol for single-argument functions."""

    def __call__(self, x: TensorOrScalar, /) -> TensorOrScalar:
        """Call with a single positional argument.

        Args:
            x: Input tensor or scalar.

        Returns:
            Output tensor or scalar.
        """


@runtime_checkable
class _BinaryFnProtocol(Protocol):
    """Protocol for two-argument functions."""

    def __call__(self, a: TensorOrScalar, b: TensorOrScalar, /) -> TensorOrScalar:
        """Call with two positional arguments.

        Args:
            a: First input tensor or scalar.
            b: Second input tensor or scalar.

        Returns:
            Output tensor or scalar.
        """


class _CallableFnAdapter:
    """Adapter wrapping a callable template into a `StrictCallableLayerProtocol`."""

    def __init__(self, fn: CallableLayer) -> None:
        """Initialize the adapter with `fn` and precompute its positional arity mode.

        Args:
            fn: Underlying function or callable layer.
        """
        self._fn = fn
        sig = inspect.signature(fn)
        has_var_pos = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if not has_var_pos and len(pos_params) == 1:
            self._arity_mode: Literal["unary", "binary", "varargs"] = "unary"
        elif not has_var_pos and len(pos_params) == 2:
            self._arity_mode = "binary"
        else:
            self._arity_mode = "varargs"

    def __call__(
        self,
        inputs: TensorOrScalar,
        /,
        *args: TensorOrScalar,
        **kwargs: TensorOrScalar,
    ) -> Tensor:
        """Invoke the wrapped function and coerce its output to `Tensor`.

        Args:
            inputs: First positional argument.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            Result converted to `Tensor`.
        """
        if self._arity_mode == "unary" and isinstance(self._fn, _UnaryFnProtocol):
            return _ops.asarray(self._fn(inputs))
        if (
            self._arity_mode == "binary"
            and len(args) >= 1
            and isinstance(self._fn, _BinaryFnProtocol)
        ):
            return _ops.asarray(self._fn(inputs, args[0]))
        return (
            _ops.asarray(self._fn(inputs, *args, **kwargs))
            if isinstance(self._fn, CallableLayerProtocol)
            else _ops.asarray(inputs)
        )


def instantiate_layer(
    tpl: LayerTpl,
    default: BasePraxisLayer | StrictCallableLayerProtocol,
    *,
    parent: BasePraxisLayer | None = None,
    name: str | None = None,
) -> BasePraxisLayer | StrictCallableLayerProtocol:
    """Resolve a `LayerTpl` into a concrete `StrictCallableLayerProtocol` instance.

    Handles `PaxConfig` templates, `BasePraxisLayer` subclasses, already-instantiated
    callable layers, or `None` (returning `default`). When `parent` or `name` is provided
    and the resolved layer is a `BasePraxisLayer`, links the child layer to `parent` so
    created variables are registered under `parent.params`.

    Args:
        tpl: Layer template (`PaxConfig`, class, callable instance, or `None`).
        default: Default callable layer used when `tpl` is `None`.
        parent: Optional parent `BasePraxisLayer` owning this sub-layer.
        name: Optional scope name for the sub-layer under `parent`.

    Returns:
        Concrete `StrictCallableLayerProtocol` ready for forward invocation.
    """
    if tpl is None:
        raw: BasePraxisLayer | CallableLayer | StrictCallableLayerProtocol = default
    elif isinstance(tpl, PaxConfig):
        raw = tpl.instantiate()
    elif isinstance(tpl, type):
        raw = tpl()
    else:
        raw = tpl

    if isinstance(raw, BasePraxisLayer):
        if (
            parent is not None
            and raw.parent is not None
            and (raw.parent is not parent or raw.name != name)
        ):
            raw = raw.model_copy(deep=True)
            raw.parent = None
            raw.name = None
        if parent is not None:
            if raw.parent is None:
                raw.parent = parent
            if raw.dtype == "float32" and parent.dtype != "float32":
                raw.dtype = parent.dtype
            if raw.fprop_dtype is None and parent.fprop_dtype is not None:
                raw.fprop_dtype = parent.fprop_dtype
            if parent.eval_mode and not raw.eval_mode:
                raw.set_eval_mode(True)
        if name is not None and raw.name is None:
            raw.name = name
        return raw

    return _CallableFnAdapter(raw)


__all__ = [
    "BasePraxisLayer",
    "LayerOutput",
    "LayerTpl",
    "as_tensor_if_present",
    "capture_functional_buffer_updates",
    "instantiate_layer",
]
