from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from flax import nnx
from jax.sharding import Mesh
from omegaconf import DictConfig



def _partitioned_scaled_normal_init(std, partition_spec, model_cfg: DictConfig):
    partition_fn = nnx.with_partitioning if model_cfg.fsdp_enabled else (lambda func, _: func)

    def init(key, shape, dtype=jnp.float32, std=std):
        scale = jnp.asarray(std, dtype=dtype)
        return scale * jax.random.normal(key, shape, dtype)

    return partition_fn(init, partition_spec)


def _rms_norm(x, eps=1e-6):
    return x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + eps)


def format_param_path(path) -> str:
    keys = []
    for entry in path:
        key = getattr(entry, "key", None)
        if key is not None:
            keys.append(str(key))
    if not keys:
        raise ValueError(f"Unexpected Picodo MLP param path: {path!r}")
    return ".".join(keys)


def default_param_multiplier_dict(model_cfg: DictConfig, default=1.0) -> dict[str, object]:
    model = MLP(model_cfg, nnx.Rngs(params=jax.random.key(0)))
    _, params, _ = nnx.split(model, nnx.Param, ...)
    multipliers: dict[str, object] = {}

    def visit(path, leaf):
        del leaf
        multipliers[format_param_path(path)] = default
        return None

    jtu.tree_map_with_path(visit, params)
    return multipliers


def apply_param_multipliers(params, multipliers: Mapping[str, object] | None):
    if multipliers is None:
        return params

    def scale_leaf(path, leaf):
        factor = multipliers.get(format_param_path(path), 1.0)
        return leaf * jnp.asarray(factor, dtype=leaf.dtype)

    return jtu.tree_map_with_path(scale_leaf, params)


class StackedKernel(nnx.Module):
    def __init__(self, shape, init_fn, *, dtype, rngs: nnx.Rngs):
        self.kernel = nnx.Param(init_fn(rngs.params(), shape, dtype=dtype))


class MLPBlocks(nnx.Module):
    def __init__(self, model_cfg: DictConfig, sigma_fc1, sigma_fc2, rngs: nnx.Rngs):
        dtype = model_cfg.dtype or jnp.float32
        l = int(model_cfg.L)
        d = int(model_cfg.D)
        self.fc1 = StackedKernel(
            (l, d, d),
            _partitioned_scaled_normal_init(sigma_fc1, (None, "data", None), model_cfg),
            dtype=dtype,
            rngs=rngs,
        )
        self.fc2 = StackedKernel(
            (l, d, d),
            _partitioned_scaled_normal_init(sigma_fc2, (None, "data", None), model_cfg),
            dtype=dtype,
            rngs=rngs,
        )


class MLP(nnx.Module):
    def __init__(self, model_cfg: DictConfig, rngs: nnx.Rngs):
        d = int(model_cfg.D)
        input_std = float(model_cfg.V) ** -0.5
        hidden_std = float(model_cfg.D) ** -0.5
        small_init_mult = float(model_cfg.small_init_mult)
        branch_out_std = small_init_mult * hidden_std
        readout_std = small_init_mult * hidden_std
        self.repeat = max(int(model_cfg.L), 1)
        self.residual_mult = jnp.asarray(model_cfg.get("residual_mult", 1.0))
        self.embed = nnx.Linear(
            in_features=model_cfg.V,
            out_features=d,
            use_bias=False,
            kernel_init=_partitioned_scaled_normal_init(input_std, (None, "data"), model_cfg),
            rngs=rngs,
        )
        self.blocks = MLPBlocks(model_cfg, hidden_std, branch_out_std, rngs)
        self.readout = nnx.Linear(
            in_features=d,
            out_features=1,
            use_bias=False,
            kernel_init=_partitioned_scaled_normal_init(readout_std, ("data", None), model_cfg),
            rngs=rngs,
        )

    def get_features(self, x: jax.Array) -> jax.Array:
        h = self.embed(x)
        fc1 = self.blocks.fc1.kernel.value
        fc2 = self.blocks.fc2.kernel.value
        residual_mult = self.residual_mult

        def body(carry, kernels):
            k1, k2 = kernels
            hidden = _rms_norm(carry) @ k1
            hidden = jax.nn.gelu(hidden)
            branch = hidden @ k2
            return carry + residual_mult * branch, None

        h, _ = jax.lax.scan(body, h, (fc1, fc2))
        return h

    @nnx.jit
    def get_features_and_logits(self, x):
        h = self.get_features(x)
        return h, self.readout(_rms_norm(h))

    def __call__(self, x: jax.Array) -> jax.Array:
        h = self.get_features(x)
        return self.readout(_rms_norm(h))


def create_sharded_model(
    model_cfg: DictConfig,
    mesh: Mesh,
    seed: int,
    init_mult: Mapping[str, object] | None = None,
) -> MLP:
    @nnx.jit
    def _initialize_and_shard_model():
        model = MLP(model_cfg, nnx.Rngs(params=jax.random.key(seed)))
        if init_mult is not None:
            graphdef, params, residual_state = nnx.split(model, nnx.Param, ...)
            params = apply_param_multipliers(params, init_mult)
            model = nnx.merge(graphdef, params, residual_state)
        model_state = nnx.state(model)
        partition_specs = nnx.get_partition_spec(model_state)
        sharded_state = jax.lax.with_sharding_constraint(model_state, partition_specs)
        nnx.update(model, sharded_state)
        return model

    with mesh:
        return _initialize_and_shard_model()
