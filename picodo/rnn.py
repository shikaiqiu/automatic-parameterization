from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from flax import nnx
from jax.sharding import Mesh
from omegaconf import DictConfig

try:
    from picodo import gru as gru_module
except ImportError:
    import gru as gru_module


_classification_pool = gru_module._classification_pool
_partitioned_scaled_normal_init = gru_module._partitioned_scaled_normal_init
format_param_path = gru_module.format_param_path
apply_param_multipliers = gru_module.apply_param_multipliers


class RNNCellParams(nnx.Module):
    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        d = int(cfg.D)
        dtype = cfg.dtype or jnp.float32
        kernel_init = _partitioned_scaled_normal_init(
            cfg.init_std_mult * jnp.sqrt(1.0 / cfg.D),
            ("data", None),
            cfg,
        )
        out_init = _partitioned_scaled_normal_init(
            cfg.init_std_mult * jnp.sqrt(1.0 / cfg.D),
            ("data", None),
            cfg,
        )
        self.x_h = nnx.Linear(d, d, use_bias=False, kernel_init=kernel_init, dtype=dtype, rngs=rngs)
        self.h_h = nnx.Linear(d, d, use_bias=False, kernel_init=kernel_init, dtype=dtype, rngs=rngs)
        self.out = nnx.Linear(d, d, use_bias=False, kernel_init=out_init, dtype=dtype, rngs=rngs)


class RNNDecoder(nnx.Module):
    """Single-layer additive RNN with no explicit forgetting mechanism."""

    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        self.gate_mult = jnp.asarray(cfg.get("gate_mult", 1.0))
        self.classification = bool(cfg.get("classification", False))
        self.classification_pool = str(cfg.get("classification_pool", "mean"))
        self.token_regression = bool(cfg.get("token_regression", False))
        self.input_dim = cfg.get("input_dim")
        dtype = cfg.dtype or jnp.float32
        d = int(cfg.D)
        if self.input_dim is None:
            self.embed = nnx.Embed(
                num_embeddings=cfg.V,
                features=d,
                embedding_init=_partitioned_scaled_normal_init(
                    cfg.init_std_mult * cfg.embed_init_std,
                    (None, "data"),
                    cfg,
                ),
                rngs=rngs,
            )
        else:
            input_dim = int(self.input_dim)
            self.input_proj = nnx.Linear(
                in_features=input_dim,
                out_features=d,
                use_bias=False,
                kernel_init=_partitioned_scaled_normal_init(
                    cfg.init_std_mult * jnp.sqrt(1.0 / input_dim),
                    (None, "data"),
                    cfg,
                ),
                dtype=dtype,
                rngs=rngs,
            )
        self.rnn = RNNCellParams(cfg, rngs)
        readout_dim = (
            int(cfg.get("output_dim", cfg.V))
            if self.classification or self.token_regression
            else cfg.V if self.input_dim is None else int(cfg.get("output_dim", self.input_dim))
        )
        self.readout = nnx.Linear(
            in_features=d,
            out_features=readout_dim,
            use_bias=False,
            kernel_init=_partitioned_scaled_normal_init(
                cfg.small_init_mult * cfg.init_std_mult * jnp.sqrt(1.0 / cfg.D),
                ("data", None),
                cfg,
            ),
            dtype=dtype,
            rngs=rngs,
        )

    def _embed_inputs(self, x):
        if self.input_dim is None:
            return self.embed(x)
        return self.input_proj(x)

    def get_features(self, x):
        inputs = self._embed_inputs(x)
        x_t = inputs.transpose(1, 0, 2)
        gate_mult = self.gate_mult

        def step(carry, x_i):
            branch_logits = self.rnn.x_h(x_i) + self.rnn.h_h(carry)
            branch = self.rnn.out(jnp.tanh(branch_logits))
            carry = carry + gate_mult * branch
            return carry, carry

        init = jnp.zeros((inputs.shape[0], inputs.shape[-1]), dtype=inputs.dtype)
        _, h_t = jax.lax.scan(step, init, x_t)
        return h_t.transpose(1, 0, 2)

    def _readout_logits(self, h):
        return self.readout(h)

    def _classification_pool(self, h):
        return _classification_pool(h, self.classification_pool)

    @nnx.jit
    def get_features_and_logits(self, x):
        h = self.get_features(x)
        return h, self._readout_logits(h)

    @nnx.jit
    def get_classification_logits(self, x):
        h = self.get_features(x)
        return self._readout_logits(self._classification_pool(h))

    @nnx.jit
    def get_features_classification_logits_and_metrics(self, x):
        h = self.get_features(x)
        logits = self._readout_logits(self._classification_pool(h))
        return h, logits, {}

    def __call__(self, x):
        h = self.get_features(x)
        return self._readout_logits(h)


def default_param_multiplier_dict(model_cfg: DictConfig, default=1.0) -> dict[str, object]:
    model = RNNDecoder(model_cfg, nnx.Rngs(0))
    _, params, _ = nnx.split(model, nnx.Param, ...)
    multipliers: dict[str, object] = {}

    def visit(path, leaf):
        del leaf
        multipliers[format_param_path(path)] = default
        return None

    jtu.tree_map_with_path(visit, params)
    return multipliers


def create_sharded_model(
    model_cfg: DictConfig,
    mesh: Mesh,
    seed: int,
    init_mult: Mapping[str, object] | None = None,
) -> RNNDecoder:
    @nnx.jit
    def _initialize_and_shard_model():
        model = RNNDecoder(model_cfg, nnx.Rngs(seed))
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
