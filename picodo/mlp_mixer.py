from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from flax import nnx
from jax.sharding import Mesh
from omegaconf import DictConfig

try:
    from picodo import transformer as dense_transformer
except ImportError:
    import transformer as dense_transformer


format_param_path = dense_transformer.format_param_path
apply_param_multipliers = dense_transformer.apply_param_multipliers
_classification_pool = dense_transformer._classification_pool
_partitioned_scaled_normal_init = dense_transformer._partitioned_scaled_normal_init
_rms_norm = dense_transformer._rms_norm


class StackedKernel(nnx.Module):
    def __init__(self, shape, init_fn, *, dtype, rngs: nnx.Rngs):
        self.kernel = nnx.Param(init_fn(rngs.params(), shape, dtype=dtype))


class TokenMixerParams(nnx.Module):
    """Depth-stacked MLPs that mix positions independently for each channel."""

    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        l = int(cfg.L)
        s = int(cfg.S)
        hidden = int(cfg.mlp_expansion) * s
        dtype = cfg.dtype or jnp.float32
        fc1_init = _partitioned_scaled_normal_init(
            cfg.init_std_mult * jnp.sqrt(1.0 / s),
            (None, None, None),
            cfg,
        )
        fc2_init = _partitioned_scaled_normal_init(
            cfg.small_init_mult * cfg.init_std_mult * jnp.sqrt(1.0 / hidden),
            (None, None, None),
            cfg,
        )
        self.fc1 = StackedKernel((l, s, hidden), fc1_init, dtype=dtype, rngs=rngs)
        self.fc2 = StackedKernel((l, hidden, s), fc2_init, dtype=dtype, rngs=rngs)


class ChannelMixerParams(nnx.Module):
    """Depth-stacked per-token MLPs over the feature axis."""

    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        l = int(cfg.L)
        d = int(cfg.D)
        hidden = int(cfg.mlp_expansion) * d
        dtype = cfg.dtype or jnp.float32
        fc1_init = _partitioned_scaled_normal_init(
            cfg.init_std_mult * jnp.sqrt(1.0 / d),
            (None, "data", None),
            cfg,
        )
        fc2_init = _partitioned_scaled_normal_init(
            cfg.small_init_mult * cfg.init_std_mult * jnp.sqrt(1.0 / hidden),
            (None, "data", None),
            cfg,
        )
        self.fc1 = StackedKernel((l, d, hidden), fc1_init, dtype=dtype, rngs=rngs)
        self.fc2 = StackedKernel((l, hidden, d), fc2_init, dtype=dtype, rngs=rngs)


class MixerBlocks(nnx.Module):
    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        self.token = TokenMixerParams(cfg, rngs)
        self.channel = ChannelMixerParams(cfg, rngs)


def default_param_multiplier_dict(model_cfg: DictConfig, default=1.0) -> dict[str, object]:
    model = MLPMixerDecoder(model_cfg, nnx.Rngs(0))
    _, params, _ = nnx.split(model, nnx.Param, ...)
    multipliers: dict[str, object] = {}

    def visit(path, leaf):
        del leaf
        multipliers[format_param_path(path)] = default
        return None

    jtu.tree_map_with_path(visit, params)
    return multipliers


class MLPMixerDecoder(nnx.Module):
    """Picodo MLP-Mixer with residual token and channel MLP branches."""

    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        self.loops = max(int(cfg.get("loops", 1)), 1)
        self.residual_mult = jnp.asarray(cfg.get("residual_mult", 1.0))
        self.explicit_loop_mult = bool(cfg.get("explicit_loop_mult", False))
        self.loop_mult = jnp.asarray(cfg.get("loop_mult", 1.0))
        self.classification = bool(cfg.get("classification", False))
        self.classification_pool = str(cfg.get("classification_pool", "mean"))
        self.token_regression = bool(cfg.get("token_regression", False))
        self.input_dim = cfg.get("input_dim")
        dtype = cfg.dtype or jnp.float32
        if self.input_dim is None:
            self.embed = nnx.Embed(
                num_embeddings=cfg.V,
                features=cfg.D,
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
                out_features=cfg.D,
                use_bias=False,
                kernel_init=_partitioned_scaled_normal_init(
                    cfg.init_std_mult * jnp.sqrt(1.0 / input_dim),
                    (None, "data"),
                    cfg,
                ),
                dtype=dtype,
                rngs=rngs,
            )
        self.blocks = MixerBlocks(cfg, rngs)
        readout_dim = (
            int(cfg.get("output_dim", cfg.V))
            if self.classification or self.token_regression
            else cfg.V if self.input_dim is None else int(cfg.get("output_dim", self.input_dim))
        )
        self.readout = nnx.Linear(
            in_features=cfg.D,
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

    def _token_mlp(self, x, params):
        fc1_w, fc2_w = params
        hidden = jnp.einsum("bsd,sh->bhd", x, fc1_w)
        hidden = jax.nn.gelu(hidden)
        return jnp.einsum("bhd,hs->bsd", hidden, fc2_w)

    def _channel_mlp(self, x, params):
        fc1_w, fc2_w = params
        hidden = jax.nn.gelu(x @ fc1_w)
        return hidden @ fc2_w

    def get_features(self, x):
        h = self._embed_inputs(x)
        block_params = (
            self.blocks.token.fc1.kernel.value,
            self.blocks.token.fc2.kernel.value,
            self.blocks.channel.fc1.kernel.value,
            self.blocks.channel.fc2.kernel.value,
        )
        residual_mult = self.residual_mult

        def block_body(carry, params):
            token_fc1, token_fc2, channel_fc1, channel_fc2 = params
            token_branch = self._token_mlp(
                _rms_norm(carry),
                (token_fc1, token_fc2),
            )
            carry = carry + residual_mult * token_branch
            channel_branch = self._channel_mlp(
                _rms_norm(carry),
                (channel_fc1, channel_fc2),
            )
            carry = carry + residual_mult * channel_branch
            return carry, None

        def run_blocks(carry):
            carry, _ = jax.lax.scan(block_body, carry, block_params)
            return carry

        def loop_body(carry, _):
            x_out = run_blocks(carry)
            if self.explicit_loop_mult:
                return carry + self.loop_mult * (x_out - carry), None
            return x_out, None

        h, _ = jax.lax.scan(loop_body, h, xs=None, length=self.loops)
        return h

    def _readout_logits(self, h):
        return self.readout(_rms_norm(h))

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


def create_sharded_model(
    model_cfg: DictConfig,
    mesh: Mesh,
    seed: int,
    init_mult: Mapping[str, object] | None = None,
) -> MLPMixerDecoder:
    @nnx.jit
    def _initialize_and_shard_model():
        model = MLPMixerDecoder(model_cfg, nnx.Rngs(seed))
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
