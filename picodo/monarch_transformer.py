from __future__ import annotations

import math
from typing import Mapping

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from flax import nnx
from jax.sharding import Mesh
from omegaconf import DictConfig



def _classification_pool(h, mode: str):
    if mode == "mean":
        return jnp.mean(h, axis=1)
    if mode == "last":
        # Equivalent to h[:, -1], but lowers as a normalized weighted average
        # so sequence-axis scaling is visible to AutoP.
        weights = np.zeros((h.shape[1],), dtype=np.float32)
        weights[-1] = float(h.shape[1])
        return jnp.mean(h * jnp.asarray(weights, dtype=h.dtype)[None, :, None], axis=1)
    raise ValueError(f"Unknown classification_pool={mode!r}; expected 'mean' or 'last'")


def _partitioned_scaled_normal_init(std, partition_spec, model_cfg: DictConfig):
    init = jax.nn.initializers.normal(stddev=std)
    if not model_cfg.fsdp_enabled:
        return init
    return nnx.with_partitioning(init, partition_spec)


def _rms_norm(x, eps=1e-6):
    return x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + eps)


def _causal_mask(batch_size: int, num_heads: int, seq_len: int):
    positions = jnp.arange(seq_len)
    mask = positions[None, :] <= positions[:, None]
    return jnp.broadcast_to(mask, (batch_size, num_heads, seq_len, seq_len))


def format_param_path(path) -> str:
    keys = []
    for entry in path:
        key = getattr(entry, "key", None)
        if key is not None:
            keys.append(str(key))
    if not keys:
        raise ValueError(f"Unexpected Picodo Monarch transformer param path: {path!r}")
    return ".".join(keys)


def default_param_multiplier_dict(model_cfg: DictConfig, default=1.0) -> dict[str, object]:
    model = MonarchTransformerDecoder(model_cfg, nnx.Rngs(0))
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


def _closest_divisor_to_sqrt(value: int) -> int:
    target = math.sqrt(value)
    divisors = [d for d in range(1, value + 1) if value % d == 0]
    return min(divisors, key=lambda d: (abs(d - target), d))


class StackedMonarchFactor(nnx.Module):
    def __init__(self, shape, init_fn, *, dtype, rngs: nnx.Rngs):
        self.kernel = nnx.Param(init_fn(rngs.params(), shape, dtype=dtype))


class StackedMonarchLinear(nnx.Module):
    """Monarch linear with factors stacked along the scan depth axis."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        layer_type: str,
        cfg: DictConfig,
        rngs: nnx.Rngs,
    ):
        in_features = int(in_features)
        out_features = int(out_features)
        min_dim = max(1, min(in_features, out_features))
        block_size = _closest_divisor_to_sqrt(min_dim)
        num_blocks = min_dim // block_size
        if in_features % num_blocks != 0:
            raise ValueError(
                "StackedMonarchLinear requires in_features divisible by "
                f"num_blocks, got in_features={in_features}, num_blocks={num_blocks}"
            )
        if out_features % block_size != 0:
            raise ValueError(
                "StackedMonarchLinear requires out_features divisible by "
                f"block_size, got out_features={out_features}, block_size={block_size}"
            )

        in_block = in_features // num_blocks
        out_block = out_features // block_size
        depth = int(cfg.L)
        dtype = cfg.dtype or jnp.float32

        factor1_std = cfg.init_std_mult * math.sqrt(1.0 / in_block)
        factor2_mult = cfg.small_init_mult if layer_type in {"attn_out", "mlp_out"} else 1.0
        factor2_std = factor2_mult * cfg.init_std_mult * math.sqrt(1.0 / num_blocks)

        self.factor1 = StackedMonarchFactor(
            (depth, num_blocks, in_block, block_size),
            _partitioned_scaled_normal_init(factor1_std, (None, None, "data", None), cfg),
            dtype=dtype,
            rngs=rngs,
        )
        self.factor2 = StackedMonarchFactor(
            (depth, block_size, num_blocks, out_block),
            _partitioned_scaled_normal_init(factor2_std, (None, None, "data", None), cfg),
            dtype=dtype,
            rngs=rngs,
        )


def _monarch_linear(x, factor1, factor2):
    num_blocks = factor1.shape[0]
    in_block = factor1.shape[1]
    out_features = factor2.shape[0] * factor2.shape[2]
    x = x.reshape(*x.shape[:-1], num_blocks, in_block)
    h = jnp.einsum("...bi,bio->...bo", x, factor1)
    h = h
    h = jnp.swapaxes(h, -2, -1)
    y = jnp.einsum("...bi,bio->...bo", h, factor2)
    return y.reshape(*y.shape[:-2], out_features)


class MonarchAttentionParams(nnx.Module):
    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        self.query_proj = StackedMonarchLinear(cfg.D, cfg.D, layer_type="attn_proj", cfg=cfg, rngs=rngs)
        self.key_proj = StackedMonarchLinear(cfg.D, cfg.D, layer_type="attn_proj", cfg=cfg, rngs=rngs)
        self.value_proj = StackedMonarchLinear(cfg.D, cfg.D, layer_type="attn_proj", cfg=cfg, rngs=rngs)
        self.output_proj = StackedMonarchLinear(cfg.D, cfg.D, layer_type="attn_out", cfg=cfg, rngs=rngs)


class MonarchMlpParams(nnx.Module):
    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        hidden = int(cfg.mlp_expansion) * int(cfg.D)
        self.fc1 = StackedMonarchLinear(cfg.D, hidden, layer_type="mlp_kernel", cfg=cfg, rngs=rngs)
        self.fc2 = StackedMonarchLinear(hidden, cfg.D, layer_type="mlp_out", cfg=cfg, rngs=rngs)


class MonarchBlocks(nnx.Module):
    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        self.attn = MonarchAttentionParams(cfg, rngs)
        self.mlp = MonarchMlpParams(cfg, rngs)


class MonarchTransformerDecoder(nnx.Module):
    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        self.loops = max(int(cfg.get("loops", 1)), 1)
        self.residual_mult = jnp.asarray(cfg.get("residual_mult", 1.0))
        self.explicit_loop_mult = bool(cfg.get("explicit_loop_mult", False))
        self.loop_mult = jnp.asarray(cfg.get("loop_mult", 1.0))
        self.classification = bool(cfg.get("classification", False))
        self.classification_pool = str(cfg.get("classification_pool", "mean"))
        self.token_regression = bool(cfg.get("token_regression", False))
        self.num_heads = int(cfg.D) // int(cfg.dh)
        self.head_dim = int(cfg.dh)
        self.attn_scale = (1.0 / self.head_dim) ** 0.5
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
        self.pos_embed = nnx.Embed(
            num_embeddings=cfg.S,
            features=cfg.D,
            embedding_init=_partitioned_scaled_normal_init(
                cfg.init_std_mult * cfg.embed_init_std,
                (None, "data"),
                cfg,
            ),
            rngs=rngs,
        )
        self.blocks = MonarchBlocks(cfg, rngs)
        self.readout = nnx.Linear(
            in_features=cfg.D,
            out_features=int(cfg.get("output_dim", cfg.V)) if self.classification or self.token_regression else cfg.V,
            use_bias=False,
            kernel_init=_partitioned_scaled_normal_init(
                cfg.small_init_mult * cfg.init_std_mult * jnp.sqrt(1.0 / cfg.D),
                ("data", None),
                cfg,
            ),
            dtype=cfg.dtype,
            rngs=rngs,
        )

    def _attention(self, x, params):
        q_f1, q_f2, k_f1, k_f2, v_f1, v_f2, out_f1, out_f2 = params
        bsz, seqlen, width = x.shape
        num_heads = self.num_heads

        q = _monarch_linear(x, q_f1, q_f2)
        k = _monarch_linear(x, k_f1, k_f2)
        v = _monarch_linear(x, v_f1, v_f2)

        q = q.reshape(bsz, seqlen, num_heads, -1).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, seqlen, num_heads, -1).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, seqlen, num_heads, -1).transpose(0, 2, 1, 3)

        q = _rms_norm(q)
        k = _rms_norm(k)
        attn_scores = jnp.einsum("bhsd,bhtd->bhst", q, k) * self.attn_scale
        mask = _causal_mask(bsz, num_heads, seqlen)
        attn_scores = jnp.where(mask, attn_scores, jnp.finfo(attn_scores.dtype).min)
        attn_probs = jax.nn.softmax(attn_scores, axis=-1)
        out = jnp.einsum("bhst,bhtd->bhsd", attn_probs, v)
        out = out.transpose(0, 2, 1, 3).reshape(bsz, seqlen, width)
        return _monarch_linear(out, out_f1, out_f2)

    def _mlp(self, x, params):
        fc1_f1, fc1_f2, fc2_f1, fc2_f2 = params
        hidden = jax.nn.gelu(_monarch_linear(x, fc1_f1, fc1_f2))
        return _monarch_linear(hidden, fc2_f1, fc2_f2)

    def get_features(self, x):
        tok = self.embed(x)
        pos = self.pos_embed(jnp.arange(x.shape[1])[None, ...])
        h = tok + pos

        block_params = (
            self.blocks.attn.query_proj.factor1.kernel.value,
            self.blocks.attn.query_proj.factor2.kernel.value,
            self.blocks.attn.key_proj.factor1.kernel.value,
            self.blocks.attn.key_proj.factor2.kernel.value,
            self.blocks.attn.value_proj.factor1.kernel.value,
            self.blocks.attn.value_proj.factor2.kernel.value,
            self.blocks.attn.output_proj.factor1.kernel.value,
            self.blocks.attn.output_proj.factor2.kernel.value,
            self.blocks.mlp.fc1.factor1.kernel.value,
            self.blocks.mlp.fc1.factor2.kernel.value,
            self.blocks.mlp.fc2.factor1.kernel.value,
            self.blocks.mlp.fc2.factor2.kernel.value,
        )
        residual_mult = self.residual_mult

        def block_body(carry, params):
            (
                q_f1,
                q_f2,
                k_f1,
                k_f2,
                v_f1,
                v_f2,
                out_f1,
                out_f2,
                fc1_f1,
                fc1_f2,
                fc2_f1,
                fc2_f2,
            ) = params
            attn_in = _rms_norm(carry)
            attn_branch = self._attention(attn_in, (q_f1, q_f2, k_f1, k_f2, v_f1, v_f2, out_f1, out_f2))
            carry = carry + residual_mult * attn_branch

            mlp_in = _rms_norm(carry)
            mlp_branch = self._mlp(mlp_in, (fc1_f1, fc1_f2, fc2_f1, fc2_f2))
            carry = carry + residual_mult * mlp_branch
            return carry, None

        def run_blocks(carry):
            carry, _ = jax.lax.scan(block_body, carry, block_params)
            return carry

        def loop_body(carry, _):
            x_out = run_blocks(carry)
            if self.explicit_loop_mult:
                # Legacy loop scaling: expose the finite stack displacement as
                # a separate loop branch instead of absorbing it into residual_mult.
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
) -> MonarchTransformerDecoder:
    @nnx.jit
    def _initialize_and_shard_model():
        model = MonarchTransformerDecoder(model_cfg, nnx.Rngs(seed))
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
