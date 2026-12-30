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


def _materialized_linear_attention(q, k, v, *, attn_scale, attn_logits_mult, causal_mask: bool):
    attn_logits = jnp.einsum("bhsd,bhtd->bhst", q, k) * attn_scale * attn_logits_mult
    if causal_mask:
        bsz, num_heads, seqlen, _ = q.shape
        mask = dense_transformer._causal_mask(bsz, num_heads, seqlen)
        attn_logits = jnp.where(mask, attn_logits, 0.0)
    return jnp.einsum("bhst,bhtd->bhsd", attn_logits, v)


def _scan_linear_attention(q, k, v, *, attn_scale, attn_logits_mult, causal_mask: bool):
    if not causal_mask:
        kv = jnp.einsum("bhsd,bhse->bhde", k, v)
        out = jnp.einsum("bhsd,bhde->bhse", q, kv)
        return out * attn_scale * attn_logits_mult

    _, _, _, head_dim = q.shape
    q_t = q.transpose(2, 0, 1, 3)
    k_t = k.transpose(2, 0, 1, 3)
    v_t = v.transpose(2, 0, 1, 3)
    init = jnp.zeros((*q.shape[:2], head_dim, head_dim), dtype=q.dtype)

    def step(kv_prefix, inputs):
        q_i, k_i, v_i = inputs
        kv_prefix = kv_prefix + jnp.einsum("bhd,bhe->bhde", k_i, v_i)
        out_i = jnp.einsum("bhd,bhde->bhe", q_i, kv_prefix)
        return kv_prefix, out_i

    _, out_t = jax.lax.scan(step, init, (q_t, k_t, v_t))
    out = out_t.transpose(1, 2, 0, 3)
    return out * attn_scale * attn_logits_mult


def default_param_multiplier_dict(model_cfg: DictConfig, default=1.0) -> dict[str, object]:
    model = LinearTransformerDecoder(model_cfg, nnx.Rngs(0))
    _, params, _ = nnx.split(model, nnx.Param, ...)
    multipliers: dict[str, object] = {}

    def visit(path, leaf):
        del leaf
        multipliers[format_param_path(path)] = default
        return None

    jtu.tree_map_with_path(visit, params)
    return multipliers


class LinearTransformerDecoder(dense_transformer.TransformerDecoder):
    """Transformer decoder with unnormalized linear attention."""

    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        super().__init__(cfg, rngs)
        self.attn_logits_mult = jnp.asarray(cfg.get("attn_logits_mult", 1.0))
        self.causal_mask = bool(cfg.get("causal_mask", True))
        self.scan_attention = bool(cfg.get("scan_attention", False))

    def _attention(self, x, params):
        q_w, k_w, v_w, out_w = params
        bsz, seqlen, width = x.shape
        num_heads = self.num_heads

        q = x @ q_w
        k = x @ k_w
        v = x @ v_w

        q = q.reshape(bsz, seqlen, num_heads, -1).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, seqlen, num_heads, -1).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, seqlen, num_heads, -1).transpose(0, 2, 1, 3)

        q = dense_transformer._rms_norm(q)
        k = dense_transformer._rms_norm(k)
        attention_fn = _scan_linear_attention if self.scan_attention else _materialized_linear_attention
        out = attention_fn(
            q,
            k,
            v,
            attn_scale=self.attn_scale,
            attn_logits_mult=self.attn_logits_mult,
            causal_mask=self.causal_mask,
        )
        out = out
        out = out.transpose(0, 2, 1, 3).reshape(bsz, seqlen, width)
        return out @ out_w


def create_sharded_model(
    model_cfg: DictConfig,
    mesh: Mesh,
    seed: int,
    init_mult: Mapping[str, object] | None = None,
) -> LinearTransformerDecoder:
    @nnx.jit
    def _initialize_and_shard_model():
        model = LinearTransformerDecoder(model_cfg, nnx.Rngs(seed))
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
