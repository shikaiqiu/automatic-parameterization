from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from flax import nnx
from jax.sharding import Mesh
from omegaconf import DictConfig


try:
    from picodo.rope import apply_rope
except ImportError:
    from rope import apply_rope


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
        raise ValueError(f"Unexpected Picodo transformer param path: {path!r}")
    return ".".join(keys)


def default_param_multiplier_dict(model_cfg: DictConfig, default=1.0) -> dict[str, object]:
    model = TransformerDecoder(model_cfg, nnx.Rngs(0))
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


class AttentionParams(nnx.Module):
    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        l = int(cfg.L)
        d = int(cfg.D)
        dtype = cfg.dtype or jnp.float32
        attn_proj = _partitioned_scaled_normal_init(
            cfg.init_std_mult * jnp.sqrt(1.0 / cfg.D),
            (None, "data", None),
            cfg,
        )
        attn_out = _partitioned_scaled_normal_init(
            cfg.small_init_mult * cfg.init_std_mult * jnp.sqrt(1.0 / cfg.D),
            (None, "data", None),
            cfg,
        )
        self.query_proj = StackedKernel((l, d, d), attn_proj, dtype=dtype, rngs=rngs)
        self.key_proj = StackedKernel((l, d, d), attn_proj, dtype=dtype, rngs=rngs)
        self.value_proj = StackedKernel((l, d, d), attn_proj, dtype=dtype, rngs=rngs)
        self.output_proj = StackedKernel((l, d, d), attn_out, dtype=dtype, rngs=rngs)


class MlpParams(nnx.Module):
    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        l = int(cfg.L)
        d = int(cfg.D)
        e = int(cfg.get("E", 1))
        k = int(cfg.get("k", 1))
        if k < 1 or e < 1 or k > e:
            raise ValueError(f"MoE requires 1 <= model.k <= model.E, got k={k}, E={e}")
        f = int(cfg.mlp_expansion) * d
        dtype = cfg.dtype or jnp.float32
        kernel_init = _partitioned_scaled_normal_init(
            cfg.init_std_mult * jnp.sqrt(1.0 / cfg.D),
            (None, "data", None),
            cfg,
        )
        out_init = _partitioned_scaled_normal_init(
            cfg.small_init_mult * cfg.init_std_mult * jnp.sqrt(1.0 / cfg.D),
            (None, "data", None),
            cfg,
        )
        use_moe = e != 1 or k != 1
        if use_moe:
            router_init = _partitioned_scaled_normal_init(
                cfg.init_std_mult * jnp.sqrt(1.0 / cfg.D),
                (None, "data", None),
                cfg,
            )
            expert_in_init = _partitioned_scaled_normal_init(
                cfg.init_std_mult * jnp.sqrt(1.0 / cfg.D),
                (None, None, "data", None),
                cfg,
            )
            expert_out_init = _partitioned_scaled_normal_init(
                cfg.small_init_mult * cfg.init_std_mult * jnp.sqrt(1.0 / cfg.D),
                (None, None, "data", None),
                cfg,
            )
            self.router = StackedKernel((l, d, e), router_init, dtype=dtype, rngs=rngs)
            self.fc1 = StackedKernel((l, e, d, f), expert_in_init, dtype=dtype, rngs=rngs)
            self.fc2 = StackedKernel((l, e, f, d), expert_out_init, dtype=dtype, rngs=rngs)
        else:
            self.fc1 = StackedKernel((l, d, f), kernel_init, dtype=dtype, rngs=rngs)
            self.fc2 = StackedKernel((l, f, d), out_init, dtype=dtype, rngs=rngs)


class TransformerBlocks(nnx.Module):
    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        self.attn = AttentionParams(cfg, rngs)
        self.mlp = MlpParams(cfg, rngs)


class TransformerDecoder(nnx.Module):
    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        self.loops = max(int(cfg.get("loops", 1)), 1)
        self.residual_mult = jnp.asarray(cfg.get("residual_mult", 1.0))
        self.explicit_loop_mult = bool(cfg.get("explicit_loop_mult", False))
        self.loop_mult = jnp.asarray(cfg.get("loop_mult", 1.0))
        self.classification = bool(cfg.get("classification", False))
        self.classification_pool = str(cfg.get("classification_pool", "mean"))
        self.token_regression = bool(cfg.get("token_regression", False))
        self.rope = bool(cfg.get("rope", False))
        self.rope_scale_mult = jnp.asarray(cfg.get("rope_scale_mult", 1.0))
        self.moe_e = int(cfg.get("E", 1))
        self.moe_k = int(cfg.get("k", 1))
        if self.moe_k < 1 or self.moe_e < 1 or self.moe_k > self.moe_e:
            raise ValueError(f"MoE requires 1 <= model.k <= model.E, got k={self.moe_k}, E={self.moe_e}")
        self.use_moe = self.moe_e != 1 or self.moe_k != 1
        self.moe_scan_experts = bool(cfg.get("moe_scan_experts", True))
        self.num_heads = int(cfg.D) // int(cfg.dh)
        self.head_dim = int(cfg.dh)
        self.attn_scale = (1.0 / self.head_dim) ** 0.5
        self.input_dim = cfg.get("input_dim")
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
            if not self.rope:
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
                dtype=cfg.dtype,
                rngs=rngs,
            )
        self.blocks = TransformerBlocks(cfg, rngs)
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
            dtype=cfg.dtype,
            rngs=rngs,
        )

    def _attention(self, x, params):
        q_w, k_w, v_w, out_w = params
        bsz, seqlen, width = x.shape
        num_heads = self.num_heads

        q = x @ q_w
        k = x @ k_w
        v = x @ v_w

        q = q.reshape(bsz, seqlen, num_heads, -1)
        k = k.reshape(bsz, seqlen, num_heads, -1)
        v = v.reshape(bsz, seqlen, num_heads, -1).transpose(0, 2, 1, 3)

        if self.rope:
            position = jnp.arange(seqlen)
            q = apply_rope(q, position[None], scale_factor=self.rope_scale_mult)
            k = apply_rope(k, position[None], scale_factor=self.rope_scale_mult)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)

        q = _rms_norm(q)
        k = _rms_norm(k)
        attn_scores = jnp.einsum("bhsd,bhtd->bhst", q, k) * self.attn_scale
        mask = _causal_mask(bsz, num_heads, seqlen)
        attn_scores = jnp.where(mask, attn_scores, jnp.finfo(attn_scores.dtype).min)
        attn_probs = jax.nn.softmax(attn_scores, axis=-1)
        out = jnp.einsum("bhst,bhtd->bhsd", attn_probs, v)
        out = out.transpose(0, 2, 1, 3).reshape(bsz, seqlen, width)
        return out @ out_w

    def _mlp(self, x, params):
        if self.use_moe:
            router_w, fc1_w, fc2_w = params
            logits = x @ router_w
            top_vals, top_idx = jax.lax.top_k(logits, self.moe_k)
            gate = jax.nn.softmax(top_vals, axis=-1)

            def expert_output(w1, w2):
                hidden = jax.nn.gelu(x @ w1)
                return hidden @ w2

            if self.moe_scan_experts:
                # Training path: avoid materializing the dense [B, S, E, D]
                # expert-output tensor. This still computes every expert, but
                # only keeps one expert output live at a time; real sparse MoE
                # dispatch can replace this if E becomes large.
                expert_ids = jnp.arange(self.moe_e, dtype=top_idx.dtype)

                def expert_step(accum, expert_inputs):
                    expert_id, w1, w2 = expert_inputs
                    weights = jnp.sum(jnp.where(top_idx == expert_id, gate, 0.0), axis=-1)
                    return accum + weights[..., None] * expert_output(w1, w2), None

                init = jnp.zeros_like(x)
                out, _ = jax.lax.scan(expert_step, init, (expert_ids, fc1_w, fc2_w))
                return out

            # Solver path: keep a simple, shape-transparent expression whose
            # JAXPR does not change equation count when E changes.
            hidden = jax.nn.gelu(jnp.einsum("bsd,edf->bsef", x, fc1_w))
            expert_out = jnp.einsum("bsef,efd->bsed", hidden, fc2_w)
            selected = jnp.take_along_axis(expert_out, top_idx[..., None], axis=2)
            return jnp.einsum("bsk,bskd->bsd", gate, selected)

        fc1_w, fc2_w = params
        hidden = jax.nn.gelu(x @ fc1_w)
        return hidden @ fc2_w

    def get_features(self, x):
        if self.input_dim is None:
            tok = self.embed(x)
            if self.rope:
                h = tok
            else:
                pos = self.pos_embed(jnp.arange(x.shape[1])[None, ...])
                h = tok + pos
        else:
            h = self.input_proj(x)

        if self.use_moe:
            block_params = (
                self.blocks.attn.query_proj.kernel.value,
                self.blocks.attn.key_proj.kernel.value,
                self.blocks.attn.value_proj.kernel.value,
                self.blocks.attn.output_proj.kernel.value,
                self.blocks.mlp.router.kernel.value,
                self.blocks.mlp.fc1.kernel.value,
                self.blocks.mlp.fc2.kernel.value,
            )
        else:
            block_params = (
                self.blocks.attn.query_proj.kernel.value,
                self.blocks.attn.key_proj.kernel.value,
                self.blocks.attn.value_proj.kernel.value,
                self.blocks.attn.output_proj.kernel.value,
                self.blocks.mlp.fc1.kernel.value,
                self.blocks.mlp.fc2.kernel.value,
            )
        residual_mult = self.residual_mult

        def block_body(carry, params):
            if self.use_moe:
                q_w, k_w, v_w, out_w, router_w, fc1_w, fc2_w = params
                mlp_params = (router_w, fc1_w, fc2_w)
            else:
                q_w, k_w, v_w, out_w, fc1_w, fc2_w = params
                mlp_params = (fc1_w, fc2_w)
            attn_in = _rms_norm(carry)
            attn_branch = self._attention(attn_in, (q_w, k_w, v_w, out_w))
            carry = carry + residual_mult * attn_branch

            mlp_in = _rms_norm(carry)
            mlp_branch = self._mlp(mlp_in, mlp_params)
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
) -> TransformerDecoder:
    @nnx.jit
    def _initialize_and_shard_model():
        model = TransformerDecoder(model_cfg, nnx.Rngs(seed))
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
