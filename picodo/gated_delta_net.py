from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Mapping

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from flax import nnx
from jax.sharding import Mesh
from omegaconf import DictConfig

try:
    from picodo import transformer as dense_transformer
except ImportError:
    import transformer as dense_transformer


format_param_path = dense_transformer.format_param_path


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


def apply_param_multipliers(params, multipliers: Mapping[str, object] | None):
    if multipliers is None:
        return params

    def scale_leaf(path, leaf):
        name = format_param_path(path)
        factor = multipliers.get(name, 1.0)
        return leaf * jnp.asarray(factor, dtype=leaf.dtype)

    return jtu.tree_map_with_path(scale_leaf, params)


def _partitioned_scaled_normal_init(std, partition_spec, model_cfg: DictConfig):
    return dense_transformer._partitioned_scaled_normal_init(std, partition_spec, model_cfg)


def _rms_norm(x, eps=1e-6):
    return dense_transformer._rms_norm(x, eps)


def _l2_norm(x, eps=1e-6):
    return x * jax.lax.rsqrt(jnp.sum(jnp.square(x), axis=-1, keepdims=True) + eps)


def _inverse_softplus(x):
    return x + jnp.log(-jnp.expm1(-x))


def _gate_a_log_init(rng, shape, dtype=jnp.float32):
    # FLA/NVLabs initialize the inverse timescale A uniformly and store log(A).
    # The small floor avoids an exact log(0) draw without changing the scale.
    values = jax.random.uniform(rng, shape, minval=1e-4, maxval=16.0, dtype=dtype)
    return jnp.log(values)


def _gate_dt_bias_init(rng, shape, dtype=jnp.float32):
    # FLA/NVLabs use a log-uniform base timestep and store its inverse-softplus.
    dt_min = 0.001
    dt_max = 0.1
    dt = jnp.exp(
        jax.random.uniform(
            rng,
            shape,
            minval=math.log(dt_min),
            maxval=math.log(dt_max),
            dtype=dtype,
        )
    )
    dt = jnp.maximum(dt, jnp.asarray(1e-4, dtype=dtype))
    return _inverse_softplus(dt)


class StackedKernel(nnx.Module):
    def __init__(self, shape, init_fn, *, dtype, rngs: nnx.Rngs):
        self.kernel = nnx.Param(init_fn(rngs.params(), shape, dtype=dtype))


class GatedDeltaParams(nnx.Module):
    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs, *, delta_net: bool = False):
        l = int(cfg.L)
        d = int(cfg.D)
        h = int(cfg.D) // int(cfg.dh)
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
        gate_proj = _partitioned_scaled_normal_init(
            cfg.init_std_mult * jnp.sqrt(1.0 / cfg.D),
            (None, "data", None),
            cfg,
        )
        output_gate_proj = _partitioned_scaled_normal_init(
            cfg.init_std_mult * jnp.sqrt(1.0 / cfg.D),
            (None, "data", None),
            cfg,
        )
        gate_partition = (None, None, None)

        self.query_proj = StackedKernel((l, d, d), attn_proj, dtype=dtype, rngs=rngs)
        self.key_proj = StackedKernel((l, d, d), attn_proj, dtype=dtype, rngs=rngs)
        self.value_proj = StackedKernel((l, d, d), attn_proj, dtype=dtype, rngs=rngs)
        self.output_proj = StackedKernel((l, d, d), attn_out, dtype=dtype, rngs=rngs)
        if not delta_net:
            self.a_proj = StackedKernel((l, d, h), gate_proj, dtype=dtype, rngs=rngs)
            self.b_proj = StackedKernel((l, d, h), gate_proj, dtype=dtype, rngs=rngs)
        self.g_proj = StackedKernel((l, d, d), output_gate_proj, dtype=dtype, rngs=rngs)
        if not delta_net:
            self.a_log = StackedKernel(
                (l, h, 1),
                nnx.with_partitioning(_gate_a_log_init, gate_partition) if cfg.fsdp_enabled else _gate_a_log_init,
                dtype=jnp.float32,
                rngs=rngs,
            )
            self.dt_bias = StackedKernel(
                (l, h, 1),
                nnx.with_partitioning(_gate_dt_bias_init, gate_partition) if cfg.fsdp_enabled else _gate_dt_bias_init,
                dtype=jnp.float32,
                rngs=rngs,
            )


class MlpParams(dense_transformer.MlpParams):
    pass


class GatedDeltaBlocks(nnx.Module):
    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs, *, delta_net: bool = False):
        self.gdn = GatedDeltaParams(cfg, rngs, delta_net=delta_net)
        self.mlp = MlpParams(cfg, rngs)


def default_param_multiplier_dict(
    model_cfg: DictConfig,
    default=1.0,
    *,
    delta_net: bool = False,
) -> dict[str, object]:
    model = GatedDeltaNetDecoder(model_cfg, nnx.Rngs(0), delta_net=delta_net)
    _, params, _ = nnx.split(model, nnx.Param, ...)
    multipliers: dict[str, object] = {}

    def visit(path, leaf):
        del leaf
        name = format_param_path(path)
        multipliers[name] = default
        return None

    jtu.tree_map_with_path(visit, params)
    return multipliers


class GatedDeltaNetDecoder(nnx.Module):
    def __init__(
        self,
        cfg: DictConfig,
        rngs: nnx.Rngs,
        *,
        delta_net: bool = False,
        fixed_decay: bool = False,
    ):
        self.loops = max(int(cfg.get("loops", 1)), 1)
        self.residual_mult = jnp.asarray(cfg.get("residual_mult", 1.0))
        self.explicit_loop_mult = bool(cfg.get("explicit_loop_mult", False))
        self.loop_mult = jnp.asarray(cfg.get("loop_mult", 1.0))
        self.decay_mult = jnp.asarray(cfg.get("decay_mult", 1.0))
        self.beta_mult = jnp.asarray(cfg.get("beta_mult", 1.0))
        self.gdn_rmsnorm = bool(cfg.get("gdn_rmsnorm", True))
        self.classification = bool(cfg.get("classification", False))
        self.classification_pool = str(cfg.get("classification_pool", "mean"))
        self.token_regression = bool(cfg.get("token_regression", False))
        self.delta_net = bool(delta_net)
        self.fixed_decay = bool(fixed_decay)
        self.num_heads = int(cfg.D) // int(cfg.dh)
        self.head_dim = int(cfg.dh)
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
        self.blocks = GatedDeltaBlocks(cfg, rngs, delta_net=self.delta_net)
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

    def _gated_delta(self, x, params, *, decay_mult, beta_mult):
        if self.delta_net:
            q_w, k_w, v_w, out_w, g_w = params
        else:
            q_w, k_w, v_w, out_w, a_w, b_w, g_w, a_log, dt_bias = params
        bsz, seqlen, width = x.shape
        num_heads = self.num_heads
        head_dim = self.head_dim

        q = jax.nn.silu(x @ q_w)
        k = jax.nn.silu(x @ k_w)
        v = jax.nn.silu(x @ v_w)
        output_gate = x @ g_w
        if not self.delta_net:
            a_logits = x @ a_w
            b_logits = x @ b_w

        q = q.reshape(bsz, seqlen, num_heads, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(bsz, seqlen, num_heads, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(bsz, seqlen, num_heads, head_dim).transpose(0, 2, 1, 3)
        output_gate = output_gate.reshape(bsz, seqlen, num_heads, head_dim).transpose(0, 2, 1, 3)
        if not self.delta_net:
            a_logits = a_logits.transpose(0, 2, 1)
            b_logits = b_logits.transpose(0, 2, 1)

        q = _l2_norm(q)
        k = _l2_norm(k)
        if self.delta_net:
            # DeltaNet variants remove token-dependent beta/decay gates. Keep
            # beta_mult as the global update-branch scale so sequence scaling
            # can still act; decay_delta_net additionally uses fixed decay.
            beta = jnp.broadcast_to(beta_mult, (bsz, num_heads, seqlen))
            if self.fixed_decay:
                decay = jnp.broadcast_to(decay_mult, (bsz, num_heads, seqlen))
            else:
                decay = jnp.zeros((bsz, num_heads, seqlen), dtype=x.dtype)
        else:
            beta = beta_mult * jax.nn.sigmoid(b_logits)
            a_log = jnp.squeeze(a_log, axis=-1)
            dt_bias = jnp.squeeze(dt_bias, axis=-1)
            dt = jax.nn.softplus(a_logits + dt_bias[None, :, None])
            decay = decay_mult * jnp.exp(a_log)[None, :, None] * dt

        q_t = q.transpose(2, 0, 1, 3)
        k_t = k.transpose(2, 0, 1, 3)
        v_t = v.transpose(2, 0, 1, 3)
        decay_t = decay.transpose(2, 0, 1)
        beta_t = beta.transpose(2, 0, 1)
        init_state = jnp.zeros((bsz, num_heads, head_dim, head_dim), dtype=x.dtype)

        def step(state, inputs):
            q_i, k_i, v_i, decay_i, beta_i = inputs
            pred = jnp.einsum("bhd,bhde->bhe", k_i, state)
            delta = v_i - pred
            update = jnp.einsum(
                "bhd,bhe->bhde",
                k_i,
                delta,
            )
            if self.fixed_decay or not self.delta_net:
                branch = -decay_i[..., None, None] * state + beta_i[..., None, None] * update
            else:
                branch = beta_i[..., None, None] * update
            state = state + branch
            out_i = jnp.einsum("bhd,bhde->bhe", q_i, state)
            return state, out_i

        _, out_t = jax.lax.scan(step, init_state, (q_t, k_t, v_t, decay_t, beta_t))
        # scan returns [S, B, H, d_h]. Restore the standard [B, S, H, d_h]
        # layout before flattening heads; otherwise future sequence positions
        # get interleaved into earlier feature vectors when H > 1.
        gdn_o = out_t.transpose(1, 0, 2, 3)
        out = gdn_o
        if self.gdn_rmsnorm:
            out = _rms_norm(out)
        out = out * jax.nn.silu(output_gate.transpose(0, 2, 1, 3))
        out = out.reshape(bsz, seqlen, width)
        return out @ out_w, gdn_o

    def _mlp(self, x, params):
        fc1_w, fc2_w = params
        hidden = jax.nn.gelu(x @ fc1_w)
        return hidden @ fc2_w

    def _get_features_and_gdn_o(self, x, *, collect_gdn_o: bool):
        if self.input_dim is None:
            tok = self.embed(x)
            pos = self.pos_embed(jnp.arange(x.shape[1])[None, ...])
            h = tok + pos
        else:
            h = self.input_proj(x)

        if self.delta_net:
            block_params = (
                self.blocks.gdn.query_proj.kernel.value,
                self.blocks.gdn.key_proj.kernel.value,
                self.blocks.gdn.value_proj.kernel.value,
                self.blocks.gdn.output_proj.kernel.value,
                self.blocks.gdn.g_proj.kernel.value,
                self.blocks.mlp.fc1.kernel.value,
                self.blocks.mlp.fc2.kernel.value,
            )
        else:
            block_params = (
                self.blocks.gdn.query_proj.kernel.value,
                self.blocks.gdn.key_proj.kernel.value,
                self.blocks.gdn.value_proj.kernel.value,
                self.blocks.gdn.output_proj.kernel.value,
                self.blocks.gdn.a_proj.kernel.value,
                self.blocks.gdn.b_proj.kernel.value,
                self.blocks.gdn.g_proj.kernel.value,
                self.blocks.gdn.a_log.kernel.value,
                self.blocks.gdn.dt_bias.kernel.value,
                self.blocks.mlp.fc1.kernel.value,
                self.blocks.mlp.fc2.kernel.value,
            )
        residual_mult = self.residual_mult
        decay_mult = self.decay_mult
        beta_mult = self.beta_mult

        def block_body(carry, params):
            if self.delta_net:
                q_w, k_w, v_w, out_w, g_w, fc1_w, fc2_w = params
                gdn_params = (q_w, k_w, v_w, out_w, g_w)
            else:
                (
                    q_w,
                    k_w,
                    v_w,
                    out_w,
                    a_w,
                    b_w,
                    g_w,
                    a_log,
                    dt_bias,
                    fc1_w,
                    fc2_w,
                ) = params
                gdn_params = (q_w, k_w, v_w, out_w, a_w, b_w, g_w, a_log, dt_bias)
            gdn_in = _rms_norm(carry)
            gdn_branch, gdn_o = self._gated_delta(
                gdn_in,
                gdn_params,
                decay_mult=decay_mult,
                beta_mult=beta_mult,
            )
            carry = carry + residual_mult * gdn_branch

            mlp_in = _rms_norm(carry)
            mlp_branch = self._mlp(mlp_in, (fc1_w, fc2_w))
            carry = carry + residual_mult * mlp_branch
            if collect_gdn_o:
                return carry, jnp.mean(jnp.square(gdn_o))
            return carry, None

        def run_blocks(carry):
            return jax.lax.scan(block_body, carry, block_params)

        def loop_body(carry, _):
            x_out, gdn_o_ms = run_blocks(carry)
            if self.explicit_loop_mult:
                # Legacy loop scaling: expose the finite stack displacement as
                # a separate loop branch instead of absorbing it into residual_mult.
                x_out = carry + self.loop_mult * (x_out - carry)
            return x_out, gdn_o_ms

        h, gdn_o_ms = jax.lax.scan(loop_body, h, xs=None, length=self.loops)
        if collect_gdn_o:
            return h, jnp.sqrt(jnp.mean(gdn_o_ms))
        return h, None

    def get_features(self, x):
        h, _ = self._get_features_and_gdn_o(x, collect_gdn_o=False)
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
    def get_features_logits_and_metrics(self, x):
        h, state_rms = self._get_features_and_gdn_o(x, collect_gdn_o=True)
        logits = self._readout_logits(h)
        return h, logits, {"state_rms": state_rms}

    @nnx.jit
    def get_classification_logits(self, x):
        h = self.get_features(x)
        # Image-level CIFAR5M labels use an average-pooled sequence summary.
        # Keep the same final RMSNorm used by token readout before the classifier.
        return self._readout_logits(self._classification_pool(h))

    @nnx.jit
    def get_features_classification_logits_and_metrics(self, x):
        h, state_rms = self._get_features_and_gdn_o(x, collect_gdn_o=True)
        logits = self._readout_logits(self._classification_pool(h))
        return h, logits, {"state_rms": state_rms}

    def __call__(self, x):
        h = self.get_features(x)
        return self._readout_logits(h)


class DeltaNetDecoder(GatedDeltaNetDecoder):
    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        super().__init__(cfg, rngs, delta_net=True)


class DecayDeltaNetDecoder(GatedDeltaNetDecoder):
    def __init__(self, cfg: DictConfig, rngs: nnx.Rngs):
        super().__init__(cfg, rngs, delta_net=True, fixed_decay=True)


def create_sharded_model(
    model_cfg: DictConfig,
    mesh: Mesh,
    seed: int,
    init_mult: Mapping[str, object] | None = None,
    *,
    delta_net: bool = False,
    fixed_decay: bool = False,
) -> GatedDeltaNetDecoder:
    @nnx.jit
    def _initialize_and_shard_model():
        model_cls = (
            DecayDeltaNetDecoder
            if fixed_decay
            else DeltaNetDecoder
            if delta_net
            else GatedDeltaNetDecoder
        )
        model = model_cls(model_cfg, nnx.Rngs(seed))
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


def default_delta_net_param_multiplier_dict(model_cfg: DictConfig, default=1.0) -> dict[str, object]:
    return default_param_multiplier_dict(model_cfg, default=default, delta_net=True)


def create_sharded_delta_net_model(
    model_cfg: DictConfig,
    mesh: Mesh,
    seed: int,
    init_mult: Mapping[str, object] | None = None,
) -> DeltaNetDecoder:
    return create_sharded_model(
        model_cfg,
        mesh,
        seed,
        init_mult=init_mult,
        delta_net=True,
    )


def default_decay_delta_net_param_multiplier_dict(model_cfg: DictConfig, default=1.0) -> dict[str, object]:
    return default_param_multiplier_dict(model_cfg, default=default, delta_net=True)


def create_sharded_decay_delta_net_model(
    model_cfg: DictConfig,
    mesh: Mesh,
    seed: int,
    init_mult: Mapping[str, object] | None = None,
) -> DecayDeltaNetDecoder:
    return create_sharded_model(
        model_cfg,
        mesh,
        seed,
        init_mult=init_mult,
        delta_net=True,
        fixed_decay=True,
    )


delta_net = SimpleNamespace(
    format_param_path=format_param_path,
    default_param_multiplier_dict=default_delta_net_param_multiplier_dict,
    create_sharded_model=create_sharded_delta_net_model,
)

decay_delta_net = SimpleNamespace(
    format_param_path=format_param_path,
    default_param_multiplier_dict=default_decay_delta_net_param_multiplier_dict,
    create_sharded_model=create_sharded_decay_delta_net_model,
)
