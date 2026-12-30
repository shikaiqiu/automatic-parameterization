"""The paper's training programs (picodo) as AutoP programs, and the multipliers picodo applies when it
scales a run (picodo/main.py, scale=True).

A picodo config at base sizes becomes program_at(sizes) -> (fn, (params, data, hp)): the model is
built at the sizes outside fn to give the initial parameters (inputs, so their scales are the
initialization hyperparameters), and rebuilt inside fn with the model multipliers of hp (traced), then
merged with the parameters it is given. Training is picodo's own optimizer (optax, with a learning rate,
an epsilon and a Newton-Schulz epsilon multiplier per parameter name, as in picodo) run through
AutoP's test loop (autop.cases.mlp.train_batches) on a fixed batch, and the program returns the loss of the
trained network on that batch. hp holds every multiplier the config has; AutoP gives no exponent to one
the program never reads.
"""
import copy
import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from jax.experimental import mesh_utils
from jax.sharding import Mesh
from omegaconf import OmegaConf, open_dict

from autop.cases.mlp import STEPS, train_batches

SIZE_KEYS = {"width": "D", "depth": "L", "ctx": "S", "loops": "loops", "experts": "E"}
MODEL_MULTS = ("residual_mult", "attn_logits_mult", "loop_mult", "rope_scale_mult", "decay_mult", "beta_mult",
               "gate_mult")


def _modules():
    from picodo import main as pmain, train as ptrain
    return pmain, ptrain


def make(config, symbol, B=2, steps=STEPS):
    """config: a picodo config (dict) at the base sizes; symbol: the size that scales ('width' sets
    model.D, 'depth' model.L, 'ctx' model.S, 'loops' model.loops, 'experts' model.E), or 'b' for the batch
    size at a fixed number of examples (sizes {'B', 'T'}: T steps on fresh batches of B sequences, the
    moment rates' multipliers b1_mult and b2_mult as hyperparameters, and the loss on a held-out batch of B)."""
    pmain, ptrain = _modules()
    config = copy.deepcopy(config)
    batch = symbol == "b"
    key = None if batch else SIZE_KEYS[symbol]

    def build(sizes, mults=None):
        cfg = OmegaConf.create(copy.deepcopy(config), flags={"allow_objects": True})
        with open_dict(cfg.model):
            if key is not None:
                cfg.model[key] = int(sizes[symbol])
            for m, v in (mults or {}).items():
                cfg.model[m] = v
        ptrain.resolve_config_shorthands(cfg)
        ptrain.configure_model_for_task(cfg)
        if str(cfg.arch) == "resnet":
            # images: the model's square of grayscale pixels (picodo's RESNET_IMAGE_SIZE) and ten classes
            with open_dict(cfg.model):
                cfg.model.S = cfg.model.base_S = int(ptrain.RESNET_SEQUENCE_LENGTH)
                cfg.model.input_dim, cfg.model.output_dim, cfg.model.classification = 1, 10, True
        arch = pmain._get_arch_module(str(cfg.arch))
        graphdef, params, residual = nnx.split(_model(arch, cfg), nnx.Param, ...)
        return cfg, arch, graphdef, params, residual

    def program_at(sizes):
        cfg, arch, graphdef, params, residual = build(sizes)
        pure = jax.tree_util.tree_map(lambda x: np.asarray(x, np.float32), params.to_pure_dict())
        names = list(param_names(arch, pure).values())
        V, S = int(cfg.model.V), int(cfg.model.S)
        rng = np.random.default_rng(1)
        image = str(cfg.arch) == "resnet"
        if image:
            T = steps
            data = {"x": rng.standard_normal((B, S, 1)).astype(np.float32),
                    "y": rng.integers(0, 10, (B,)).astype(np.int32)}
        elif batch:
            T = int(sizes["T"])
            data = {"tok": rng.integers(0, V, (T, int(sizes["B"]), S + 1)).astype(np.int32),
                    "eval": np.random.default_rng(2).integers(0, V, (B, S + 1)).astype(np.int32)}
        else:
            T = steps
            data = {"tok": rng.integers(0, V, (B, S + 1)).astype(np.int32)}
        one = {n: np.float32(1.0) for n in names}
        hp = {"lr": dict(one), "eps": dict(one), "ns_eps": dict(one)}
        if batch:
            hp["b1_mult"] = hp["b2_mult"] = np.float32(1.0)
        if float(cfg.opt.get("weight_decay", 0.0)) != 0.0:
            hp["weight_decay_mult"] = np.float32(1.0)
        for m in MODEL_MULTS:
            if cfg.model.get(m) is not None:
                hp[m] = np.float32(float(cfg.model[m]))

        def fn(pure_params, data, hp):
            cfg_t, arch_t, gdef, ptmpl, resid = build(sizes, {m: hp[m] for m in MODEL_MULTS if m in hp})
            with open_dict(cfg_t.opt):
                cfg_t.opt.schedule = "const"
                cfg_t.opt.warmup_steps = 0
                cfg_t.opt.warmup_tokens = None
                for m in ("b1_mult", "b2_mult", "weight_decay_mult"):
                    if m in hp:
                        cfg_t.opt[m] = hp[m]
            eps, ns_eps = float(cfg_t.opt.get("eps", 1e-8)), float(cfg_t.opt.get("ns_eps", 1e-8))
            tx = optax.multi_transform(
                {n: ptrain._make_optimizer_transform(cfg_t, lambda _: 1.0, hp["lr"][n], eps=eps * hp["eps"][n],
                                                     ns_eps=ns_eps * hp["ns_eps"][n], param_name=n)
                 for n in names},
                jax.tree_util.tree_map_with_path(lambda p, _: arch_t.format_param_path(p), ptmpl.to_pure_dict()))

            def as_state(pd):
                st = copy.copy(ptmpl)
                st.replace_by_pure_dict(pd)
                return st

            def loss(pd, tok, y=None):
                model = nnx.merge(gdef, as_state(pd), resid)
                if image:
                    return optax.softmax_cross_entropy_with_integer_labels(model(tok), y).mean()
                logits = model(tok[:, :-1])
                return optax.softmax_cross_entropy_with_integer_labels(logits, tok[:, 1:]).mean()

            def update(pd, g, st, hp_):
                upd, st = tx.update(g, st, pd)
                return optax.apply_updates(pd, upd), st

            if image:
                batches = tuple(jnp.broadcast_to(data[k], (T,) + data[k].shape) for k in ("x", "y"))
                trained = train_batches(loss, pure_params, update, tx.init(pure_params), batches, hp)
                return loss(trained, data["x"], data["y"])
            batches = (data["tok"],) if batch else (jnp.broadcast_to(data["tok"], (T,) + data["tok"].shape),)
            trained = train_batches(loss, pure_params, update, tx.init(pure_params), batches, hp)
            return loss(trained, data["eval"] if batch else data["tok"])

        return fn, (pure, data, hp)

    return program_at


def param_names(arch, pure):
    """Each parameter leaf's AutoP name (trace.leaf_name) -> picodo's name for it."""
    from autop.trace import leaf_name
    out = {}

    def visit(path, _):
        out[leaf_name(path)] = arch.format_param_path(path)
    jax.tree_util.tree_map_with_path(visit, pure)
    return out


def _model(arch, cfg):
    """picodo's model for cfg on one device, at picodo's own initialization."""
    mesh = Mesh(mesh_utils.create_device_mesh((1,), devices=jax.devices()[:1]), ("data",))
    return arch.create_sharded_model(cfg.model, mesh, int(cfg.seed), init_mult=None)


def scaled_multipliers(cfg):
    """The multipliers of a picodo run at cfg's sizes, scaled from its base sizes (model.base_D, base_L,
    base_S, base_loops, base_E and opt.base_B) by AutoP's exponents: one solve per size that differs from
    its base, each at the base sizes, a multiplier being the product over the sizes of (size / base) to its
    exponent (for the batch size, of base_B / B, the exponents being in b = 1/B). Returns ({model field:
    value}, {opt field: value}) with init_mult, lr_mult, eps_mult and ns_eps_mult per parameter name."""
    from autop import autop
    pmain, _ = _modules()
    base = OmegaConf.to_container(cfg, resolve=True)
    base["model"].pop("init_mult", None)
    for k in ("lr_mult", "eps_mult", "ns_eps_mult"):
        base["opt"].pop(k, None)
    moves = []
    for symbol, key in SIZE_KEYS.items():
        b0 = cfg.model.get(f"base_{key}")
        if b0 is not None and key in cfg.model and int(cfg.model[key]) != int(b0):
            base["model"][key] = int(b0)
            moves.append((symbol, int(b0), float(cfg.model[key]) / float(b0)))
    B0 = cfg.opt.get("base_B")
    if B0 is not None and int(cfg.opt.B) != int(B0):
        base["opt"]["B"] = int(B0)
        moves.append(("b", None, float(B0) / float(cfg.opt.B)))
    logm = {}
    for symbol, b0, ratio in moves:
        if symbol == "b":
            res = autop(make(base, "b", B=4), {"B": 8, "T": 4}, "b", scaled={"B": 4, "T": 8})
        else:
            res = autop(make(base, symbol), {symbol: b0}, symbol)
        for k, e in res.exponents.items():
            # a multiplier on top of the program as written (picodo's own initialization already scales)
            logm[k] = logm.get(k, 0.0) + (e - res.written[k]) * math.log(ratio)
    arch = pmain._get_arch_module(str(cfg.arch))
    names = param_names(arch, nnx.split(_model(arch, cfg), nnx.Param, ...)[1].to_pure_dict())
    m = lambda k: math.exp(logm[k])
    model_out = {"init_mult": {nm: m(f"init:{leaf}") for leaf, nm in names.items() if f"init:{leaf}" in logm}}
    opt_out = {f"{h}_mult": {nm: m(f"hp:{h}/{nm}") for nm in names.values() if f"hp:{h}/{nm}" in logm}
               for h in ("lr", "eps", "ns_eps")}
    opt_out = {k: v for k, v in opt_out.items() if v}
    for f in MODEL_MULTS:
        if f"hp:{f}" in logm:
            model_out[f] = float(cfg.model.get(f, 1.0)) * m(f"hp:{f}")
    for f in ("b1_mult", "b2_mult", "weight_decay_mult"):
        if f"hp:{f}" in logm:
            opt_out[f] = float(cfg.opt.get(f, 1.0)) * m(f"hp:{f}")
    return model_out, opt_out
