"""Short runs of the paper's training code (picodo: its model, optimizer transformations, schedule, loaders and loss)
over one size of the model, in one compiled loop with all learning rates and seeds in parallel on a GPU.

    python picodo_size.py solve CACHE.json [hydra overrides, with the scaled size at a value other than its base]
    python picodo_size.py OUT.json CACHE.json|- SIZE LO:HI SEEDS [hydra overrides]

SIZE is the model field that is scaled (D, L, S, loops or E, with its base in model.base_SIZE; the other sizes must
equal their bases, e.g. model.L=2 model.base_L=2). With a cache file, the run is scaled as picodo/main.py scales it
(scale=true): AutoP's exponents for that size, solved once on picodo's program at the base sizes by the `solve`
command and stored in CACHE.json, give every initialization, learning-rate, epsilon and model multiplier ("autop").
With "-", every hyperparameter keeps the config's value ("sp"). The sweep multiplies the learning rate of the config by
2^k for k in LO..HI. The data are picodo's own loaders: character-level text in $OPEN_DATA by default, or
ds_path=.../cifar5m_y for image classification from grayscale pixels (train.bin, test.bin and the *_labels.bin files
of picodo's CIFAR-5M format; any 32x32 dataset in that format works). For the image tasks, solve the rule on the token
version of the model (no ds_path): the exponents apply to the parameters of the same name. Environment: CHUNK (runs
per vmap call; set it on the python command, after any `cd ... &&`). For example, a looped transformer:

    A="step=1000 model.L=2 model.base_L=2 model.D=128 model.base_D=128 model.S=64 model.base_S=64 opt.B=64 \
       opt.warmup_steps=100 opt.lr=1 model.base_loops=1"
    python picodo_size.py solve out/loops.json $A "opt.name='adam|lr:1'" model.loops=2
    for R in 1 2 4 8 16; do
      python picodo_size.py out/loop_${R}_sp.json - loops -13:-5 2 $A "opt.name='adam|lr:1'" model.loops=$R
      python picodo_size.py out/loop_${R}_autop.json out/loops.json loops -13:-5 2 $A "opt.name='adam|lr:1'" \\
        model.loops=$R
    done
"""
import copy, json, os, sys, time, types, warnings
warnings.filterwarnings("ignore")
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)
import numpy as np
import jax, jax.numpy as jnp
import optax
from flax import nnx
from hydra import compose, initialize_config_dir
from jax.experimental import mesh_utils
from jax.sharding import Mesh
import autop as autop_pkg
from picodo import train as ptrain, data as pdata, utils as putils
import picodo.main as pmain

DS = os.environ.get("OPEN_DATA", os.path.expanduser("~/data/open"))      # the default dataset, unless ds_path=...
solve_only = sys.argv[1] == "solve"
if solve_only:
    cache, overrides = sys.argv[2], sys.argv[3:]
else:
    out, cache, size_key = sys.argv[1], sys.argv[2], sys.argv[3]
    lo, hi = (int(x) for x in sys.argv[4].split(":"))
    seeds, overrides = int(sys.argv[5]), sys.argv[6:]
    ks = list(range(lo, hi + 1))
scaled = cache != "-"

# AutoP's exponents are solved once per base configuration and reused at every size
real_autop = autop_pkg.autop


def cached_autop(program, base, symbol, scaled=None, **kw):
    if os.path.exists(cache):
        d = json.load(open(cache))
        assert d["symbol"] == symbol, (d["symbol"], symbol)
        return types.SimpleNamespace(exponents=d["exponents"], written=d["written"])
    t0 = time.time()
    res = real_autop(program, base, symbol, scaled=scaled, **kw)
    json.dump({"symbol": symbol, "meets": bool(res.meets), "seconds": time.time() - t0,
               "exponents": {k: float(v) for k, v in res.exponents.items()},
               "written": {k: float(v) for k, v in res.written.items()}}, open(cache, "w"), indent=1)
    print(f"solved {symbol} in {time.time() - t0:.0f}s, meets={res.meets}", flush=True)
    return res


autop_pkg.autop = cached_autop
with initialize_config_dir(config_dir=f"{REPO}/picodo/configs", version_base=None):
    default_ds = [] if any(o.startswith("ds_path=") for o in overrides) else [f"ds_path={DS}"]
    cfg = compose(config_name="default", overrides=["wandb_mode=disabled", f"scale={'true' if scaled else 'false'}"]
                  + default_ds + overrides)
pmain._apply_scaled_hypers(cfg)          # resolves the shorthands; under scale=true, sets every multiplier
if solve_only:
    for k, v in sorted(json.load(open(cache))["exponents"].items()):
        w = json.load(open(cache))["written"].get(k, 0.0)
        if abs(v - w) > 1e-9:
            print(f"  {k:44s} {v:+.3f}  written {w:+.3f}")
    sys.exit()

B, S = ptrain._resolve_sequence_batch_size(cfg), int(cfg.model.S)
ptrain._resolve_warmup_steps(cfg, B * S)
task = ptrain.configure_model_for_task(cfg)
loader_kwargs = {}
if cfg.arch == "resnet" and task in {"cifar5m", "cifar5m_y", "cifar5m_mse"}:
    loader_kwargs["image_shape"] = (ptrain.RESNET_IMAGE_SIZE, ptrain.RESNET_IMAGE_SIZE)
steps = ptrain._resolve_num_train_steps(cfg, B * S)
n_eval = ptrain._resolve_num_eval_steps(cfg, B * S, batch_size=B, task=task)
if task in {"cifar5m", "cifar5m_y", "cifar5m_mse"}:
    cfg.model.V = 256
arch = pmain._get_arch_module(str(cfg.arch))
mesh = Mesh(mesh_utils.create_device_mesh((1,), devices=jax.devices()[:1]), ("data",))

# picodo's own loaders (as in train.py), read ahead for the whole run
get_train, _ = pdata.make_loader(cfg.ds_path, cfg.model.S, B, "train", cfg.seed if cfg.shuffle else None,
                                 **loader_kwargs)
get_test, _ = pdata.make_loader(cfg.ds_path, cfg.model.S, B, "test", None, **loader_kwargs)
train_tok = jnp.asarray(np.stack([np.asarray(next(get_train)) for _ in range(steps)]))
eval_tok = jnp.asarray(np.stack([np.asarray(next(get_test)) for _ in range(n_eval)]))


def model_at(seed):
    model = arch.create_sharded_model(cfg.model, mesh, seed, init_mult=cfg.model.get("init_mult"))
    return nnx.split(model, nnx.Param, ...)


graphdef, ptmpl, resid = model_at(int(cfg.seed))
labels = jax.tree_util.tree_map_with_path(lambda p, _: arch.format_param_path(p), ptmpl.to_pure_dict())
names = sorted(set(jax.tree_util.tree_leaves(labels)))
mults = {h: dict(cfg.opt.get(f"{h}_mult") or {}) for h in ("lr", "eps", "ns_eps")}
schedule_fn = putils.get_scheduler(cfg.opt.schedule, cfg.opt.decay_frac, cfg.opt.warmup_steps, steps)
eps0, ns_eps0 = float(cfg.opt.get("eps", 1e-8)), float(cfg.opt.get("ns_eps", 1e-8))


def as_state(pd):
    st = copy.copy(ptmpl)
    st.replace_by_pure_dict(pd)
    return st


get_in_out = lambda batch: pdata.get_in_out(batch, task=task, input_dim=cfg.model.get("input_dim"))
loss_fn = (optax.l2_loss if task in {"regression"} | ptrain.CONTINUOUS_SIGNAL_TASKS
           else optax.softmax_cross_entropy_with_integer_labels)


def loss(pd, batch):
    """picodo's compute_batch_loss."""
    model = nnx.merge(graphdef, as_state(pd), resid)
    x, y, w = get_in_out(batch)
    if task in ptrain.CLASSIFICATION_TASKS and hasattr(model, "get_classification_logits"):
        logits = model.get_classification_logits(x)
    else:
        logits = model(x)
    losses = jnp.square(logits - y) if task in ptrain.MASKED_MSE_TASKS else loss_fn(logits, y)
    weighted = {"signal_ar", "particle", "kernel_synth"}
    unweighted = ({"regression"} | ptrain.CONTINUOUS_SIGNAL_TASKS | ptrain.CLASSIFICATION_TASKS) - weighted
    if task in unweighted:
        return jnp.mean(losses)
    return jnp.sum(losses * w) / w.sum()


def run(pd, x):
    """x: the multiplier 2^k on the learning rate."""
    tx = optax.multi_transform(
        {n: ptrain._make_optimizer_transform(cfg, schedule_fn, float(mults["lr"].get(n, 1.0)) * x,
                                             eps=eps0 * float(mults["eps"].get(n, 1.0)),
                                             ns_eps=ns_eps0 * float(mults["ns_eps"].get(n, 1.0)), param_name=n)
         for n in names}, labels)

    def step(carry, batch):
        pd, st = carry
        l, g = jax.value_and_grad(loss)(pd, batch)
        upd, st = tx.update(g, st, pd)
        return (optax.apply_updates(pd, upd), st), l
    (pd, _), ls = jax.lax.scan(step, (pd, tx.init(pd)), train_tok)
    return jnp.mean(jax.lax.map(lambda b: loss(pd, b), eval_tok)), jnp.mean(ls[-max(1, steps // 20):])


run_all = jax.jit(jax.vmap(run))
combos = [(k, s) for k in ks for s in range(seeds)]
inits = {s: jax.tree_util.tree_map(jnp.asarray, model_at(int(cfg.seed) + s)[1].to_pure_dict()) for s in range(seeds)}
chunk = int(os.environ.get("CHUNK", 24))
size = int(cfg.model[size_key])
res, t0 = {}, time.time()
for i in range(0, len(combos), chunk):
    cs = combos[i:i + chunk]
    pd = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *[inits[s] for _, s in cs])
    ev, trl = run_all(pd, jnp.asarray([2.0 ** k for k, _ in cs], jnp.float32))
    for (k, s), a, b in zip(cs, np.asarray(ev), np.asarray(trl)):
        res[(k, s)] = (float(a) if np.isfinite(a) else None, float(b) if np.isfinite(b) else None)
        print(f"{cfg.arch} {size_key} {size} {'autop' if scaled else 'sp':5s} lr 2^{k:+d} seed {s} "
              f"test {res[(k, s)][0]} ({time.time() - t0:.0f}s)", flush=True)
rows = [{"D": size, "autop": scaled, "log2lr": k, "loss": [res[(k, s)][0] for s in range(seeds)],
         "train": [res[(k, s)][1] for s in range(seeds)]} for k in ks]
json.dump({"arch": str(cfg.arch), "opt": str(cfg.opt.name), "size_key": size_key, "size": size, "steps": steps, "B": B,
           "S": S, "seeds": seeds, "lr": float(cfg.opt.lr), "overrides": overrides, "rows": rows}, open(out, "w"))
print("DONE", flush=True)
