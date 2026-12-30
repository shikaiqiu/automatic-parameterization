"""The batch-size sweeps of the paper's three-block transformer on OpenWebText, with the paper's own training code
(picodo: its model, its optimizer transformations, its schedule, its data order and its loss) inside one compiled
loop, so that all values of the swept hyperparameter train in parallel on a GPU.

    python picodo_batch.py solve MULTS.json [hydra overrides, with opt.B = 2 * opt.base_B]
        AutoP's multipliers for doubling the batch size, from one solve of picodo's training program
        (picodo/autop_program.py), e.g. for Adam: learning rates x 2^(1/2), epsilons x 2^(-1/2), moment rates and the
        weight decay per step x 2.
    python picodo_batch.py OUT.json MULTS.json|- HYPER LO:HI SEEDS [hydra overrides]

HYPER is lr, wd, b1 or b2: the sweep multiplies that hyperparameter's value in the config (for wd, the config's
opt.weight_decay; for b1 and b2, the rates 1 - beta) by 2^k for k in LO..HI. With a multipliers file (written by
the solve command), AutoP's multipliers for doubling the batch size are raised to log2(opt.B / opt.base_B) and
applied ("autop"). With "-", every hyperparameter keeps the config's value ("sp"). Environment: CHUNK (runs per vmap
call).

What is the same as picodo/train.py: the config (hydra, configs/default.yaml), the model and its initialization at
cfg.seed, `_make_optimizer_transform` per parameter with the same schedule, the batches (sequential blocks of B * S
tokens of train.bin), the loss with its mask, and the test loss (the mean over ceil(T_eval / (B S)) sequential batches
of val.bin). What differs: no intermediate evaluations and no logging.
"""
import copy, json, math, os, sys, time, warnings
warnings.filterwarnings("ignore")
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)
import numpy as np
import jax, jax.numpy as jnp
import optax
from flax import nnx
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict
from picodo import train as ptrain, data as pdata, utils as putils, autop_program as prog
import picodo.main as pmain

DS = os.environ["OPEN_DATA"]          # the directory with train.bin and val.bin (uint8 tokens)


def compose_config(overrides):
    with initialize_config_dir(config_dir=f"{REPO}/picodo/configs", version_base=None):
        return compose(config_name="default", overrides=["wandb_mode=disabled", f"ds_path={DS}"] + list(overrides))


if sys.argv[1] == "solve":
    cfg = compose_config(sys.argv[3:] + ["scale=true"])
    ptrain.resolve_config_shorthands(cfg)
    ptrain.configure_model_for_task(cfg)
    assert int(cfg.opt.B) == 2 * int(cfg.opt.base_B), "solve at twice the base batch size"
    t0 = time.time()
    model_mults, opt_mults = prog.scaled_multipliers(cfg)
    as_plain = lambda x: OmegaConf.to_container(x, resolve=True) if OmegaConf.is_config(x) else x
    json.dump({"model": as_plain(model_mults), "opt": as_plain(opt_mults), "seconds": time.time() - t0,
               "overrides": sys.argv[3:]}, open(sys.argv[2], "w"), indent=1)
    print("solved in", round(time.time() - t0), "s", {k: v for k, v in opt_mults.items() if not isinstance(v, dict)})
    sys.exit()

out, mults_file, hyper = sys.argv[1], sys.argv[2], sys.argv[3]
lo, hi = (int(x) for x in sys.argv[4].split(":"))
seeds, overrides = int(sys.argv[5]), sys.argv[6:]
ks = list(range(lo, hi + 1))

cfg = compose_config(overrides + ["scale=false"])
ptrain.resolve_config_shorthands(cfg)
B, S = ptrain._resolve_sequence_batch_size(cfg), int(cfg.model.S)
ptrain._resolve_warmup_steps(cfg, B * S)
task = ptrain.configure_model_for_task(cfg)
steps = ptrain._resolve_num_train_steps(cfg, B * S)
n_eval = ptrain._resolve_num_eval_steps(cfg, B * S, batch_size=B, task=task)
arch = pmain._get_arch_module(str(cfg.arch))
wd0 = float(cfg.opt.get("weight_decay", 0.0))
assert hyper != "wd" or wd0 > 0, "sweep the weight decay around a nonzero opt.weight_decay"

# AutoP's multipliers at this batch size (all one under sp)
mult = {"lr": {}, "eps": {}, "ns_eps": {}, "b1": 1.0, "b2": 1.0, "wd": 1.0, "init": {}}
if mults_file != "-":
    m = json.load(open(mults_file))
    power = math.log2(B / int(cfg.opt.base_B))
    for k in ("lr", "eps", "ns_eps"):
        mult[k] = {n: float(v) ** power for n, v in m["opt"].get(f"{k}_mult", {}).items()}
    for k, name in (("b1", "b1_mult"), ("b2", "b2_mult"), ("wd", "weight_decay_mult")):
        mult[k] = float(m["opt"].get(name, 1.0)) ** power
    mult["init"] = {n: float(v) ** power for n, v in m["model"].get("init_mult", {}).items()}
    assert all(abs(v - 1.0) < 1e-9 for v in mult["init"].values()), "a batch-size rule that moves the initialization"
    extra = {k: v for k, v in m["model"].items() if k != "init_mult" and abs(float(v) - 1.0) > 1e-9}
    assert not extra, extra         # a batch-size rule that moves a model multiplier

# data: the first steps * B * S tokens of train.bin in order, and the first n_eval batches of val.bin
tr = np.memmap(os.path.join(DS, "train.bin"), dtype=np.uint8, mode="r")
va = np.memmap(os.path.join(DS, "val.bin"), dtype=np.uint8, mode="r")
assert steps * B * S <= len(tr) and n_eval * B * S <= len(va)
train_tok = jnp.asarray(np.asarray(tr[:steps * B * S]).reshape(steps, B, S))
eval_tok = jnp.asarray(np.asarray(va[:n_eval * B * S]).reshape(n_eval, B, S))


def model_at(seed):
    c = copy.deepcopy(cfg)
    c.seed = seed
    return nnx.split(prog._model(arch, c), nnx.Param, ...)


graphdef, ptmpl, resid = model_at(int(cfg.seed))
labels = jax.tree_util.tree_map_with_path(lambda p, _: arch.format_param_path(p), ptmpl.to_pure_dict())
names = sorted(set(jax.tree_util.tree_leaves(labels)))
assert mults_file == "-" or set(names) == set(mult["lr"]) == set(mult["eps"]), (names, sorted(mult["lr"]))
schedule_fn = putils.get_scheduler(cfg.opt.schedule, cfg.opt.decay_frac, cfg.opt.warmup_steps, steps)
eps0, ns_eps0 = float(cfg.opt.get("eps", 1e-8)), float(cfg.opt.get("ns_eps", 1e-8))
plain = OmegaConf.to_container(cfg, resolve=True)


def as_state(pd):
    st = copy.copy(ptmpl)
    st.replace_by_pure_dict(pd)
    return st


def loss(pd, batch):
    model = nnx.merge(graphdef, as_state(pd), resid)
    x, y, w = pdata.get_in_out(batch.astype(jnp.int32), task=task, input_dim=cfg.model.get("input_dim"))
    losses = optax.softmax_cross_entropy_with_integer_labels(model(x), y)
    return jnp.sum(losses * w) / w.sum()


def run(pd, x):
    """x: the multiplier 2^k on the swept hyperparameter."""
    one = lambda name: x if hyper == name else 1.0
    cfg_t = OmegaConf.create(copy.deepcopy(plain), flags={"allow_objects": True})
    with open_dict(cfg_t.opt):
        cfg_t.opt.b1_mult = mult["b1"] * one("b1")
        cfg_t.opt.b2_mult = mult["b2"] * one("b2")
        if wd0 > 0:        # the decay per step, wd0 * (its rule) * (the sweep), through the multiplier field
            cfg_t.opt.weight_decay = 1.0
            cfg_t.opt.weight_decay_mult = wd0 * mult["wd"] * one("wd")
    tx = optax.multi_transform(
        {n: ptrain._make_optimizer_transform(cfg_t, schedule_fn, mult["lr"].get(n, 1.0) * one("lr"),
                                             eps=eps0 * mult["eps"].get(n, 1.0),
                                             ns_eps=ns_eps0 * mult["ns_eps"].get(n, 1.0), param_name=n)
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
chunk = int(os.environ.get("CHUNK", 12 if B <= 128 else 6))
res, t0 = {}, time.time()
for i in range(0, len(combos), chunk):
    cs = combos[i:i + chunk]
    pd = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *[inits[s] for _, s in cs])
    ev, trl = run_all(pd, jnp.asarray([2.0 ** k for k, _ in cs], jnp.float32))
    for (k, s), a, b in zip(cs, np.asarray(ev), np.asarray(trl)):
        res[(k, s)] = (float(a) if np.isfinite(a) else None, float(b) if np.isfinite(b) else None)
        print(f"{cfg.opt.name} B {B} {'autop' if mults_file != '-' else 'sp':5s} {hyper} 2^{k:+d} seed {s} test "
              f"{res[(k, s)][0]} "
              f"({time.time() - t0:.0f}s)", flush=True)
rows = [{"D": B, "autop": mults_file != "-", "log2lr": k, "loss": [res[(k, s)][0] for s in range(seeds)],
         "train": [res[(k, s)][1] for s in range(seeds)]} for k in ks]
json.dump({"opt": str(cfg.opt.name), "B": B, "hyper": hyper, "steps": steps, "seeds": seeds, "lr": float(cfg.opt.lr),
           "weight_decay": wd0, "b1": float(cfg.opt.b1), "b2": float(cfg.opt.b2),
           "mult": {k: v for k, v in mult.items()}, "overrides": overrides, "rows": rows}, open(out, "w"))
print("DONE", flush=True)
