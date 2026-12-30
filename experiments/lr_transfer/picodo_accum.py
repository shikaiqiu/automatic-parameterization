"""One run of the paper's training code (picodo: its model, optimizer transformations, schedule, data order and loss)
at a width whose full batch does not fit on one GPU: the gradient of a step is accumulated over MICRO equal parts of
the batch, which gives the gradient of the full batch (the loss is a mean over tokens).

    python picodo_accum.py OUT.json LOG2_LR_MULT MICRO SEG [hydra overrides]

The run uses the standard parameterization (every hyperparameter at the config's value) with the learning rate times
2^LOG2_LR_MULT, trains in segments of SEG steps (progress is printed after each) and reports the test loss as
picodo/train.py does (the mean over ceil(T_eval / (B S)) sequential batches of val.bin). Environment: OPEN_DATA (the
directory with train.bin and val.bin). For example, AdaMuon at width 4096 with a batch of 512 sequences in 16 parts:

    OPEN_DATA=/data/open python picodo_accum.py out.json -5 16 30 model.D=4096 "opt.name='adamuon|lr:5e-3'" opt.lr=1
"""
import copy, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)
import numpy as np
import jax, jax.numpy as jnp
import optax
from flax import nnx
from hydra import compose, initialize_config_dir
from picodo import train as ptrain, data as pdata, utils as putils, autop_program as prog
import picodo.main as pmain

DS = os.environ["OPEN_DATA"]          # the directory with train.bin and val.bin (uint8 tokens)
out, k, M, SEG, overrides = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]

with initialize_config_dir(config_dir=f"{REPO}/picodo/configs", version_base=None):
    cfg = compose(config_name="default", overrides=["wandb_mode=disabled", f"ds_path={DS}", "scale=false"] + overrides)
ptrain.resolve_config_shorthands(cfg)
B, S = ptrain._resolve_sequence_batch_size(cfg), int(cfg.model.S)
ptrain._resolve_warmup_steps(cfg, B * S)
task = ptrain.configure_model_for_task(cfg)
steps = ptrain._resolve_num_train_steps(cfg, B * S)
n_eval = ptrain._resolve_num_eval_steps(cfg, B * S, batch_size=B, task=task)
arch = pmain._get_arch_module(str(cfg.arch))

assert B % M == 0, (B, M)
tr = np.memmap(os.path.join(DS, "train.bin"), dtype=np.uint8, mode="r")
va = np.memmap(os.path.join(DS, "val.bin"), dtype=np.uint8, mode="r")
assert steps * B * S <= len(tr) and n_eval * B * S <= len(va)
train_tok = np.asarray(tr[:steps * B * S]).reshape(steps, M, B // M, S)
eval_tok = jnp.asarray(np.asarray(va[:n_eval * B * S]).reshape(n_eval * M, B // M, S))

graphdef, ptmpl, resid = nnx.split(prog._model(arch, cfg), nnx.Param, ...)
labels = jax.tree_util.tree_map_with_path(lambda p, _: arch.format_param_path(p), ptmpl.to_pure_dict())
names = sorted(set(jax.tree_util.tree_leaves(labels)))
schedule_fn = putils.get_scheduler(cfg.opt.schedule, cfg.opt.decay_frac, cfg.opt.warmup_steps, steps)
eps0, ns_eps0 = float(cfg.opt.get("eps", 1e-8)), float(cfg.opt.get("ns_eps", 1e-8))
tx = optax.multi_transform({n: ptrain._make_optimizer_transform(cfg, schedule_fn, 2.0 ** k, eps=eps0, ns_eps=ns_eps0,
                                                                 param_name=n) for n in names}, labels)


def as_state(pd):
    st = copy.copy(ptmpl)
    st.replace_by_pure_dict(pd)
    return st


def loss(pd, batch):
    model = nnx.merge(graphdef, as_state(pd), resid)
    x, y, w = pdata.get_in_out(batch.astype(jnp.int32), task=task, input_dim=cfg.model.get("input_dim"))
    losses = optax.softmax_cross_entropy_with_integer_labels(model(x), y)
    return jnp.sum(losses * w) / w.sum()


def step(carry, parts):
    pd, st = carry

    def add(acc, b):
        l, g = jax.value_and_grad(loss)(pd, b)
        return (acc[0] + l / M, jax.tree_util.tree_map(lambda a, x: a + x / M, acc[1], g)), None
    (l, g), _ = jax.lax.scan(add, (jnp.zeros(()), jax.tree_util.tree_map(jnp.zeros_like, pd)), parts)
    upd, st = tx.update(g, st, pd)
    return (optax.apply_updates(pd, upd), st), l


segment = jax.jit(lambda pd, st, toks: jax.lax.scan(step, (pd, st), toks))
evaluate = jax.jit(lambda pd: jnp.mean(jax.lax.map(lambda b: loss(pd, b), eval_tok)))
pd = jax.tree_util.tree_map(jnp.asarray, ptmpl.to_pure_dict())
st = tx.init(pd)
t0, last = time.time(), []
for i in range(0, steps, SEG):
    (pd, st), ls = segment(pd, st, jnp.asarray(train_tok[i:i + SEG]))
    last = list(np.asarray(ls))
    print(f"{cfg.opt.name} D {cfg.model.D} lr 2^{k:+g} step {min(i + SEG, steps)}/{steps} "
          f"train {float(np.mean(last)):.4f} ({time.time() - t0:.0f}s)", flush=True)
    if not np.isfinite(last[-1]):
        break
test = float(evaluate(pd)) if np.isfinite(last[-1]) else None
print(f"{cfg.opt.name} D {cfg.model.D} lr 2^{k:+g} test {test} ({time.time() - t0:.0f}s)", flush=True)
json.dump({"opt": str(cfg.opt.name), "D": int(cfg.model.D), "B": B, "steps": steps, "micro": M, "log2_lr_mult": k,
           "test": test, "train_last": float(np.mean(last)), "overrides": overrides,
           "rows": [{"D": int(cfg.model.D), "autop": False, "log2lr": k, "loss": [test]}]}, open(out, "w"))
print("DONE", flush=True)
