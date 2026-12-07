"""Learning-rate sweep of one block of a HuggingFace Flax model at one width, on a GPU: the library's initialization
with one learning rate (rule "library") and AutoP's answer scaled from the base width (rule "autop"), on
character-level text ($OPEN_DATA, as in ../transformer_optimizers) or CIFAR-10 for ViT ($CIFAR_DIR). All learning
rates and seeds of a rule train at once under vmap.

    python hf_width.py KIND WIDTH ANSWERS_DIR OUT.json [steps] [seeds] [lo:hi of log2 lr]

ANSWERS_DIR holds KIND.json from hf_solve.py. Environment: ANCHOR (the base width, 64), INIT_MULT (one factor on
every drawn weight under both rules, tuned at the base width together with the learning rate), CHUNK (runs per
vmap call), TABLE=mup (the second rule is muP's table applied to the code as written instead of AutoP's answer: they
differ in the key projections, whose scaling depends on how the implementation scales its attention logits).
"""
import json, os, sys, time, warnings, zlib
warnings.filterwarnings("ignore")
import numpy as np
import jax, jax.numpy as jnp
from flax.traverse_util import flatten_dict, unflatten_dict
from autop.examples import hf as H
import hf_extra as extra                                 # the kinds bert_lm, roberta_lm, electra_lm

kind, n, ans_dir, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
SEEDS = int(sys.argv[6]) if len(sys.argv) > 6 else 2
lo, hi = (int(x) for x in sys.argv[7].split(":")) if len(sys.argv) > 7 else (-13, -3)
LOG2_LRS = list(range(lo, hi + 1))
S, B, V, HEADS, N0 = 64, 64, 96, 4, int(os.environ.get("ANCHOR", 64))
INIT_MULT = float(os.environ.get("INIT_MULT", 1.0))      # one factor on every drawn leaf, under both rules
WARM, EVAL_BATCHES = max(1, STEPS // 20), 8
DATA = os.path.join(os.path.expanduser(os.environ.get("OPEN_DATA", "~/data/open")), "")
H.V, H.S, H.H = V, S, HEADS
answer = json.load(open(f"{ans_dir}/{kind}.json"))["exponents"]
if os.environ.get("TABLE") == "mup":      # the rule "autop" then applies muP's table to the code as written: every key
    from autop.examples.hf_coord import mup_table       # projection as a hidden matrix (autop.examples.hf_coord)
    answer = mup_table(answer)

def tokens(split, count, seed):
    d = np.memmap(DATA + split + ".bin", dtype=np.uint8, mode="r")
    idx = np.random.default_rng(seed).integers(0, len(d) - S - 2, count)
    return np.minimum(d[idx[:, None] + np.arange(S + 1)[None]].astype(np.int32), V - 1)

MLM = ("bert", "roberta", "electra", "distilbert", "albert", "robertapre", "xlmr")
TASK = ("causal" if kind in H.CAUSAL else "xy" if kind in extra.XY else "mlm" if kind in MLM
        else "vit" if kind == "vit" else None)
assert TASK, kind

def cifar(split):
    import pickle
    root = os.path.join(os.path.expanduser(os.environ.get("CIFAR_DIR", "~/datasets/cifar-10-batches-py")), "")
    files = [f"data_batch_{i}" for i in range(1, 6)] if split == "train" else ["test_batch"]
    xs, ys = [], []
    for f in files:
        d = pickle.load(open(root + f, "rb"), encoding="bytes")
        xs.append(d[b"data"]); ys.append(d[b"labels"])
    x = np.concatenate(xs).reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    mean, std = np.array([0.4914, 0.4822, 0.4465], np.float32), np.array([0.247, 0.243, 0.261], np.float32)
    x = (x - mean[None, :, None, None]) / std[None, :, None, None]
    return x, np.concatenate(ys).astype(np.int32)

def build(width):
    if TASK == "causal":
        return H._causal(width, kind)
    if TASK in ("mlm", "xy"):
        return H._other(width, kind)
    import transformers as T
    return T.FlaxViTForImageClassification(T.ViTConfig(image_size=32, patch_size=4, hidden_size=width,
                                                       num_hidden_layers=1, num_attention_heads=HEADS,
                                                       intermediate_size=4 * width, num_labels=10, **H.NOD), seed=0)

if TASK == "vit":
    B = 128
    xtr, ytr = cifar("train")
    xte, yte = cifar("test")
    def draw_batches(x, y, count, seed):
        idx = np.random.default_rng(seed).integers(0, len(x), count)
        return idx
    tr_idx = np.stack([np.random.default_rng(100 + s).integers(0, len(xtr),
                                                               STEPS * B).reshape(STEPS, B) for s in range(SEEDS)])
    xtr_d, ytr_d = jnp.asarray(xtr), jnp.asarray(ytr)
    train = {"idx": jnp.asarray(tr_idx)}
    ev_idx = np.random.default_rng(7).integers(0, len(xte), EVAL_BATCHES * B).reshape(EVAL_BATCHES, B)
    evalx = {"x": jnp.asarray(xte[ev_idx]), "y": jnp.asarray(yte[ev_idx])}
else:
    tr = np.stack([tokens("train", STEPS * B, 100 + s).reshape(STEPS, B, S + 1) for s in range(SEEDS)])
    ev = tokens("val", EVAL_BATCHES * B, 7).reshape(EVAL_BATCHES, B, S + 1)
    if TASK == "mlm":                                 # mask 15% of the characters with the last id, predict them
        mtr = np.random.default_rng(5).random(tr.shape) < 0.15
        mev = np.random.default_rng(6).random(ev.shape) < 0.15
        train = {"x": jnp.asarray(np.where(mtr, V - 1, tr)[..., :S]), "y": jnp.asarray(tr[..., :S]),
                 "m": jnp.asarray(mtr[..., :S])}
        evalx = {"x": jnp.asarray(np.where(mev, V - 1, ev)[..., :S]), "y": jnp.asarray(ev[..., :S]),
                 "m": jnp.asarray(mev[..., :S])}
    elif TASK == "xy":                                # the model called on the tokens, its logits against the next ones
        train = {"x": jnp.asarray(tr[..., :-1]), "y": jnp.asarray(tr[..., 1:])}
        evalx = {"x": jnp.asarray(ev[..., :-1]), "y": jnp.asarray(ev[..., 1:])}
    else:
        train, evalx = {"tok": jnp.asarray(tr)}, {"tok": jnp.asarray(ev)}
model = build(n)
flat0 = {"/".join(k): np.asarray(v, np.float32) for k, v in flatten_dict(model.params).items()}
base = {"/".join(k): float(np.sqrt(np.mean(np.asarray(v, np.float64) ** 2)))
        for k, v in flatten_dict(build(N0).params).items()}
r = n / N0

def setup(rule, seed):
    """Initial parameters and per-leaf learning-rate multipliers of one run."""
    p, lrx = {}, {}
    for k, v in flat0.items():
        key = jax.random.PRNGKey(seed * 100003 + zlib.crc32(k.encode()) % 99991)
        e = answer.get(f"init:{k}") if rule == "autop" else 0.0
        if e is None or not np.any(v):
            p[k] = jnp.asarray(v)
        elif abs(v.mean()) > v.std():                 # a gain (ones), scaled as a whole
            p[k] = jnp.asarray(v * r ** e)
        else:                                         # a draw at the base width's scale, times (n / n0)^e
            scale = base[k] if rule == "autop" else float(np.sqrt(np.mean(v.astype(np.float64) ** 2)))
            p[k] = jax.random.normal(key, v.shape) * scale * INIT_MULT * r ** e
        lrx[k] = r ** answer.get(f"hp:lr/{k}", 0.0) if rule == "autop" else 1.0
    return p, lrx

mask = jnp.ones((B, S), jnp.int32)
pos = jnp.broadcast_to(jnp.arange(S, dtype=jnp.int32), (B, S))

def loss_fn(p, batch):
    tree = unflatten_dict({tuple(k.split("/")): v for k, v in p.items()})
    if TASK == "causal":
        x = batch["tok"]
        logits = model.module.apply({"params": tree}, x[:, :-1], mask, pos, deterministic=True).logits
        return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), x[:, 1:, None], -1))
    if TASK == "xy":
        logits = model(batch["x"], params=tree, train=False).logits
        return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), batch["y"][..., None], -1))
    if TASK == "mlm":
        logits = model(batch["x"], params=tree, train=False).logits
        nll = -jnp.take_along_axis(jax.nn.log_softmax(logits), batch["y"][..., None], -1)[..., 0]
        return jnp.sum(nll * batch["m"]) / jnp.maximum(jnp.sum(batch["m"]), 1)
    if "idx" in batch:
        batch = {"x": xtr_d[batch["idx"]], "y": ytr_d[batch["idx"]]}
    logits = model(pixel_values=batch["x"], params=tree, train=False).logits
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), batch["y"][:, None], -1))

def make_run(lrx):
    def run(p, lr0, seed):
        def step(state, t):
            p, m, v = state
            l, g = jax.value_and_grad(loss_fn)(p, jax.tree_util.tree_map(lambda a: a[seed, t], train))
            tt = t.astype(jnp.float32) + 1.0
            sched = jnp.minimum(tt / WARM, 0.5 * (1 + jnp.cos(jnp.pi * jnp.clip((tt - WARM) / (STEPS - WARM), 0, 1))))
            m = {k: 0.9 * m[k] + 0.1 * g[k] for k in p}
            v = {k: 0.999 * v[k] + 0.001 * g[k] ** 2 for k in p}
            p = {k: p[k] - lr0 * sched * lrx[k] * (m[k] / (1 - 0.9 ** tt)) / (jnp.sqrt(v[k] / (1 - 0.999 ** tt)) + 1e-8)
                 for k in p}
            return (p, m, v), l
        zeros = {k: jnp.zeros_like(x) for k, x in p.items()}
        (p, _, _), ls = jax.lax.scan(step, (p, zeros, zeros), jnp.arange(STEPS))
        ev = jnp.mean(jax.lax.map(lambda x: loss_fn(p, x), evalx))
        return ev, jnp.mean(ls[-STEPS // 10:])
    return jax.jit(jax.vmap(run))

chunk = int(os.environ.get("CHUNK", 22 if n <= 256 else 11 if n <= 512 else 6))
rows, t0 = [], time.time()
for rule in ("library", "autop"):
    combos = [(e, s) for e in LOG2_LRS for s in range(SEEDS)]
    inits = {s: setup(rule, s) for s in range(SEEDS)}
    run = make_run(inits[0][1])
    res = {}
    for i in range(0, len(combos), chunk):
        cs = combos[i:i + chunk]
        p = {k: jnp.stack([inits[s][0][k] for _, s in cs]) for k in flat0}
        ev, tr = run(p, jnp.asarray([2.0 ** e for e, _ in cs], jnp.float32), jnp.asarray([s for _, s in cs]))
        for (e, s), a, b in zip(cs, np.asarray(ev), np.asarray(tr)):
            res[(e, s)] = (float(a) if np.isfinite(a) else None, float(b) if np.isfinite(b) else None)
    for e in LOG2_LRS:
        rows.append({"D": n, "autop": rule == "autop", "log2lr": e, "loss": [res[(e, s)][0] for s in range(SEEDS)],
                     "train": [res[(e, s)][1] for s in range(SEEDS)]})
        print(f"{kind} width {n} {rule:8s} lr 2^{e:+d} eval {rows[-1]['loss']} ({time.time() - t0:.0f}s)", flush=True)
json.dump({"kind": kind, "D": n, "steps": STEPS, "seeds": SEEDS, "B": B, "S": S, "rows": rows}, open(out, "w"))
print("DONE", flush=True)
