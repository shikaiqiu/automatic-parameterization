"""A longer run of a deeper HuggingFace Flax model on BPE tokens: learning-rate sweep over the width with the library's
initialization and one learning rate (rule "library") against AutoP's answer scaled from the base width (rule "autop").

    python hf_long.py solve KIND LAYERS OUTDIR                  AutoP's answer for KIND with LAYERS blocks over the
                                                                width -> OUTDIR/KIND_LAYERS.json
    python hf_long.py train KIND LAYERS WIDTH OUTDIR OUT.json [steps] [seeds] [lo:hi of log2 lr]

KIND is gpt2 or llama. The data are GPT-2 tokens in the files $FINEWEB/fineweb_{train_000001,val_000000}.bin (a
header of 256 int32 and then uint16 tokens). Training uses Adam with a warmup over 5% of the steps and a cosine decay,
batches of B sequences of S tokens, and no dropout. Both rules start from the library's own initialization at the base
width, so "library" is the model as it ships at every width. Environment: ANCHOR (the base width, 128), B (32),
S (128), HEADS (4), CHUNK (runs per vmap call, 2: a run holds about 6 GB of logits over the vocabulary), RULES (the
rules to run, "library,autop": one rule per job splits a width over two GPUs), INIT_MULT (one factor on every drawn
weight under both rules, 1: tuned at the base width with the learning rate, as in hf_width.py).
"""
import json, os, sys, time, warnings, zlib
warnings.filterwarnings("ignore")
import numpy as np
import jax, jax.numpy as jnp
from flax.traverse_util import flatten_dict, unflatten_dict
from autop.examples import hf as H

VOCAB = 50257
cmd, kind, LAYERS = sys.argv[1], sys.argv[2], int(sys.argv[3])


def build(width, vocab, positions, heads):
    """The model as the library ships it, with LAYERS blocks and untied embeddings as in the one-block experiments."""
    import transformers as T
    if kind == "llama":
        return T.FlaxLlamaForCausalLM(T.LlamaConfig(vocab_size=vocab, hidden_size=width, intermediate_size=4 * width,
                                                    num_hidden_layers=LAYERS, num_attention_heads=heads,
                                                    num_key_value_heads=heads, max_position_embeddings=4096,
                                                    tie_word_embeddings=False), seed=0)
    return T.FlaxGPT2LMHeadModel(T.GPT2Config(vocab_size=vocab, n_positions=positions, n_embd=width, n_layer=LAYERS,
                                              n_head=heads, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0,
                                              attn_pdrop=0.0), seed=0)


if cmd == "solve":
    from autop import autop
    H._causal = lambda n, k: build(n, H.V, H.S, H.H)        # the suite's small program, with LAYERS blocks
    t0 = time.time()
    res = autop(H.program_at_for(kind), base={"width": 16}, symbol="width", log=lambda m: print(m, flush=True))
    json.dump({"kind": kind, "layers": LAYERS, "meets": bool(res.meets), "seconds": time.time() - t0,
               "exponents": {k: float(v) for k, v in res.exponents.items()}},
              open(f"{sys.argv[4]}/{kind}_{LAYERS}.json", "w"), indent=1)
    print(f"DONE {kind} {LAYERS} blocks meets={res.meets} in {time.time() - t0:.0f}s", flush=True)
    sys.exit()

n, ans_dir, out = int(sys.argv[4]), sys.argv[5], sys.argv[6]
STEPS = int(sys.argv[7]) if len(sys.argv) > 7 else 8000
SEEDS = int(sys.argv[8]) if len(sys.argv) > 8 else 1
lo, hi = (int(x) for x in sys.argv[9].split(":")) if len(sys.argv) > 9 else (-14, -6)
LOG2_LRS = list(range(lo, hi + 1))
N0, B, S, HEADS = (int(os.environ.get(k, v)) for k, v in (("ANCHOR", 128), ("B", 32), ("S", 128), ("HEADS", 4)))
WARM, EVAL_BATCHES = max(1, STEPS // 20), 16
INIT_MULT = float(os.environ.get("INIT_MULT", 1.0))
ROOT = os.path.expanduser(os.environ.get("FINEWEB", "~/data/fineweb"))
answer = json.load(open(f"{ans_dir}/{kind}_{LAYERS}.json"))["exponents"]


def tokens(name):
    return np.memmap(os.path.join(ROOT, name), dtype=np.uint16, mode="r", offset=1024)


train_tok, val_tok = jnp.asarray(np.asarray(tokens("fineweb_train_000001.bin"))), tokens("fineweb_val_000000.bin")
starts = jnp.asarray(np.stack([np.random.default_rng(100 + s).integers(0, train_tok.shape[0] - S - 2, (STEPS, B))
                               for s in range(SEEDS)]))
ev = np.random.default_rng(7).integers(0, len(val_tok) - S - 2, EVAL_BATCHES * B)
evalx = jnp.asarray(np.asarray(val_tok[ev[:, None] + np.arange(S + 1)[None]]).astype(np.int32).reshape(EVAL_BATCHES, B,
                                                                                                       S + 1))
model = build(n, VOCAB, S, HEADS)
flat0 = {"/".join(k): np.asarray(v, np.float32) for k, v in flatten_dict(model.params).items()}
base = {"/".join(k): float(np.sqrt(np.mean(np.asarray(v, np.float64) ** 2)))
        for k, v in flatten_dict(build(N0, VOCAB, S, HEADS).params).items()}
r = n / N0
assert all(f"hp:lr/{k}" in answer for k in flat0), sorted(k for k in flat0 if f"hp:lr/{k}" not in answer)[:5]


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
offs = jnp.arange(S + 1)


def loss_fn(p, x):
    tree = unflatten_dict({tuple(k.split("/")): v for k, v in p.items()})
    logits = model.module.apply({"params": tree}, x[:, :-1], mask, pos, deterministic=True).logits
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), x[:, 1:, None], -1))


def make_run(lrx):
    def run(p, lr0, seed):
        def step(state, t):
            p, m, v = state
            x = train_tok[starts[seed, t][:, None] + offs[None]].astype(jnp.int32)
            l, g = jax.value_and_grad(loss_fn)(p, x)
            tt = t.astype(jnp.float32) + 1.0
            sched = jnp.minimum(tt / WARM, 0.5 * (1 + jnp.cos(jnp.pi * jnp.clip((tt - WARM) / (STEPS - WARM), 0, 1))))
            m = {k: 0.9 * m[k] + 0.1 * g[k] for k in p}
            v = {k: 0.999 * v[k] + 0.001 * g[k] ** 2 for k in p}
            p = {k: p[k] - lr0 * sched * lrx[k] * (m[k] / (1 - 0.9 ** tt)) / (jnp.sqrt(v[k] / (1 - 0.999 ** tt)) + 1e-8)
                 for k in p}
            return (p, m, v), l
        zeros = {k: jnp.zeros_like(x) for k, x in p.items()}
        (p, _, _), ls = jax.lax.scan(step, (p, zeros, zeros), jnp.arange(STEPS))
        return jnp.mean(jax.lax.map(lambda x: loss_fn(p, x), evalx)), jnp.mean(ls[-STEPS // 10:])
    return jax.jit(jax.vmap(run))


chunk = int(os.environ.get("CHUNK", 2))
rows, t0 = [], time.time()
for rule in os.environ.get("RULES", "library,autop").split(","):
    combos = [(e, s) for e in LOG2_LRS for s in range(SEEDS)]
    inits = {s: setup(rule, s) for s in range(SEEDS)}
    run = make_run(inits[0][1])
    res = {}
    for i in range(0, len(combos), chunk):
        cs = combos[i:i + chunk]
        p = {k: jnp.stack([inits[s][0][k] for _, s in cs]) for k in flat0}
        a, b = run(p, jnp.asarray([2.0 ** e for e, _ in cs], jnp.float32), jnp.asarray([s for _, s in cs]))
        for (e, s), x, y in zip(cs, np.asarray(a), np.asarray(b)):
            res[(e, s)] = (float(x) if np.isfinite(x) else None, float(y) if np.isfinite(y) else None)
            print(f"{kind} {LAYERS} blocks width {n} {rule:8s} lr 2^{e:+d} seed {s} eval {res[(e, s)][0]} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    for e in LOG2_LRS:
        rows.append({"D": n, "autop": rule == "autop", "log2lr": e, "loss": [res[(e, s)][0] for s in range(SEEDS)],
                     "train": [res[(e, s)][1] for s in range(SEEDS)]})
json.dump({"kind": kind, "layers": LAYERS, "D": n, "steps": STEPS, "seeds": SEEDS, "B": B, "S": S, "heads": HEADS,
           "anchor": N0, "init_mult": INIT_MULT, "rows": rows}, open(out, "w"))
print("DONE", flush=True)
