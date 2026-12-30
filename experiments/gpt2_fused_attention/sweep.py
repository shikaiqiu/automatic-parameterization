"""python sweep.py RULE N LOG2LR SEED OUT.json: HuggingFace's Flax GPT-2 as the library ships it (one block, four heads,
Q, K and V computed by one fused matrix, logits over the square root of the head dimension), trained with Adam to copy:
each sequence is 8 random tokens of 64 followed by the same 8 again, and the loss is the next-token loss on the copy,
which only attention to the token 8 back predicts. 120 steps of batches of 32 fresh sequences (short enough that the
loss against the rate has a minimum), at width N and base learning rate 2^LOG2LR. Every parameter is drawn at the
library's scale at width 64 and scaled from there:
- 'mup': muP's table for this code, the fused matrix a hidden matrix (initialization n^-1/2, learning rate n^-1), the
  readout at n^-1 for both, everything else at order one.
- 'autop': AutoP's answer (answers/gpt2.json, from solve.py), which differs from muP's table only inside the
  attention: the fused matrix n^-1/4 below (initialization n^-3/4, rate n^-5/4, its bias's rate n^-1/4) and the output
  projection n^1/4 above (initialization n^-1/4, rate n^-3/4), since the logits are over sqrt(d) where muP divides by
  d.
Writes the mean loss on the copy over the last 25 steps (NaN where training diverged).
python sweep.py jobs > jobs.txt: the sweep, one line 'ID RULE N LOG2LR SEED' per run."""
import json
import os
import sys
import zlib

import numpy as np

WIDTHS, LRS, SEEDS = (64, 128, 256, 512, 1024, 2048), range(-14, -3), (0, 1)
N0, V, HALF, HEADS, B = 64, 64, 8, 4, 32
STEPS = 120

if sys.argv[1] == "jobs":
    for n in WIDTHS:
        for rule in ("mup", "autop") if n > N0 else ("mup",):     # the two coincide at the base width
            for e in LRS:
                for seed in SEEDS:
                    print(f"gpt2copy.{n}.{rule}.{e}.{seed} {rule} {n} {e} {seed}")
    sys.exit()

import jax
import jax.numpy as jnp
import transformers as T
from flax.traverse_util import flatten_dict, unflatten_dict

rule, n, log2lr, seed, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
here = os.path.dirname(os.path.abspath(__file__))
AUTOP = json.load(open(os.path.join(here, "answers", "gpt2.json")))["exponents"]
HIDDEN = ("attn/c_attn/kernel", "attn/c_proj/kernel", "mlp/c_fc/kernel", "mlp/c_proj/kernel")


def exponent(kind, k):
    """The rule's exponent of a leaf's initialization ('init') or learning rate ('hp:lr')."""
    if rule == "autop":
        return AUTOP.get(f"{kind}:{k}" if kind == "init" else f"hp:lr/{k}", 0.0)
    if k == "lm_head/kernel":
        return -1.0
    if k.endswith(HIDDEN):
        return -0.5 if kind == "init" else -1.0
    return 0.0


def model(width):
    return T.FlaxGPT2LMHeadModel(T.GPT2Config(vocab_size=V, n_positions=2 * HALF, n_embd=width, n_layer=1,
                                              n_head=HEADS, tie_word_embeddings=False, resid_pdrop=0.0,
                                              embd_pdrop=0.0, attn_pdrop=0.0), seed=0)


flat = lambda m: {"/".join(k): np.asarray(v, np.float32) for k, v in flatten_dict(m.params).items()}
base = {k: float(np.sqrt(np.mean(v.astype(np.float64) ** 2))) for k, v in flat(model(N0)).items()}
m = model(n)
r = n / N0
p, lrx = {}, {}
for k, v in flat(m).items():
    if not np.any(v) or abs(v.mean()) > v.std():          # zeros (biases) and gains (ones) as the library sets them
        p[k] = jnp.asarray(v)
    else:                                                  # a draw at the base width's scale, times (n/n0)^e
        key = jax.random.PRNGKey(seed * 100003 + zlib.crc32(k.encode()) % 99991)
        p[k] = jax.random.normal(key, v.shape) * base[k] * r ** exponent("init", k)
    lrx[k] = r ** exponent("hp:lr", k)
mask = jnp.ones((B, 2 * HALF - 1), jnp.int32)
pos = jnp.broadcast_to(jnp.arange(2 * HALF - 1, dtype=jnp.int32), (B, 2 * HALF - 1))


def loss_fn(p, x):
    tree = unflatten_dict({tuple(k.split("/")): v for k, v in p.items()})
    logits = m.module.apply({"params": tree}, x[:, :-1], mask, pos, deterministic=True).logits
    nll = -jnp.take_along_axis(jax.nn.log_softmax(logits), x[:, 1:, None], -1)[..., 0]
    return jnp.mean(nll[:, HALF - 1:])                     # the copy: targets HALF..2 HALF-1


@jax.jit
def step(p, mo, ve, t, x, lr0):
    loss, g = jax.value_and_grad(loss_fn)(p, x)
    mo = {k: 0.9 * mo[k] + 0.1 * g[k] for k in p}
    ve = {k: 0.999 * ve[k] + 0.001 * g[k] ** 2 for k in p}
    p = {k: p[k] - lr0 * lrx[k] * (mo[k] / (1 - 0.9 ** t)) / (jnp.sqrt(ve[k] / (1 - 0.999 ** t)) + 1e-8) for k in p}
    return p, mo, ve, loss


mo = {k: jnp.zeros_like(v) for k, v in p.items()}
ve = {k: jnp.zeros_like(v) for k, v in p.items()}
rng = np.random.default_rng(1000 + seed)
losses = []
for t in range(STEPS):
    half = rng.integers(0, V, (B, HALF)).astype(np.int32)
    p, mo, ve, loss = step(p, mo, ve, jnp.float32(t + 1), jnp.asarray(np.concatenate([half, half], 1)),
                           jnp.float32(2.0 ** log2lr))
    losses.append(float(loss))
    if not np.isfinite(losses[-1]):
        break
final = float(np.mean(losses[-25:])) if np.isfinite(losses[-1]) else float("nan")
json.dump({"rule": rule, "width": n, "log2lr": log2lr, "seed": seed, "loss": final, "curve": losses[::20]},
          open(out, "w"))
print(rule, n, log2lr, seed, final)
