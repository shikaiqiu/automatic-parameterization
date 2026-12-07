"""python run.py ARM N LOG2LR SEED OUT.json: node classification on dense stochastic block models with N nodes,
trained full-batch with Adam for 200 steps on one graph and measured on a fresh graph of the same size (inductive),
width 64. ARM 'sum': sum aggregation with its multiplier set to one over the base graph's mean degree and every
hyperparameter fixed across N; 'autop': AutoP's answer from N0 = 64
(the message weights' initialization and Adam rate times (N/N0)^-1, their epsilon times (N/N0))."""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import jax, jax.numpy as jnp, numpy as np, optax
import gnn

if sys.argv[1] == "jobs":     # python run.py jobs > jobs.txt: the sweep, one line 'ID ARM N LOG2LR SEED' per run
    for N in (64, 128, 256, 512, 1024, 2048, 4096):
        for arm in ("sum", "autop") if N > 64 else ("sum",):     # the two rules coincide at N0 = 64
            for e in range(-15, -2):
                for seed in (0, 1):
                    print(f"gnn.{N}.{arm}.{e}.{seed} {arm} {N} {e} {seed}")
    sys.exit()
arm, N, log2lr, seed, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
n, N0, steps = 64, 64, 200
answer = json.load(open("answers/gnn_adjdata.json"))["exponents"]
r = N / N0
kw = dict(p_in=0.1 + 2.0 / np.sqrt(N), p_out=0.1, noise=2.0)    # the blocks' signal in a node's neighbourhood sum stays
#                                                                  of one size relative to its noise as N grows
gamma = 1.0 / (N0 * (0.1 + 0.5 / np.sqrt(N0)))  # one over the base graph's mean degree
X, y, A = gnn.graph(N, np.random.default_rng(seed), **kw)
X2, y2, A2 = gnn.graph(N, np.random.default_rng(10_000 + seed), **kw)
params = gnn.init(n, np.random.default_rng(100 + seed))
ex = (lambda k: answer.get(k, 0.0)) if arm == "autop" else (lambda k: 0.0)
params = {k: jnp.asarray((v * r ** ex(f"init:{k}")).astype(np.float32)) for k, v in params.items()}
tx = optax.multi_transform({k: optax.adam(2.0 ** log2lr * r ** ex(f"hp:lr/{k}"), eps=1e-8 * r ** ex(f"hp:eps/{k}"))
                            for k in params}, {k: k for k in params})


def loss(p, X, y, A):
    logp = jax.nn.log_softmax(gnn.forward(p, X, A, gamma, "adj"), -1)
    return -jnp.mean(jnp.take_along_axis(logp, y[:, None], -1)), jnp.mean(jnp.argmax(logp, -1) == y)


G1 = (jnp.asarray(X), jnp.asarray(y), jnp.asarray(A))
G2 = (jnp.asarray(X2), jnp.asarray(y2), jnp.asarray(A2))


@jax.jit
def step(p, st):
    l, g = jax.value_and_grad(lambda p: loss(p, *G1)[0])(p)
    u, st = tx.update(g, st, p)
    return optax.apply_updates(p, u), st, l


t = time.time()
st = tx.init(params)
p = params
l0 = float(loss(p, *G1)[0])
for i in range(steps):
    p, st, l = step(p, st)
    if not np.isfinite(float(l)):
        break
tr, _ = (float(v) for v in jax.jit(lambda p: loss(p, *G1))(p))
va, acc = (float(v) for v in jax.jit(lambda p: loss(p, *G2))(p))
json.dump({"arm": arm, "N": N, "log2lr": log2lr, "seed": seed, "init": l0, "train": tr, "val": va, "acc": acc,
           "seconds": time.time() - t}, open(out, "w"))
print("RESULT", arm, N, log2lr, seed, tr, va, acc)
