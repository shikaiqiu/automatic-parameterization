# Using AutoP

The details behind the [README](../README.md): how to write a program for AutoP, how to read an answer, what a
solve costs, how AutoP works inside, and how it is validated. The statement of the principle is
[FORMULATION.md](FORMULATION.md), the rules of the calculus are [MATH.md](MATH.md), and the results are
[RESULTS.md](RESULTS.md).

- [The interface](#the-interface)
- [Running a solve](#running-a-solve)
- [Writing the program](#writing-the-program)
- [Where AutoP reads a program differently from training](#where-autop-reads-a-program-differently-from-training)
- [Reading the result](#reading-the-result)
- [How it works](#how-it-works)
- [Validation](#validation)

## The interface

```python
import jax, jax.numpy as jnp, numpy as np
from autop import autop

def program_at(sizes):
    n, keys = sizes["width"], jax.random.split(jax.random.PRNGKey(0), 5)    # a key for each leaf
    params = {"W0": jax.random.normal(keys[0], (n, 8)), "W1": jax.random.normal(keys[1], (n, n)),
              "w": jax.random.normal(keys[2], (n,))}
    data = {"x": jax.random.normal(keys[3], (4, 8)), "y": jax.random.normal(keys[4], (4,))}
    hp = {"lr": {k: np.float32(1e-2) for k in params}, "eps": {k: np.float32(1e-8) for k in params}}

    def fn(params, data, hp):                   # the whole training program
        def loss(p):
            h = jax.nn.relu(data["x"] @ p["W0"].T)
            h = jax.nn.relu(h @ p["W1"].T)
            return jnp.mean((h @ p["w"] - data["y"]) ** 2)

        def adam(state, t):
            p, m, v = state
            g = jax.grad(loss)(p)
            m = {k: 0.9 * m[k] + 0.1 * g[k] for k in p}
            v = {k: 0.999 * v[k] + 0.001 * g[k] ** 2 for k in p}
            return ({k: p[k] - hp["lr"][k] * m[k] / (jnp.sqrt(v[k]) + hp["eps"][k]) for k in p}, m, v), None

        zeros = {k: jnp.zeros_like(x) for k, x in params.items()}
        (trained, _, _), _ = jax.lax.scan(adam, (params, zeros, zeros), jnp.arange(4))
        return loss(trained)

    return fn, (params, data, hp)

result = autop(program_at, base={"width": 64}, symbol="width")
result.exponents   # {"init:W0": 0, "init:W1": -0.5, "init:w": -1, "hp:lr/W0": 0, "hp:lr/W1": -1, "hp:lr/w": -1,
                   #  "hp:eps/W0": -1, "hp:eps/W1": -1, "hp:eps/w": 0}: muP, in about five seconds
result.multipliers(16)   # at width 1024, 16 times the base: the factor on each initial value and hyperparameter
                         # of the program as written, 16 ** (exponent - written)
fn, (params, data, hp) = program_at({"width": 1024})
params, hp = result.apply(params, hp, 16)   # the program's own trees at width 1024, scaled to the answer
```

`program_at(sizes)` returns the program at one size: `fn(params, data, hp)` trains from the initial parameters and
returns a loss of the trained parameters. The hyperparameters are the initialization scale of every parameter leaf
(`init:<leaf>`) and every scalar leaf of `hp` (`hp:<path>`), and an exponent `s` means that the hyperparameter scales
as `size^s`. Every leaf of `hp` is a setting AutoP may scale, so a constant that defines the objective you mean to
optimize (a VAE's beta, which the ELBO fixes at 1) belongs in the program, outside `hp`. So does one of several loss
weights under Adam, which normalizes their common scale away while its epsilon stays below the gradient: the others are
then read against it (VICReg's three weights as hyperparameters solved to two answers apart by one shift of all three,
and with the invariance weight in the program to one). AutoP traces the program at the base size and at twice it:
`symbol` is the size of `base` that doubles (with `scaled=`, which gives the second trace's sizes itself, any name for
the size).

The answer is the long-training one: the requirements are judged at training's steady state, after many steps
(`docs/FORMULATION.md`, item 5), so over a short budget the best settings can move more slowly with the size than the
answer says.

## Running a solve

- **Cost.** A solve traces the program and then evaluates it at a few dozen settings of the exponents, so its time
  is that of one evaluation times their number. On one CPU core:

  | Program | Hyperparameters | Time |
  |:--------|:----------------|:-----|
  | The MLP above | 9 | 5 s |
  | One transformer block over its width, with a learning rate and an epsilon per leaf | 25 | 1 minute |
  | One block of HuggingFace's GPT-2 (`python -m autop.examples.hf gpt2`) | 27 | 40 s |
  | One block of HuggingFace's LLaMA | 24 | 2 minutes |
  | The 155 programs of the suite | 3 to 44 | 5 s at the median, 3.5 minutes at most |

  Three things make a solve longer:
  - *Starts that disagree.* The search walks from the corner of small initializations and small updates, then from
    the program as written, then from random points, and it stops at the first two walks that end at one value and
    meet every requirement, often the first two. It weighs the terms of the network at initialization alone below
    the others, since they give way first, so two ends that miss only those stop it too (a classifier with µP's
    readout, whose logits at initialization fall short). With a learning rate per leaf the random starts can wander
    far before two of them agree, and a learning rate per role (embeddings, attention, MLP, norms, head) takes
    about half as long.
  - *No exponents that meet every requirement.* The search then runs all 32 of its starts: one `optax.adamw` for a
    whole MLP of 8 hyperparameters takes many times as long as its per-leaf form.
  - *Free directions.* The ranges come last. Where the requirements leave the answer a direction free to first
    order (several loss weights under Adam), each direction is followed to where a requirement breaks, up to a
    dozen evaluations, which can take longer than the search (VICReg's 15 hyperparameters). The log gives each
    answer as it is put on the gauge and each direction as it ends, and a Ctrl-C ends the ranges and keeps the
    points followed.
- **Progress.** `autop(..., log=print)` reports each phase as it happens (with `log=lambda m: print(m, flush=True)`
  where the output goes to a file), and where the first search meets nothing it names what the best point found misses
  before the principle's order runs, so a program can be fixed early. A start that ends far from any answer can miss
  by thousands where the program raises a value to a high power many times over (Muon's Newton-Schulz iteration, a
  quintic five times over, where one start ended "missing 28 requirements, the worst ... by -1.58e+04"), which says
  nothing about the answer the other starts agree on.
- **Interrupting.** A first Ctrl-C ends the search at its next step with the best end found, skips the principle's
  order's search after it and ends the ranges at the points followed so far: autop() returns that answer, with a
  warning that says what the end misses or, where it meets every requirement, that no second end confirmed it. A
  Ctrl-C before the search's first start has ended raises KeyboardInterrupt, as a second Ctrl-C does at once, and in a
  script that calls autop() in a loop a first Ctrl-C ends only the solve under way. In a background job (a script
  started with `&`), whose SIGINT the shell ignores, `kill -INT` is that Ctrl-C while autop() solves, and under a time
  limit `timeout -s INT 900 python3 solve.py` ends the solve with the answer found so far, where timeout's own SIGTERM
  ends it with nothing.
- **Threads and JAX's caches.** Called from several threads, autop() and check() trace one program at a time, since a
  trace replaces jax.grad for the whole process, and Ctrl-C ends only the main thread's solve, since Python runs a
  signal's handler in the main thread. autop() and check() clear JAX's caches before they trace the program, so that
  every jaxpr they read is traced afresh, and a jitted function compiles again the next time it runs.

## Writing the program

- **One hyperparameter per parameter.** Give every parameter its own learning rate, and its own epsilon or weight
  decay, as leaves of `hp`. A hyperparameter that several parameters share (a learning rate, an epsilon, a weight
  decay or an L2 coefficient) gets one exponent, while µP gives the input layer, the hidden matrices, the biases and
  the readout different ones, so one shared rate comes back as the closest compromise, with `meets` False and a
  warning that names the shared hyperparameter, after a search that runs twice (`log` names each shared one as soon as
  the program is traced). A rate that every parameter decays by alike (an EMA teacher's one momentum) asks the same of
  each and is not named. With optax, one transformation per parameter does it:
  ```python
  path = lambda p, _: "/".join(str(getattr(k, "key", k)) for k in p)
  names = jax.tree_util.tree_map_with_path(path, params)          # each leaf's name, such as "Dense_0/kernel"
  hp = {"lr": {k: 1e-3 for k in jax.tree_util.tree_leaves(names)}}
  # inside fn(params, data, hp):
  tx = optax.multi_transform({k: optax.adam(lr) for k, lr in hp["lr"].items()}, names)
  ```
  An L2 penalty written in the loss, `hp["l2"] / 2 * sum(w ** 2)`, is read as the weight decay it couples into the
  gradient, so it wants one coefficient per parameter as well. Under Adam that decay passes Adam's normalization,
  where µP leaves the decay of each hidden layer's learned change short, so no exponents meet (as for optax's
  `add_decayed_weights` before `adam`): Adam's own weight decay (`optax.adamw`), which acts after the
  normalization, meets.
- **One draw per parameter.** Draw each parameter from a key or seed of its own, in one draw of its own shape, as
  Flax's initializers do: its draws at the two sizes then begin with the same entries, and its scale as written is
  read exactly (`written`). A leaf drawn from one generator after leaves whose shapes grow is two independent draws,
  read from their root mean squares, which move a leaf of a few entries by a quarter or more (AutoP warns where they
  can).
- **A short training loop.** Training is a scan of a few steps (`jax.lax.scan`), 4 to 8, and AutoP repeats its step
  until training reaches its steady state, where the requirements are judged. A loop of fixed length is read step by
  step, the training loop too, so a scan of 200 steps costs fifty times one of 4 and adds nothing.
- **Traced hyperparameters.** Every leaf of `hp` is traced, so library code that branches on a hyperparameter's value
  in Python fails on it: optax's `warmup_cosine_decay_schedule(0.0, hp["lr"], warmup, T)` raises a
  TracerBoolConversionError, while `lambda c: hp["lr"] * optax.warmup_cosine_decay_schedule(0.0, 1.0, warmup, T)(c)`
  is the same schedule, and Flax's `nn.Dropout(rate=hp["drop"])` raises one at its test of a zero rate, where a
  literal rate (held at n^0 anyway) or a mask written by hand is read. A count the program computes from the size (a
  warmup's length) is read as it comes out at the two traced sizes: `max(1, int(0.1 * T))` is 1 at T = 4 and at T = 8,
  a warmup of fixed length, where `T // 4` doubles with T. A `jnp.where` whose predicate compares the step with a
  hyperparameter is read in both its cases over the whole loop: a warmup ramp `(t + 1) / warm` taken where `t < warm`,
  with `warm` a fraction of T, reads as growing to T / warm, so that with a warmup fraction below T^0 training reads
  as diverging and the search may find no start that settles, where a literal warmup length, `jnp.minimum(1.0, (t + 1)
  / warm)` and optax's schedules, which clip the count, read as bounded.
- **Sizes enter through shapes.** A size that changes the program's structure must enter through shapes or a scan's
  length, not a Python loop or `jax.lax.associative_scan` (whose tree deepens with the axis it scans).
- **Numerical safeguards.** A numerical safeguard is taken in its limit: a literal or constant of magnitude at most
  1e-3 (an epsilon, a floor) or above 1e6 (a mask's sentinel), and a branch that only an exact zero selects. A literal
  of order one pins what it meets, so a rate or threshold that should follow the size belongs in `hp`.
- **Constants computed at trace time.** A constant the program computes when it is traced (positions 0..n-1, a mask, a
  graph's adjacency) grows as its values do between the two sizes, to the nearest quarter power. A table drawn at
  random there is read from those two draws, so draw it at sizes where one draw's statistics have settled, or pass it
  in the data (a graph of 32 nodes whose mean degree happens to grow by 2^1.3 on doubling reads as N^1.25 neighbours).
  So is one computed from the size: RoPE's table over a head dimension that grows with the width reads short by n^-1/2
  at head dimensions 8 and 16, and meets µP from 16 and 32 on, so trace a head dimension of 16 or more, or keep it
  fixed. A parameter that starts as such a table, S4D's and Mamba's A_log = log(1..N), gets an initialization exponent
  read the same way (log(1..N) grows as log N, which reads as N^1/2 between N = 16 and 32, with a warning), and the
  answer's multiplier for it rescales the whole table, so read that exponent as the table's size and decide whether a
  rescaled table is what you want.
- **Library code.** Library code runs as it is: optax's optimizers, Flax modules, HuggingFace's Flax models, a fused
  QKV projection (each block of a weight the program splits is read as its own matrix). Its constants are part of the
  program: Flax's attention divides its logits by sqrt(d_head) itself, so AutoP puts the rest of µP's 1/d on the key's
  initialization and learning rate, a trade along an exact symmetry of the logits that `result.symmetries` lists.
- **Leaves initialized at zero.** A leaf initialized at zero (a bias) has no initialization scale to scale, so it gets
  no `init:` exponent, only its hyperparameters'.
- **Batch size.** For the batch size at a fixed number of examples, trace the batch halving while the number of steps
  doubles: `autop(program_at, {"B": 8, "T": 4}, "b", scaled={"B": 4, "T": 8})` gives exponents in `b = 1/B`.
  The other direction, the batch doubling while the steps halve, shrinks the training loop as the size grows, which
  AutoP refuses (a loop's steps are read as they grow).
  A decay that should follow the size enters as its rate, `optax.adam(lr, b1=1 - hp["rate1"], ...)`.
- **Inner loops of fixed length.** An inner loop of fixed length (a recurrent network's scan over its sequence) is
  read step by step, and the first reading's cost grows about 16-fold with each doubling of its length (an LSTM over
  its hidden size: 30 s at 4 steps, 8 minutes at 8, more than 15 at 16), so trace 2 steps and confirm the answer at 3
  (a GRU with clipping and AdamW, 16 hyperparameters: 81 s at 2 steps, 203 s at 3, more than 15 minutes at 4, to one
  answer).
- **Loops over a growing length.** A loop over a growing length (a stack scanned over its depth, a recurrence over the
  context) reads a carry that each step adds to in place, entry by entry: c plus an increment, or c times an
  exponential or one minus a rate plus an increment, or that factor times c plus an increment (`exp(-r) * (h + x)`). A
  coupling flow over its depth traces with alternating masks, `x * exp((1 - m) * s(m * x)) + (1 - m) * t(m * x)` as
  RealNVP writes it, and in RevNet's additive form written as a tuple of halves or with `.at[].add` (each half adds a
  function of the other in place). It is refused where a step rebuilds one carry from its halves with `concatenate` or
  `.at[].set`, swapped or in place, and where a step swaps the halves of a tuple carry or gates both.

## Where AutoP reads a program differently from training

AutoP reads the following programs otherwise than training does, or refuses them. MATH.md §10 lists each limit.

- **Centered inputs.** Every float input in the data is read as raw data are, a mean in each feature beside a part
  that varies from sample to sample. Inputs centered by construction (standardized features, synthetic Gaussian draws)
  differ where only that mean adds up: a recurrence over a sequence of centered rows averages their fluctuations
  alone, a state smaller by the square root of its memory than AutoP reads (an average over T rows, T^-1/2 against
  T^0).
- **Number of training steps.** Over the number of training steps, AutoP reads each step's gradient at the scale it
  has at initialization, as it does over every other size: T steps of SGD add up to a learned change T times one
  step's, so a learning rate comes out as 1/T, and with it every rate a loop forgets by (Adam's 1 - beta, a weight
  average's rate): the answer is the same training in continuous time, finer steps over the same trajectory, under
  which more steps buy nothing. Training that converges, whose gradients shrink as the loss falls, can take larger
  rates (sweeps of online SGD and of a diffusion model's training over T found the best learning rate near T^-0.24 and
  T^-0.5, and a weight average's rate near T^-0.8 and T^-0.6, where AutoP says T^-1). A recurrence over a context that
  grows by adding content reads alike: its decay's rate comes out as L^-1, its memory a fixed fraction of the context,
  where an RG-LRU character language model trains best with its rate as written (the best rate the same at L = 32, 128
  and 512).
- **Masked means.** A mean under a mask, `sum(m * l) / sum(m)`, reads as the plain mean where the mask is a numpy
  array the program fixes (floats, bools or integers, up to 2^16 entries), while a mask passed in the data is read
  with a fluctuation across the samples, which leads as the batch vanishes, and loses the gradient's batch noise:
  divide by the batch size there.
- **Regularizers and noise.** AutoP does not judge a regularizer's strength: it holds a dropout rate at n^0, the
  mask's uniform bits read as data are, with a mean, where a sweep puts the best keep probability before a µP readout
  near n^-0.8, and it holds noise at the scale of what the noise is added to, where a sweep puts the best strength
  near n^0.5.
  - *How a draw is read.* jax.random's centered draws (normal, a uniform symmetric about zero) are read as what they
    are, centered, and each draw as a function of its key: one array at every step of a loop where the key stays the
    same, a new one at each step where the step changes it (a key split off the carried one, fold_in(key, t)).
  - *A centered draw along a growing axis.* A centered draw along a growing axis is an origin of its own, one per
    array, which a learned change meets as data where it depends on it, a step whose change it holds having read the
    draw (an input drawn once, noise from one key at every step, a draw read at the first step and again after
    training, random features of one draw), and where a sum over that axis meets it with a change that does not (noise
    new at each step, the loss or a metric evaluated with noise from a key no gradient reads) the product is no term:
    an MLP with Gaussian noise on a hidden layer solves to µP, whose learning rates training confirms, with the noise
    at n^0, written as h + sigma xi, as Gaussian dropout h + sigma h xi, clipped, or as a random sign, whether the
    step takes its gradient with jax.grad or jax.vjp.
  - *A training loop written in Python.* Write the training loop as a lax.scan: in a Python loop of jitted steps each
    update stays the gradient's terms, which the rule cannot tell from the gradient being computed, so the next step's
    change meets that step's noise as data (MATH.md section 10).
  - *Where the noise is held.* The noise is held where its term reaches the next nonlinear instruction, so noise added
    just before the readout is held at the loss's scale, n^1/2 under µP.
  - *One strength per place.* Give each place where noise is added a strength of its own: one strength for noise after
    both hidden layers of an MLP cannot be n^0 on the first and n^1/2 on the second, so the answer moves the second
    layer off µP to hold both (its initialization at n^-1 and the readout's at n^-1/2, meeting every requirement), and
    that answer trained worse than µP with the noise at n^0 (by 30% at width 1024 in a sweep of online training),
    while µP's learning rates with each width's best strength placed it near n^1/2 where training overfit.
  - *A draw along fixed axes.* A draw along fixed axes alone (a batch of inputs drawn in the training loop) is data,
    but a new one at each step of a loop whose length grows is each step's own centered Gaussian: over the batch size,
    DP-SGD's noise added to each step's gradient comes out with the SDE rules and its multiplier at B^1/2 under SGD,
    SGD with momentum and Adam, as training confirms.
  - *Noise in the data, on a vector and on a matrix.* Noise passed in the data is read as data, with a mean, and noise
    added to a parameter along one growing axis (a vector's, Langevin dynamics) joins its learned change, while a
    random matrix added to a matrix parameter (weight noise, the full-rank perturbations of SPSA and evolution
    strategies) is refused, as a sum of two initial matrices at one scale is, and a rank-one perturbation u v^T is
    read (FORMULATION.md, Q15).
- **Shrinking axes.** A size that shrinks an axis (the batch over the batch size, the head dimension over the number
  of heads at a fixed width) is read where the axis is short, where a sum along it is led by its fluctuation. Over the
  batch size that is the gradient's noise, which leads a small batch (the SDE rules). Over the number of heads that
  regime needs a head shorter than one entry, which no head reaches, and training keeps the learned query against its
  key coherent along the head, so the query and key learning rates read H^0 where training wants about H^1/2 (a sweep
  over the heads). Read heads with the head dimension as the size instead (MATH.md §10).
- **Two axes growing together.** Where two axes grow together (a batch that grows with the width), a matrix of both is
  read with no parity, and its entrywise products pair by pair, so some spellings of one activation read apart: the
  form checker's MLP over a batch of n samples solves a squared ReLU written `where(z > 0, z * z, 0)` to an initial
  readout of n^-1/2 where `jax.nn.relu(z) ** 2` solves to µP (MATH.md §10). Keep one of the two axes fixed, or write
  the activation with the library's function.
- **A growing number of classes.** Cross-entropy over a growing number of classes (the class count as the size) is
  refused, as `one_hot(y, K)` times the log-probabilities, as `take_along_axis` or as optax's loss: one scale per
  entry cannot tell the gradient's spikes of order one from its background of 1/K. A smoothed target is read (MATH.md
  §10), and an exponent bounds an order but not a sign, so label smoothing's alpha in (1 - alpha) y + alpha / K is
  bounded only through what its terms reach (Adam's epsilon), with nothing to keep 1 - alpha above zero.
  `jax.lax.top_k` with a fixed k over a growing axis is refused for the same reason, whatever reads it (a TopK sparse
  autoencoder's mask written with it in any spelling, top-k routing over a growing number of experts, top-k sampling),
  while soft routing (every expert weighted by its probability) is read, and a threshold the program finds by a loop
  of its own (a bisection for the k-th largest) is read as dense (MATH.md §10).
- **Sums of weights.** A weight written as a sum of weights at one scale (a static hypernetwork's W = sum_k a_k W_k, a
  generator matrix per code entry) is refused: a record holds one initial matrix, and two at one scale leave none to
  hold (MATH.md §10).
- **Localized bases.** A basis localized on a grid that grows with the size is not read as localized. A KAN's
  B-splines, whose knot intervals (x >= t_g) & (x < t_(g+1)) hold at one knot in G, are refused when written with `&`
  (efficient-kan's and pykan's spellings), as sliding-window attention's band is (an efficient-kan KAN solved to a
  learning rate of G^-4 with meets=True where training wants about G^-1.2); written as a product of float indicators,
  nested `where`s or a difference of two steps, or with another mask between its two comparisons, the interval is read
  as dense, as such a band is. Radial basis functions whose width follows the grid's spacing, and hats relu(1 - |x G -
  g|), are read as dense, so their exponents can be wrong: give the basis's width a hyperparameter of its own, and
  check such an answer with a sweep (MATH.md §10).
- **Sparse codes.** A sparse code is read as dense: ReLU latents under an L1 penalty (a sparse autoencoder over its
  dictionary size) are read as every latent active at a fraction of order one, so an answer keeps that fraction where
  training keeps the number of active latents. An SAE over its dictionary size solved to an encoder at n^-1 with
  meets=True, and at that answer the latents active per input grew from 47 to about 280 at n = 1024, its
  reconstruction 3 to 100 times worse at a matched sparsity than the program as written, which held the active count
  and its best learning rate at every size. A VAE's latent code is read alike, every latent active: over its latent
  size k a VAE solved to its first decoder layer's initialization and learning rate at 1/k with beta at 1/k, and those
  learning rates with beta held at 1 left no latent active in training. Check a sparse code's answer with a sweep that
  tracks the active count.
- **Sizes of the task.** The answer is the large-size one. Where the task has a size of its own (the rank of the
  change a LoRA learns, the number of latents a code uses), the best settings can move otherwise below it: over its
  rank, LoRA's best learning rate for B grew about as r^0.7 to r^1 below the rank of the target's change and held at
  AutoP's r^0 above it.

## Reading the result

`print(result)` gives the answer as a table of powers of the size `n`: a row for each parameter, a column for its
initialization scale and for each hyperparameter the program gives every parameter (`hp:lr/W1` is row `W1`, column
`lr`), and the other hyperparameters under the table by name. `1` means no scaling, `-` that the parameter has no
such hyperparameter, and a `*` marks an exponent that is not unique, with its range below the table. The exact
symmetries, the other answers and the first violations follow.

- `exponents`: the answer. Where `meets` is False no exponents meet every requirement, and `exponents` is the best
  point the search found in the principle's order (the network at initialization gives way first), with `violations`
  naming what falls short. A search can stop short of the order's best point: over the batch size optax.yogi's answer
  misses two terms by 2.75 in all, where Adam's SDE rules miss one by 1, so `check` a rule you expect. Where it
  misses more than terms of the network at initialization (which µP's output at initialization is, and which the
  principle's order lets fall short by design), a warning names requirements that no exponents near the answer meet
  together, where it finds such a set, and where the program wrote each: one that no hyperparameter moves, or two
  that ask opposite moves of one combination of hyperparameters (a coupling flow's scale, which must reach its tanh's
  scale and also decay over the depth, or one learning rate shared by layers that want different ones). A multiplier
  where one of them is computed, or a shared hyperparameter split in two, lets them hold. Where the search's point
  has a term above its scale, the log says what the principle's order found against it, and so why the point it
  returns was kept.
- `violations`: `[(requirement, deficit)]`. The deficit is the exponent of the size by which the requirement is
  missed (-0.5: by a factor size^1/2). `print` gives the factor the requirement is off by, `n^-1/2` for a term too
  small by n^1/2 and `n` for a term above its instruction's scale by n. A requirement's label says what is missed:

  | Label | What is missed |
  |:------|:---------------|
  | `term:<instruction>:<origins>` | a term of a nonlinear instruction's input is too small next to the input |
  | `scale:<instruction>:<origins>` | a term is too large for an instruction with a scale of its own (a softmax's or a tanh's input above order one) |
  | `term:decay:...` | a decay forgets too slowly over its loop: its rate times the loop's length falls short of order one |
  | `scale:decay:...` | a decay forgets too fast |
  | `diverged` | the calculus reads nothing at the answer: a loop's carry keeps growing, or it cannot read the exponents at those values (a product or quotient of two exponents; the reason follows) |
  | `refused` | the calculus refuses an instruction at those exponents (the reason follows) |
  | `unsettled` | carries find no fixed point, or training never settles (the detail names the carry by its path in the loop's arguments where the program wrote the loop, and says if it starts at zero, a moment or an accumulator) |

  The last three are listed with the decays' requirements, which hold even there. Adam's betas held fixed over the
  batch size read `scale:decay` for both rates, off by b^1: each 1 - beta should scale as B.

  The decays come first and the terms above their instruction's scale next, since a miss of either moves what is
  computed after it. The short terms follow, those of the network at initialization alone last, each worst first.
  An epsilon or a clipping threshold that falls short is a short term, since what it is compared with may be what
  grew.

  Where the answer misses and the search walked around points the calculus refuses (a full-rank random perturbation
  of a matrix parameter, refused only where its scale ties the weight's), a warning names the refusal, which may be
  what keeps the answer from meeting (a user's zeroth-order training came back unsettled at non-round exponents).

  A term is named by its origins, each with its degree where it is not one (`tanh#3^2`, and `^*` for several
  degrees merged into one term):

  | Origin | Meaning |
  |:-------|:--------|
  | `init:W` | W's initial value |
  | `dW:W`, `dW:W@k` | W's learned change, and the part of it that objective k drives |
  | `grad:k` | objective k's gradient, the objectives numbered from 0 in the order the loss's summands come |
  | `const^hp:eps` | a hyperparameter added on its own |
  | `tanh#3` | an earlier instruction's output, numbered in the order the program computes it (`sources` says where the program wrote it) |
  | `rest` | the data alone |
  | `W#blk0` | a block of a weight the program cuts into pieces (a fused Q, K and V projection, RoPE's two halves), each read as a matrix of its own |
  | `W~1`, `dW:W~1` | a second carry of a training loop that starts from W's value without being W (an EMA teacher's copy, Lookahead's slow weights), and its own learned change |
- `leading`: under each short term's label, the term that leads its instruction's input where it falls shortest,
  printed beside it: `term:integer_pow:rest` off by `n^-1` next to `dW:W2,tanh#0` at a squared error says the targets fall
  short of the readout's learned change (`dW:W2` times the hidden output `tanh#0`), which grew with the size, so the
  readout's learning rate should fall with it. Where several terms lead the input together it names the first by name
  (a learned change `dW` before an initial value `init` and the data `rest`), whatever order the program wrote them
  in, so the short term may as well be what to raise. A term short of an instruction's own scale (a tanh's input
  below order one) names none.
- `sources`: where the program wrote each instruction that the violations name, `{"tanh#3": "model.py:25 (mlp)"}`,
  which the printed result and check list on lines of their own (`tanh#3 is at model.py:25 (mlp)`),
  and under each violation's own label the instructions where it fails: the innermost frame outside JAX's own files
  and the standard library (an instruction of a Flax module installed with Python is at the line of the program that
  calls the module, and one installed in a virtual environment at Flax's own line). A label names the primitive, so
  an instruction inside a library's function is named by what the function computes with, at the line that calls it:
  `term:integer_pow:...` at the line of `jax.nn.gelu(h)` is the cube in its tanh approximation.
- **Refusals.** A refusal names where the program wrote the instruction that refuses, the line that calls a library's
  function (`jnp.where`, `jax.nn.relu`) for an instruction inside one, and the call around it where that is another
  line: `... (at model.py:21 (mlp), called at train.py:40 (step))`.
- `intervals`: each exponent's range where the principle admits more than one answer (`lo == hi`: unique), and
  `answers` the distinct answers the search found. A range is the answer set seen along one exponent, so exponents
  that move together each show one though neither is free alone (DoG's learning rate and initial distance, whose
  product is all that matters while the distance exceeds how far the weights move): `check` tells a joint move from
  a single one. `print(result)` shows how each answer differs from the first, so a direction the answers share
  shows whole: VICReg's two answers under Adam, `answer 2 - answer 1: hp:lam -2, hp:mu -2, hp:nu -2`.
- `symmetries`: directions along which the program is exactly the same program, which the gauge fixes by putting each
  parameter's first output at order one (as it also fixes a direction that a comparison breaks only where every
  requirement holds, as global-norm clipping does), printed one per line. The answer plus any multiple of one is the
  same answer, so the answer with a hyperparameter kept as written (a temperature the gauge put at n^1/2) is the
  answer moved along a symmetry that moves that hyperparameter, as far as brings it back to its written exponent.
- `warnings`: what autop() warned while it solved (a conflict, a shared hyperparameter, ranges cut by a Ctrl-C, a
  scale read from two independent draws), each once, also printed at the end of `print(result)`.
- `unused`: inputs the program never reads or that change nothing (a hyperparameter read from an enclosing scope
  instead of `fn`'s argument is a constant to AutoP, and unused), and `written`: the exponents of the program as
  written, so that `(size ratio)^(exponent - written)` is the multiplier that turns the program into the answer
  (`result.multipliers(ratio)`, and `result.apply(params, hp, ratio)` applies it to the program's own trees at that
  size, leaving a leaf with no exponent, one initialized at zero, as it is, and a table saved from an earlier solve
  applies alike: `Result(exponents=table, written=written).apply(params, hp, ratio)`). `written` is how each leaf's
  root mean square grows between the two traces, exact where it lands on a quarter (a normalized or orthogonal draw,
  a table of exact scale) and a table's own growth where the leaf runs smoothly along an axis (positions, a linspace,
  log(1..N), with a warning where it grows). A draw's root mean square moves with its values, so a draw that begins
  with the same entries at the two sizes (drawn from a key or seed of its own, in one draw of its own shape) is read
  exactly from the factor between them, and independent draws of a few entries from their root mean squares, which
  move by a quarter or more (a mixture's 8 and 16 mean biases drawn N(0, 1) from one generator in turn read K^+1/4),
  with a warning. A weight the program cuts into blocks (a fused projection) is read as the program wrote it.
- `check(program_at, base, symbol, exponents)` (`from autop import check`) tests given exponents and names the
  requirements they miss, in the order `violations` gives them (`print(check(...))` lists the first twelve with where
  each fails). A table that differs from the answer only along `symmetries` meets it, so `check` tells whether a hand
  rule is the answer. A hyperparameter left out of the table keeps its exponent as written, and `as_written` lists
  those. It takes the sizes as `autop` does,
  `check(program_at, {"B": 8, "T": 4}, "b", exponents, scaled={"B": 4, "T": 8})` over the batch size.

## How it works

1. **Trace** (`trace.py`): the program at two sizes, zipped instruction by instruction, gives every axis an
   exponent of the size. Each objective's gradient is marked as it is traced, and a weight the program cuts
   into blocks is traced again as its blocks (`unfuse.py`).
2. **Calculus** (`calculus/`): every value becomes a record of its scale, the scale of its mean and its
   dependences on the program's independent Gaussians (the initial weights and the data), sized by Tensor
   Programs' rules: a sum over a growing axis is coherent where its summand's mean leads and grows as the
   square root of the axis otherwise. Each record also carries its terms, and each nonlinear instruction
   records the terms of its input (a site). Loops step to training's steady state.
3. **Requirements** (`program.py`): at every site, each term against each other term and against the input,
   and a transcendental's input at scale 1. Each requirement is piecewise linear in the exponents.
4. **Search** (`search.py`): a trust-region walk on the requirements' linear model from several starts, each exponent
   within 4 of the program as written, the first walk from the corner of small initializations and small updates (2
   below it), the second from the program as written and the others from random points, at most 32 of them, until two
   ends meet every requirement at the best value found, the terms of the network at initialization alone weighing less
   than the others, since the principle's order lets them give way first. Of the ends equally good, the one nearest the
   program as written is the answer (an exponent that no requirement pins is where that end left it, so `intervals`
   tells whether the program's own value would do as well). Where its point has a term above its scale, it searches
   again with every term free to fall short and the order of the principle decides (`api.py`).
5. **Gauge** (`symmetry.py`, `api.py`): the exact symmetries come from a scaling analysis of the
   instructions, and the gauge fixes them by setting each parameter's first output to order one, then walks the
   answer along the directions the requirements leave free to order one where a comparison breaks a symmetry
   (global-norm clipping breaks the layers' rescalings).

Every step reads the program's instructions through one table of primitive groups (`prims.py`): layout, linear
maps, sums, products, powers, transcendentals and comparisons.

[docs/MATH.md](MATH.md) specifies every rule of the calculus, each beside the function that implements it.

## Validation

- `python -m autop.suite [names] [--verify --reject]`: 155 programs whose answers are known by hand (µP for
  MLPs and transformers under many optimizers, CompleteP, the SDE rules for Adam, AMSGrad, Adamax, ADOPT and
  schedule-free AdamW, NovoGrad's B^3/2 and optax's undamped momentum's B^2, looped stacks, SSMs, a graph network
  over its number of nodes, weight normalization, LAMB, tied embeddings, ...), solved from scratch, or with
  `--verify --reject` the known answer checked and every single move of 1/2 from it rejected.
- `python -m autop.rule_tests`: the calculus rule by rule (667 tiny programs with exponents derived by hand,
  including what it must refuse rather than answer).
- `python scripts/growth_check.py`: the calculus against numbers, small programs whose output's growth is measured
  over widths up to 65536 and set against the calculus's reading (the readings that remain approximations are listed
  in docs/MATH.md §10), and `python scripts/stein_check.py`, each elementwise instruction paired with its input at
  three scales of the input.
- `python scripts/loop_check.py`: random loops over a growing length (decays, resets, running maxima, ring buffers,
  conds), each reading set against the measured growth, and `python scripts/form_check.py`: one activation written
  in several ways (`jax.nn.relu`, `max(z, 0)`, `where(z > 0, z, 0)`, a leaky ReLU, |z|, clips, sentinels) inside one
  MLP, and cross-entropy written five ways in a classifier, each form held to the reading of the library's own (the
  forms that still read otherwise are listed in docs/MATH.md §10).
- `python -m picodo.paper_programs`: the paper's own training code at small sizes, against the rules it uses.
- `scripts/fuzz*.py`: about 3,200 random programs over the width, depth, context and batch size, each of which
  must return its hand answer or be refused by name (the exceptions, and why, are in docs/RESULTS.md).
