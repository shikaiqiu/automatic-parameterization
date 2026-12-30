# Optimizers over the batch size

AutoP's learning-rate exponent over the batch size B, at a fixed number of examples, for nine of optax's optimizers
as they ship, against the best learning rate a sweep measures (docs/RESULTS.md, "Optimizers over the batch size").

- `predict.py`: AutoP on each optimizer's program (`autop.cases.batch.optax_opt`, the suite's 3-layer MLP), writing
  `predictions.json`. The exponents run from 0 (Adagrad) through 1/2 (Adam and its kin) and 1 (Lion) to 3/2
  (NovoGrad) and 2 (SGD with optax's undamped momentum).
- `sweep.py OPT B LOG2_EXAMPLES OUT.json`: the best learning rate at one batch size and budget (a 3-layer MLP of
  width 128 on a random teacher, a half-octave grid of learning rates, three seeds). Each decay's rate follows
  AutoP's rule. One job takes from a few minutes to an hour on one CPU core, so run the grid in parallel:

      for o in adam amsgrad rmsprop sfadamw adamax adagrad lion novograd sgdm; do for b in 1 2 4 8 16 32 64; do
        for d in 15 17; do echo $o $b $d; done; done; done | xargs -P 64 -L1 sh -c \
        'python experiments/batch_optimizers/sweep.py $0 $1 $2 results/$0.$1.$2.json'

- `transfer.py OPT B OUT.json`: the same network as a learning-rate transfer experiment, on a GPU in under a minute:
  the loss against the base learning rate at one batch size under fixed hyperparameters and under AutoP's rule (the
  learning rate times B^e, each rate times B), every learning rate and seed at once under vmap, with plain SGD
  (learning rate as B) as a tenth optimizer. The paper's figure of ten optimizers over the batch size is drawn from
  these files.
- `figure.py results OUT.pdf`: the nine panels, the best learning rate (a parabola's minimum over the grid) at
  each batch size and budget beside AutoP's exponent.
- `window_max.py`: why Adamax falls short of its B^(1/2): the maximum of |g| over its window follows the
  heavy tails of single examples' gradients.
