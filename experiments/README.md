# Experiments

Scripts behind the results in docs/RESULTS.md that need more than a solve. Each folder has its own README, and
`run_jobs.sh` runs a job list ('ID ARGS...' per line) one process per core.

- `batch_optimizers/`: nine of optax's optimizers over the batch size, AutoP's exponents against sweeps.
- `transformer_optimizers/`: learning-rate transfer over the width under twelve optax optimizers, Adam's epsilon,
  the batch size and a weight average at a fixed budget, and LoRA over its rank, on a small transformer.
- `lr_transfer/`: learning-rate transfer on a GPU for HuggingFace models and optax optimizers over the width, the
  batch size, and other sizes (sequence length, set size, heads, depth, channels, resolution).
- `graph_nodes/`: a graph network over its number of nodes, AutoP's 1/N against sum aggregation.
- `contrastive_batch/`: an InfoNCE temperature over the batch size, AutoP's tau ~ B^0 against a sweep.
- `optax_contrib/`: optax.contrib's optimizers on an MLP over the width, one instance per parameter or one for
  all (Momo, schedule-free SGD, D-Adaptation, MADGRAD, the parameter-free optimizers).
- `gpt2_fused_attention/`: HuggingFace's Flax GPT-2 as shipped (Q, K and V from one matrix, logits over the square
  root of the head dimension) on a copy task over the width, µP's table applied to that code against AutoP's answer.
