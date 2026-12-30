# GPT-2's fused attention over the width

`sweep.py` trains HuggingFace's Flax GPT-2 as the library ships it, one block with four heads, on a copy task: each
sequence is 8 random tokens of 64 followed by the same 8 again, and the loss is the next-token loss on the copy, which
only attention to the token 8 back predicts. Adam trains it for 120 steps on batches of 32 fresh sequences, at widths
64 to 2048 and base learning rates 2^-14 to 2^-4, two seeds each, and a run's loss is the mean over its last 25 steps.
Every parameter starts at the library's scale at width 64 and scales from there under one of two rules:

- `mup`: µP's table for this code, the fused Q, K and V projection `c_attn` as a hidden matrix (initialization n^-1/2,
  learning rate n^-1), the readout at n^-1 for both, everything else at order one.
- `autop`: AutoP's answer for the same code (`answers/gpt2.json`, which `solve.py` writes), which is µP's table
  outside the attention. Inside it, GPT-2 divides the logits by the square root of the head dimension where µP divides
  by the dimension, so q · k needs n^-1/2 more, and with Q and K computed by one matrix AutoP splits it between them:
  `c_attn` sits n^-1/4 below µP (initialization n^-3/4, learning rate n^-5/4, its bias's rate n^-1/4) and the
  attention's output projection, whose input V shrinks with it, n^1/4 above (initialization n^-1/4, learning rate
  n^-3/4).

From this folder, with the repository root on `PYTHONPATH`:

    python solve.py                    # AutoP's answer, answers/gpt2.json (minutes)
    python sweep.py jobs > jobs.txt    # 242 runs: 5 widths under each rule and the base width, 11 rates, 2 seeds
    bash ../run_jobs.sh sweep.py jobs.txt
    python figure.py res gpt2.pdf

A run takes from seconds at width 64 to about 15 minutes at 2048 on one core.

Under both rules the best base rate stays between 2^-7.9 and 2^-7.1 at every width (a parabola through the best
grid point and its neighbours, printed by `figure.py`), so the rate transfers under both at these widths. At 2^-8,
just below it, where the two seeds agree, the loss falls with the width under both, from 0.0145 at width 64 to 0.0078
at 2048 under µP's table and to 0.0089 under AutoP's answer.

They differ at small rates, where learning to attend limits the copy. At 2^-12 (right panel) the loss falls from 3.66
at width 64 to 2.28 at 2048 under µP's table and to 3.20 under AutoP's answer. At 2^-13, where AutoP's answer barely
trains (4.04 at every width from 256 on, against 4.16 at the start), the table's loss falls faster with each doubling,
by 0.09, 0.14 and 0.27 over the last three, to 3.51. Under the table the attention's learned logits grow as the square
root of the head dimension (16 to 512 here), so at a fixed rate the attention learns faster the wider the model, while
AutoP's answer keeps them at order one. At these widths that growth speeds learning up at small rates without moving
the best rate, so the experiment shows the mechanism AutoP's answer removes, not a loss it improves.
