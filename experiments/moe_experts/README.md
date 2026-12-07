# A mixture of experts over its number of experts

`moe.py` makes the hidden layer of a small regression network a residual mixture of E expert MLPs at a fixed width,
routed softly (every expert, softmax gates) or to the top k experts of each input, optionally with the Switch
transformer's load-balancing loss. `program_at_for(...)` is the training program AutoP reads, with the number of experts
E as the size that grows (from 4 to 8).

From this folder, with the repository root on `PYTHONPATH`:

    python solve.py soft adam          # AutoP's answer, answers/soft_adam.json (seconds)
    python solve.py soft sgdm
    python solve.py soft adam aux      # with the load-balancing loss and its weight alpha
    python sweep.py jobs > jobs.txt    # 264 runs: E from 4 to 128, 12 learning rates, two seeds, SGD with momentum
    bash ../run_jobs.sh sweep.py jobs.txt
    python figure.py res moe.pdf

With soft routing each expert's output enters the mixture times its gate, about 1/E, so each expert's gradient, and the
router's, is about 1/E of what one expert alone would get. Under Adam, which normalizes each entry's update, AutoP keeps
every learning rate and initialization fixed and scales the router's and experts' epsilons as 1/E, and under SGD it
scales the router's and experts' learning rates as E. The load-balancing weight stays fixed. Top-k routing over E at a
fixed batch is refused: the k experts each input reaches out of E make sparse gradients, which a record of entry scales
cannot hold through Adam's division of two sparse moments (rule test `sparse-scatter`).
