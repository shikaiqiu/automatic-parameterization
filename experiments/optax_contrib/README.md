# optax.contrib's optimizers over the width

`programs.py` trains a 3-layer ReLU MLP for four steps with each optimizer in `optax.contrib` that the rest of the
repository does not cover, as optax ships it: one instance per parameter through `optax.multi_transform`, each with
its own hyperparameters (`make(name)`), or one instance for every parameter with its hyperparameters shared, as such
an optimizer is usually run (`make(name, glob=True)`). The hyperparameters are every parameter's initialization scale
and the scalars in `HP`: the learning rate (a multiplier for the parameter-free optimizers) and the scalar that sets
each parameter-free optimizer's first step (DoG's relative initial distance, DoWG's initial squared distance,
D-Adaptation's and Prodigy's initial estimate, Mechanic's initial scale, COCOB's alpha), and the epsilon of those that
add one to a denominator (Prodigy, Mechanic, COCOB).

    python solve.py answers_per.json dog dowg cocob dadapt_adamw prodigy mechanic madgrad momo momo_adam acprop \
        ademamix_s sfsgd
    python solve.py answers_global.json dog:global dowg:global cocob:global dadapt_adamw:global prodigy:global \
        mechanic:global momo:global

Run it from this folder with the repository root on `PYTHONPATH`. Each solve takes seconds to a minute on one core.
The answers are in docs/RESULTS.md (optax's contrib optimizers).
