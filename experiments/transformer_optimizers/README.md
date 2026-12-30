# A small transformer under optax's optimizers

`tfm.py` is a two-block pre-LN transformer in plain JAX (four heads at a fixed count, an untied readout) trained on
character-level text with each optimizer as optax ships it. `program_at_for(opt)` is the training program AutoP reads
(the model at a width, a few steps of the optimizer, one optax instance per parameter so that each parameter has its
own learning rate and other hyperparameters as inputs), and `run(...)` trains the same model under standard practice
(`sp`: matrices at 1/fan_in, embeddings at N(0, 1), one learning rate) or under AutoP's answer from width 64. The
other programs reuse it: `tfm_batch.py` over the batch size at a fixed number of examples, `tfm_ema.py` with a
weight average, and `tfm_lora.py` with LoRA adapters on a frozen base over their rank. The results are in
docs/RESULTS.md (Learning-rate transfer, Optimizers over the batch size, LoRA over its rank).

The text is read from `$OPEN_DATA` (default `~/data/open`): `train.bin` and `val.bin`, one uint8 character code
(below 128) per byte. Run everything from this folder with the repository root on `PYTHONPATH`. A solve takes
minutes to hours (Muon and ADOPT the longest), a training run minutes on one core, and `../run_jobs.sh` runs a job
list in parallel, one core per run.

Learning-rate transfer over the width (12 optimizers, widths 64 to 1024, 1000 steps, two seeds):

    for o in adam sgdm lion adafactor lamb rmsprop adagrad ademamix adopt sfadamw prodigy muon; do
        python solve.py width answers/$o.json $o; done
    O=adam,sgdm,lion,adafactor,lamb,rmsprop,adagrad,ademamix,adopt,sfadamw,prodigy,muon
    python gen_jobs.py sp 1000 64,128,256,512,1024 $O > jobs_sp.txt
    python gen_jobs.py autop 1000 128,256,512,1024 $O > jobs_autop.txt
    bash ../run_jobs.sh sweep.py jobs_sp.txt; bash ../run_jobs.sh sweep.py jobs_autop.txt
    python collect.py res runs.json && python summarize.py runs.json      # best rate per width, transferred loss
    python fig_opt_grid.py runs_summary.json opt_grid.pdf $O

Matrix optimizers on the hidden matrices, with Adam on the rest (`matrix_opts.py`: Shampoo, SOAP, NorMuon, and
Hyperball around Adam or Muon with the radius of each matrix as a hyperparameter), solve under the names `shampoo`,
`soap`, `normuon`. For Hyperball (`adamh`, `muonh`) no exponents satisfy maximal balance exactly, and
`hyperball_rule.py` writes and verifies the rule. Their sweeps run on a GPU with `../lr_transfer/opt_width.py`.

The parameter-free optimizers over the width: DoWG (`dowg`: its learning rate a multiplier, its initial squared
distance per parameter), DoG (`dog`: its relative initial step per parameter) and Prodigy with its epsilon per
parameter (`prodigy_e`: its initial estimate d0 and epsilon per parameter), and sweeps of DoWG's and Prodigy's
initial estimates, one value for every parameter and width against AutoP's per-layer scaling from width 64. Each line
of the job list is `ID OPT N ARM HP LOG2V SEED LOG2LR STEPS` (`hp.prodigy_e.d0.512.fixed.-12.0 prodigy_e 512 fixed d0
-12 0 0 1000`: Prodigy at width 512, one d0 of 2^-12 for every parameter, seed 0, the learning rate multiplier at 1,
1000 steps):

    python solve.py width answers/dowg.json dowg; python solve.py width answers/prodigy_e.json prodigy_e
    W=64,128,256,512
    python gen_jobs_b.py hp dowg d2 -40:8:6 0 0 1000 $W > jobs_hp.txt
    python gen_jobs_b.py hp dowg d2 -40,-34,-16,2 1,2 0 1000 $W >> jobs_hp.txt
    python gen_jobs_b.py hp prodigy_e d0 -24:0:4 0,1 0 1000 $W >> jobs_hp.txt
    bash ../run_jobs.sh sweep_hp.py jobs_hp.txt
    python collect_hp.py hp_spec.json && python fig_sweep.py hp_spec.json hp_sweeps.pdf

AdamW's weight decay as a hyperparameter of every parameter, over the width and over the batch size (AutoP's
answers in docs/RESULTS.md), and a sweep of one decay at every width against AutoP's per-layer decay (`DECAY=1`
decays the learning rate linearly to zero):

    python solve.py width answers/adamw.json adamw; python solve.py batch answers/batch_adamw.json adamw
    python gen_jobs_b.py wd adamw -7 1000 64,128,256 > jobs_wd.txt
    bash ../run_jobs.sh sweep_wd.py jobs_wd.txt

Adam's epsilon, one value at every width against AutoP's per-layer epsilon:

    python gen_jobs_b.py eps adam -7 1000 64,128,256,512,1024 > jobs_eps.txt
    bash ../run_jobs.sh sweep_eps.py jobs_eps.txt
    python collect_b.py eps res spec_eps.json && python fig_eps.py spec_eps.json eps.pdf

The batch size at a fixed budget of 16000 sequences, and a weight average's rate:

    python solve.py batch answers/batch_adam.json adam
    python gen_jobs_b.py batch adam 128 16000 8,16,32,64,128 > jobs_batch.txt
    bash ../run_jobs.sh sweep_batch.py jobs_batch.txt
    python collect_b.py batch res spec_batch.json adam && python fig_sweep.py spec_batch.json batch_adam.pdf
    python solve.py ema answers/ema.json
    python gen_jobs_b.py ema 128 16000 -9 8,16,32,64,128 > jobs_ema.txt
    bash ../run_jobs.sh sweep_ema.py jobs_ema.txt
    python collect_b.py ema res spec_ema.json && python fig_sweep.py spec_ema.json ema.pdf

LoRA over its rank: a width-256 base pretrained on the text, finetuned on Python's standard library source, and
a coordinate check of the adapters' output against the rank (`lora_coord2.py OPT WIDTH STEPS`):

    python solve.py lora answers/lora.json adam
    python pretrain.py 256 -10 3000 base.npz
    python gen_jobs_b.py lora 500 2,8,32,128 > jobs_lora.txt
    bash ../run_jobs.sh sweep_lora.py jobs_lora.txt
    python collect_b.py lora res spec_lora.json && python fig_sweep.py spec_lora.json lora.pdf
    python lora_coord2.py adam 512 20
