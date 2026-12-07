# A contrastive temperature over the batch size

`infonce.py` trains an MLP encoder on two noisy views of a latent with the symmetric InfoNCE loss of CLIP and
SimCLR: the views' normalized embeddings, their cosines over a temperature tau as logits, and each example's
negatives the rest of its batch. Adam as optax ships it, its decays entered as rates. Over the batch size at a fixed
number of examples, how should tau change? The batch enters the loss twice, as the examples averaged and as the
negatives each softmax compares, so no hand rule for the optimizer settles it.

From this folder, with the repository root on `PYTHONPATH`:

    python solve.py                  # AutoP's answer over b = 1/B (about a minute)
    python sweep.py sweep.json       # tau from 0.02 to 0.5 at B = 16 to 256, N = 32768 pairs, three seeds

AutoP's answer meets every requirement with every range a single point: the learning rate as B^1/2, both decay
rates 1 - beta as B and epsilon as B^-1/2 (the SDE rules for Adam), and tau as B^0. The softmax over B candidates is
an average over the negatives, which converges at a fixed tau as B grows, and its log B offset carries no gradient.
Moving tau by B^(+-1/4) or B^(+-1/2) puts the softmax's input off its scale (`check()` names
`scale:exp` or `term:exp`) and Adam's epsilon off the gradient's.

The sweep scales Adam's hyperparameters from B0 = 16 by AutoP's answer and measures top-1 retrieval of the matching
view among 512 fresh pairs, a measure that does not depend on tau. Over a 16-fold range of batch sizes the whole
curve against tau stays in place: the accuracy at tau = 0.5 is 0.395 or 0.396 at every B, the best tau is between
0.05 and 0.1 at every B with no trend, and the best accuracy is 0.447 to 0.452. A rule tau ~ B^(1/2) or B^(-1/2) would
move the best tau fourfold over the range.

At B = 1024 with N = 65536 pairs, 64 steps, the high-tau side falls off earlier. In the run that found
this result, restricting each softmax to groups of 16 pairs while the optimizer still saw batches of 1024 gave the
same curve, so the shift is not the number of negatives. It appears where training leaves the many-step regime that
the b = 1/B exponents describe.

The program is small (an encoder of width 64 on synthetic latents), so the sweep tests the scaling claim, not a
recipe for large contrastive models, whose temperature is often learned.
