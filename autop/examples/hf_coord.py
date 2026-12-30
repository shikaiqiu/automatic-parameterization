"""A coordinate check of AutoP's answer on a HuggingFace Flax model as the library ships it (autop.examples.hf):
how far the attention logits move during training as the width grows, under AutoP's answer and under muP's table
applied to the code as written (every key projection at initialization n^-1/2 and learning rate n^-1, as for
logits over d, and where Q, K and V are one matrix, that matrix and the attention's output projection there), the
rest of both from AutoP's answer. The logits are read from the attention probabilities the
model returns: their logarithm, centered over the keys a query sees, is the logits centered per query.

    python -m autop.examples.hf_coord t5            # or bert, roberta, bart, opt, gptneo, ...
    python -m autop.examples.hf_coord t5 16 0       # 16 sequences per batch, the encoder's self-attention

T5 leaves its logits unscaled, so AutoP puts its key projection n^-1 below muP: under AutoP's answer the logits
move by the same amount at every large width, and under muP's table by more and more. The gap between the two
rules is no evidence by itself (they differ by one factor on the key's initialization and learning rate, which
under Adam scales the logits' change by that factor): what tells is whether a rule's change stays put as the
width grows. Every exponent is absolute in the width: a parameter's initial std is its RMS in the library's own model
at the base width times (n/n0)^e, its learning rate lr0 (n/n0)^e and its epsilon 1e-8 (n/n0)^e. Seq2seq models
learn to copy their input, which their cross-attention carries, so that is the attention read there; the others
learn to predict the sequence's first token at every position (one attention pattern that every width learns).
A batch holds two sequences of 16 tokens, fewer tokens than the smallest width: Adam's first updates are signs of
a sum over the batch's tokens, so each token's coherent part is diluted by the square root of their number, and
until the width passes that number the incoherent part leads and falls as the width grows. With 256 tokens the
check reads that fall (BART's cross-attention moves 0.0106, 0.0056 and 0.0033 after one step at widths 64, 256 and
1024 under AutoP's answer, and 0.0109, 0.0058 and 0.0040 with 32). An attention the task does not train is no test
either way: the copy task leaves an encoder-decoder's encoder self-attention to noise, whose change falls with the
width under both rules. Needs `transformers`; the solve takes minutes, the training a few more.

The base scales are the library's own initialization at the base width, which the Flax ports do not always take
from the configuration: Mistral's attention projections, the masked-LM heads of BERT, RoFormer, ELECTRA, ALBERT
and BigBird, and Whisper's decoder embeddings start at Flax's default 1/sqrt(fan-in) where PyTorch's versions use
initializer_range, and ViT and DINOv2 divide initializer_range by sqrt(fan-in). Mistral's attention so starts with
logits of order one at width 64, which AutoP's answer shrinks as n^-1/2, and its change settles later than
LLaMA's, the same model started at 0.02: after 5 steps 0.154, 0.125 and 0.100 at widths 1024, 2048 and 4096,
against LLaMA's 0.0133, 0.0138 and 0.0122 (and after one step LLaMA's 0.0051, 0.0051 and 0.0050)."""
import re
import sys
import warnings
import zlib

import jax
import jax.numpy as jnp
import numpy as np

from autop import autop
from autop.examples import hf as H

KEY = re.compile(r"(^|/)(k|key|k_proj|k_lin)/kernel$")       # a separate key projection, in any of the libraries
FUSED = re.compile(r"(^|/)(attn/c_attn|self_attention/query_key_value)/kernel$")   # Q, K and V in one matrix
FUSED_OUT = re.compile(r"(^|/)(attn/c_proj|self_attention/dense)/kernel$")         # that attention's output projection
B, S, V = 2, 16, 64           # two sequences of 16 tokens: fewer tokens per batch than the smallest width


def mup_table(answer):
    out = dict(answer)
    for k in answer:
        name = k.split(":", 1)[1].split("/", 1)[1] if k.startswith("hp:") else k.split(":", 1)[1]
        if KEY.search(name) or FUSED.search(name) or FUSED_OUT.search(name):
            out[k] = -0.5 if k.startswith("init:") else -1.0 if k.startswith("hp:lr/") else out[k]
    return out


def check(kind, widths=(64, 128, 256, 512, 1024), steps=100, seeds=2, lr0=3e-3, answer=None, log=print, which=None):
    """which: the attention map read, in the order the model returns them (an encoder-decoder's encoder
    self-attentions, then its decoder's, then the cross-attentions: 0, 1 and 2 for one block each); by default
    the first cross-attention of an encoder-decoder and the first attention of any other model."""
    from flax.traverse_util import flatten_dict, unflatten_dict
    seq2seq = kind in H.SEQ2SEQ
    if which is None:
        which = 2 if seq2seq else 0               # one block each: encoder self, decoder self, cross
    if answer is None:
        answer = autop(H.program_at_for(kind), base={"width": 16}, symbol="width").exponents
    keep = (H.V, H.S, H.H)
    H.V, H.S, H.H = V, S, 4
    try:
        build = (lambda n: H._causal(n, kind)) if kind in H.CAUSAL else (lambda n: H._other(n, kind))
        n0 = widths[0]
        base = {"/".join(k): float(np.sqrt(np.mean(np.asarray(v, np.float64) ** 2)))
                for k, v in flatten_dict(build(n0).params).items()}
        if kind in ("t5", "mt5", "longt5") and "lm_head/kernel" in base:
            base["lm_head/kernel"] *= n0 ** -0.5      # T5 scales its output by d^-1/2 only when the readout is tied

        def data(rng, n_seq):
            x = rng.integers(2, V, (n_seq, S)).astype(np.int32)
            if seq2seq:
                return x, np.concatenate([np.zeros((n_seq, 1), np.int32), x[:, :-1]], 1), x
            return x, None, np.repeat(x[:, :1], S, 1)

        def forward(model, p, x, dec, attn=False):
            tree = unflatten_dict({tuple(k.split("/")): v for k, v in p.items()})
            if seq2seq:
                out = model(input_ids=x, decoder_input_ids=dec, params=tree, train=False, output_attentions=attn)
                maps = (out.encoder_attentions + out.decoder_attentions + out.cross_attentions) if attn else None
            elif kind in H.CAUSAL:
                # applied as the module, as autop.examples.hf does (OPT's model takes no train flag)
                mask = jnp.ones(x.shape, jnp.int32)
                pos = jnp.broadcast_to(jnp.arange(x.shape[1], dtype=jnp.int32), x.shape)
                out = model.module.apply({"params": tree}, x, mask, pos, deterministic=True, output_attentions=attn)
                maps = out.attentions if attn else None
            else:
                out = model(x, params=tree, train=False, output_attentions=attn)
                maps = out.attentions if attn else None
            return out.logits, maps

        def centered(a):
            a = np.asarray(a, np.float64)
            ok = a > 0
            la = np.where(ok, np.log(np.where(ok, a, 1.0)), 0.0)
            return np.where(ok, la - la.sum(-1, keepdims=True) / ok.sum(-1, keepdims=True), 0.0), ok

        def run(n, exps, seed):
            model = build(n)
            flat = {"/".join(k): np.asarray(v, np.float32) for k, v in flatten_dict(model.params).items()}
            r = n / n0
            p = {}
            for k, v in flat.items():
                e = exps.get(f"init:{k}")
                if e is None or not np.any(v):
                    p[k] = jnp.asarray(v)
                elif abs(v.mean()) > v.std():
                    p[k] = jnp.asarray(v * r ** e)
                else:
                    key = jax.random.PRNGKey(seed * 100003 + zlib.crc32(k.encode()) % 99991)
                    p[k] = jax.random.normal(key, v.shape) * base[k] * r ** e
            lr = {k: lr0 * r ** exps.get(f"hp:lr/{k}", 0.0) for k in p}
            eps = {k: 1e-8 * r ** exps.get(f"hp:eps/{k}", 0.0) for k in p}
            xs, decs, ys = data(np.random.default_rng(1234 + seed), B * steps)
            tx, tdec, _ = data(np.random.default_rng(999), B)

            def loss_fn(p, x, dec, y):
                logp = jax.nn.log_softmax(forward(model, p, x, dec)[0])
                return -jnp.mean(jnp.take_along_axis(logp, y[..., None], -1))

            @jax.jit
            def step(p, m, v, t, x, dec, y):
                l, g = jax.value_and_grad(loss_fn)(p, x, dec, y)
                m = {k: 0.9 * m[k] + 0.1 * g[k] for k in p}
                v = {k: 0.999 * v[k] + 0.001 * g[k] ** 2 for k in p}
                return {k: p[k] - lr[k] * (m[k] / (1 - 0.9 ** t)) / (jnp.sqrt(v[k] / (1 - 0.999 ** t)) + eps[k])
                        for k in p}, m, v, l

            first = centered(forward(model, p, tx, tdec, attn=True)[1][which])

            def moved(p):
                c, ok = centered(forward(model, p, tx, tdec, attn=True)[1][which])
                return float(np.sqrt(((c - first[0]) ** 2)[ok].mean()))

            m = {k: jnp.zeros_like(x) for k, x in p.items()}
            v = {k: jnp.zeros_like(x) for k, x in p.items()}
            out, losses = {}, []
            for t in range(steps):
                sl = slice(t * B, (t + 1) * B)
                p, m, v, l = step(p, m, v, jnp.float32(t + 1), xs[sl], None if decs is None else decs[sl], ys[sl])
                losses.append(float(l))
                if t + 1 in (1, 5):
                    out[t + 1] = moved(p)
            out[steps] = moved(p)
            return out, float(np.mean(losses[-10:]))

        rows = []
        for name, exps in (("muP's table", mup_table(answer)), ("AutoP", answer)):
            for n in widths:
                res = [run(n, exps, s) for s in range(seeds)]
                d = {t: sum(r[0][t] for r in res) / seeds for t in res[0][0]}
                loss = sum(r[1] for r in res) / seeds
                rows.append((name, n, d, loss))
                log(f"{name:12s} width {n:5d}  logits moved after "
                    + "  ".join(f"{t:3d} steps {x:7.4f}" for t, x in sorted(d.items())) + f"   loss {loss:.3f}")
        return rows
    finally:
        H.V, H.S, H.H = keep


if __name__ == "__main__":
    # python -m autop.examples.hf_coord KIND [sequences per batch] [attention map]: the T5 figure's protocol is
    # 16 sequences and map 0 (the encoder's self-attention)
    warnings.filterwarnings("ignore")
    if len(sys.argv) > 2:
        B = int(sys.argv[2])
    check(sys.argv[1] if len(sys.argv) > 1 else "t5", which=int(sys.argv[3]) if len(sys.argv) > 3 else None)
