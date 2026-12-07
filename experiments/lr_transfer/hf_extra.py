"""More HuggingFace Flax families for the width sweeps, each trained as a causal language model with the class the
library ships for that: BERT, RoBERTa and ELECTRA as decoders (FlaxBertForCausalLM and its siblings, whose attention
is causal with is_decoder=True), next to Bloom and XGLM, which autop.examples.hf already builds. Importing this
module adds the kinds bert_lm, roberta_lm and electra_lm to autop.examples.hf."""
from autop.examples import hf as H

XY = ("bloom", "xglm", "bert_lm", "roberta_lm", "electra_lm")      # model(x).logits against y = the next tokens
_other = H._other


def other(n, kind):
    if kind not in ("bert_lm", "roberta_lm", "electra_lm"):
        return _other(n, kind)
    import transformers as T
    cc, cm = {"bert_lm": ("BertConfig", "FlaxBertForCausalLM"),
              "roberta_lm": ("RobertaConfig", "FlaxRobertaForCausalLM"),
              "electra_lm": ("ElectraConfig", "FlaxElectraForCausalLM")}[kind]
    kw = dict(vocab_size=H.V, hidden_size=n, num_hidden_layers=1, num_attention_heads=H.H, intermediate_size=4 * n,
              max_position_embeddings=H.S + 4, tie_word_embeddings=False, is_decoder=True, **H.NOD)
    if kind == "electra_lm":
        kw["embedding_size"] = n
    return getattr(T, cm)(getattr(T, cc)(**kw), seed=0)


H._other = other
H.MODELS = H.MODELS + ("bert_lm", "roberta_lm", "electra_lm")
