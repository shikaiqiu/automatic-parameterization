"""AutoP on HuggingFace's Flax models as the library ships them: one block of each, trained with Adam over the width at
a fixed number of heads, its readout untied by the config, except in BART's family and Whisper, whose readout stays
tied to the token embedding and whose answer puts the readout's n^-1 on the decoder's last LayerNorm gain, as in the
suite's tied case. Every model family HuggingFace ships in Flax is here (the wrappers that pair two of them aside).
Needs `transformers`; from under a minute (gpt2, gptneo, bloom) to ten minutes (marian) each on one CPU core.

    python -m autop.examples.hf gpt2        # or any name in MODELS

Each returns one answer, and each but blenderbot_small and marian one that meets every requirement: muP outside the
attention, and inside it the parameterization that keeps the logits' learned part at order one for the way the
model's code writes them:

  logits over sqrt(head dim), separate Q, K, V (opt, gptj, llama, llama_gqa, mistral, gemma, roformer, xglm, bert,
      roberta, xlmr, robertapre, distilbert, electra, albert, bigbird, bart, mbart, pegasus, marian, blenderbot,
      blenderbot_small, whisper, vit, beit, dinov2, clip, wav2vec2): the key projection n^-1/2 below muP,
      initialization n^-1, rate n^-3/2, as muP's logits over d need n^-1/2 more on q . k;
  logits not scaled (gptneo, whose code multiplies the query by sqrt(d) against Flax's division by it, t5, mt5
      and longt5): the whole n^-1 of muP's 1/d on the key projection, initialization n^-3/2, rate n^-2;
  Q, K and V in one weight, logits over sqrt(d) (gpt2, bloom, whose code interleaves the three head by head):
      Q and K share the missing n^-1/2, so the fused projection sits n^-1/4 below muP (initialization n^-3/4,
      rate n^-5/4) and the attention's output projection, whose input V shrinks with it, n^1/4 above
      (initialization n^-1/4, rate n^-3/4). The same fused code with logits over d returns muP (suite case
      fused-qkv-inv-adam);
  convolutional networks with batch norm and max pooling (resnet, and regnet, whose grouped convolutions with a
      fixed number of groups scale as dense ones): muP with the channels as the width.

Outside the attention every answer is muP of the layer as the code writes it, up to an exact symmetry. Gemma
multiplies its embedding by sqrt(d) and normalizes before every block and the readout, so the residual stream's
scale is an exact symmetry: the gauge, which reads multipliers at one, keeps the embedding at order one and puts the
blocks' output projections n^1/2 above muP, the same training as the embedding n^-1/2 below and the projections at
muP. Wav2Vec2's positional convolution normalizes its weight over all its input and output channels at each tap
(PyTorch's weight_norm with dim=2) and the Flax port initializes the gain at order one, so as shipped the positional
embedding shrinks as n^-1/2 with the width, and AutoP puts the gain at n^1/2 (rate n^1/2), which keeps it at order
one. RegNet's Flax port calls each block's main path without its `deterministic` flag, so the main path's BatchNorms
normalize by running statistics that training never updates (mean zero, variance one) and act as fixed affine maps:
AutoP reads the closed-over zero mean as no scale, as it reads a literal zero, so the convolution's scale against the
gain is an exact symmetry and the answer is unique up to it. BART's family adds its final logits bias under
stop_gradient, and Whisper freezes its encoder's sinusoidal positions the same way, so their learning rates and
epsilons change nothing and AutoP gives them no exponent (result.unused).

BlenderbotSmall's decoder adds learned positions after the token embedding's LayerNorm, so its first attention reads
the table raw, and the table's initial value meets the initial query and key weights only in a sum of independent
products, n^-1/2 below the logits: no exponents lift it without leaving another term off its scale, so the network
at initialization gives way at that one term (suite case positions-after-norm-adam), where BART's normalization of
the positions with the tokens makes them one term. Marian has no embedding LayerNorm and normalizes after its
blocks, so its first attention reads the token embedding raw, and the embedding's initial value gives way the same
way, in the encoder and in the decoder.

GPT-J's rotary half is cut from the rest of each head (autop/unfuse.py) and its closed-over sin/cos table is read
as a table, not as random draws. LLaMA, Mistral and Gemma build their rotary table and then cut its last axis, the
sines and cosines, to the number of positions, which cuts into them when there are fewer positions than twice the
head dimension: the registry gives them 4096 positions, as real configurations have, and Mistral its window as a
number (its code negates it). llama_gqa is LLaMA with one key and value head for all query heads (grouped-query
attention) and returns LLaMA's answer. RoFormer's rotary code calls an array method this JAX lacks
(sinusoidal_pos.split): the registry swaps in the same function with jnp.split, nothing else changed.
"""
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from autop import autop
from autop.cases import mlp

V, S, B, H = 16, 4, 2, 2
MEL, FRAMES = 4, 8          # Whisper: mel bins and input frames (its stride-2 convolution leaves 4 positions)
NOD = dict(hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)


def _causal(n, kind):
    """GPT-2, GPT-Neo, OPT and GPT-J, applied as their modules with a next-token loss."""
    import transformers as T
    if kind == "gptj":
        return T.FlaxGPTJForCausalLM(T.GPTJConfig(vocab_size=V, n_positions=S, n_embd=n, n_layer=1, n_head=H,
                                                  rotary_dim=n // H // 2, tie_word_embeddings=False, resid_pdrop=0.0,
                                                  embd_pdrop=0.0, attn_pdrop=0.0), seed=0)
    if kind == "opt":
        return T.FlaxOPTForCausalLM(T.OPTConfig(vocab_size=V, max_position_embeddings=S, hidden_size=n,
                                                num_hidden_layers=1, num_attention_heads=H, ffn_dim=4 * n,
                                                word_embed_proj_dim=n, dropout=0.0, attention_dropout=0.0,
                                                tie_word_embeddings=False), seed=0)
    if kind in ("llama", "llama_gqa", "mistral", "gemma"):
        # a position table longer than twice a head (the Flax rotary code slices the table's last axis to the number
        # of positions, which a shorter table would cut), and Mistral's window as a number (its code negates it)
        cc, cm = {"llama": ("LlamaConfig", "FlaxLlamaForCausalLM"),
                  "llama_gqa": ("LlamaConfig", "FlaxLlamaForCausalLM"),
                  "mistral": ("MistralConfig", "FlaxMistralForCausalLM"),
                  "gemma": ("GemmaConfig", "FlaxGemmaForCausalLM")}[kind]
        kw = dict(vocab_size=V, hidden_size=n, intermediate_size=4 * n, num_hidden_layers=1, num_attention_heads=H,
                  num_key_value_heads=H, max_position_embeddings=4096, tie_word_embeddings=False)
        if kind == "mistral":
            kw["sliding_window"] = 4096
        if kind == "llama_gqa":
            kw["num_key_value_heads"] = 1             # grouped-query attention: one key and value head for all
        if kind == "gemma":
            kw["head_dim"] = n // H
        return getattr(T, cm)(getattr(T, cc)(**kw), seed=0)
    if kind == "gptneo":
        return T.FlaxGPTNeoForCausalLM(T.GPTNeoConfig(vocab_size=V, max_position_embeddings=S, hidden_size=n,
                                                      num_layers=1, num_heads=H, attention_types=[[["global"], 1]],
                                                      intermediate_size=4 * n, tie_word_embeddings=False,
                                                      resid_dropout=0.0, embed_dropout=0.0,
                                                      attention_dropout=0.0), seed=0)
    return T.FlaxGPT2LMHeadModel(T.GPT2Config(vocab_size=V, n_positions=S, n_embd=n, n_layer=1, n_head=H,
                                              tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0,
                                              attn_pdrop=0.0), seed=0)


def _roformer_split():
    """RoFormer's rotary code calls sinusoidal_pos.split(2, axis=-1), an array method this JAX's arrays lack: the
    same function with jnp.split, nothing else changed."""
    from transformers.models.roformer import modeling_flax_roformer as M

    def apply_rotary_position_embeddings(sinusoidal_pos, query_layer, key_layer, value_layer=None):
        sin, cos = jnp.split(sinusoidal_pos, 2, axis=-1)
        sin_pos = jnp.stack([sin, sin], axis=-1).reshape(sinusoidal_pos.shape)
        cos_pos = jnp.stack([cos, cos], axis=-1).reshape(sinusoidal_pos.shape)

        def rotate_layer(layer, sin_pos, cos_pos):
            rotate_half_layer = jnp.stack([-layer[..., 1::2], layer[..., ::2]], axis=-1).reshape(layer.shape)
            rotary_matrix_cos = jnp.einsum("bslh,...sh->bslh", layer, cos_pos)
            rotary_matrix_sin = jnp.einsum("bslh,...sh->bslh", rotate_half_layer, sin_pos)
            return rotary_matrix_cos + rotary_matrix_sin

        query_layer = rotate_layer(query_layer, sin_pos, cos_pos)
        key_layer = rotate_layer(key_layer, sin_pos, cos_pos)
        if value_layer is not None:
            value_layer = rotate_layer(value_layer, sin_pos, cos_pos)
            return query_layer, key_layer, value_layer
        return query_layer, key_layer

    M.FlaxRoFormerSelfAttention.apply_rotary_position_embeddings = staticmethod(apply_rotary_position_embeddings)


def _t5_clip():
    """T5's and LongT5's relative-position code calls jnp.clip(x, a_max=...), a keyword that recent JAX removed: their
    modules read jax.numpy through a stand-in whose clip passes it as max, nothing else changed."""
    from transformers.models.longt5 import modeling_flax_longt5
    from transformers.models.t5 import modeling_flax_t5

    class Numpy:
        def __getattr__(self, name):
            return getattr(jnp, name)

        @staticmethod
        def clip(x, min=None, max=None, a_min=None, a_max=None):
            return jnp.clip(x, a_min if min is None else min, a_max if max is None else max)

    modeling_flax_t5.jnp = modeling_flax_longt5.jnp = Numpy()


def _other(n, kind):
    import transformers as T
    if kind == "roformer":
        _roformer_split()
        return T.FlaxRoFormerForMaskedLM(T.RoFormerConfig(vocab_size=V, hidden_size=n, num_hidden_layers=1,
                                                          num_attention_heads=H, intermediate_size=4 * n,
                                                          max_position_embeddings=S + 4, tie_word_embeddings=False,
                                                          **NOD), seed=0)
    if kind == "bloom":
        return T.FlaxBloomForCausalLM(T.BloomConfig(vocab_size=V, hidden_size=n, n_layer=1, n_head=H,
                                                    hidden_dropout=0.0, attention_dropout=0.0,
                                                    tie_word_embeddings=False), seed=0)
    if kind == "xglm":
        return T.FlaxXGLMForCausalLM(T.XGLMConfig(vocab_size=V, d_model=n, num_layers=1, attention_heads=H,
                                                  ffn_dim=4 * n, max_position_embeddings=S + 4, dropout=0.0,
                                                  attention_dropout=0.0, activation_dropout=0.0, scale_embedding=True,
                                                  tie_word_embeddings=False), seed=0)
    if kind in ("bert", "roberta", "electra", "albert"):
        cc, cm = {"bert": ("BertConfig", "FlaxBertForMaskedLM"), "roberta": ("RobertaConfig", "FlaxRobertaForMaskedLM"),
                  "electra": ("ElectraConfig", "FlaxElectraForMaskedLM"),
                  "albert": ("AlbertConfig", "FlaxAlbertForMaskedLM")}[kind]
        kw = dict(vocab_size=V, hidden_size=n, num_hidden_layers=2 if kind == "albert" else 1, num_attention_heads=H,
                  intermediate_size=4 * n, max_position_embeddings=S + 4, tie_word_embeddings=False, **NOD)
        if kind in ("electra", "albert"):
            kw["embedding_size"] = n
        return getattr(T, cm)(getattr(T, cc)(**kw), seed=0)
    if kind == "distilbert":
        return T.FlaxDistilBertForMaskedLM(T.DistilBertConfig(vocab_size=V, dim=n, n_layers=1, n_heads=H,
                                                             hidden_dim=4 * n, max_position_embeddings=S + 4,
                                                             dropout=0.0, attention_dropout=0.0,
                                                             tie_word_embeddings=False), seed=0)
    if kind in ("xlmr", "robertapre", "bigbird"):
        cc, cm = {"xlmr": ("XLMRobertaConfig", "FlaxXLMRobertaForMaskedLM"),
                  "robertapre": ("RobertaPreLayerNormConfig", "FlaxRobertaPreLayerNormForMaskedLM"),
                  "bigbird": ("BigBirdConfig", "FlaxBigBirdForMaskedLM")}[kind]
        kw = dict(vocab_size=V, hidden_size=n, num_hidden_layers=1, num_attention_heads=H, intermediate_size=4 * n,
                  max_position_embeddings=S + 4, tie_word_embeddings=False, **NOD)
        if kind == "bigbird":
            kw["attention_type"] = "original_full"
        return getattr(T, cm)(getattr(T, cc)(**kw), seed=0)
    if kind in ("mbart", "pegasus", "marian", "blenderbot", "blenderbot_small"):
        cc, cm = {"mbart": ("MBartConfig", "FlaxMBartForConditionalGeneration"),
                  "marian": ("MarianConfig", "FlaxMarianMTModel"),
                  "pegasus": ("PegasusConfig", "FlaxPegasusForConditionalGeneration"),
                  "blenderbot": ("BlenderbotConfig", "FlaxBlenderbotForConditionalGeneration"),
                  "blenderbot_small": ("BlenderbotSmallConfig", "FlaxBlenderbotSmallForConditionalGeneration")}[kind]
        kw = dict(vocab_size=V, d_model=n, encoder_layers=1, decoder_layers=1, encoder_attention_heads=H,
                  decoder_attention_heads=H, encoder_ffn_dim=4 * n, decoder_ffn_dim=4 * n,
                  max_position_embeddings=S + 4, dropout=0.0, attention_dropout=0.0, activation_dropout=0.0)
        if kind == "marian":
            kw["decoder_vocab_size"] = V
        return getattr(T, cm)(getattr(T, cc)(**kw), seed=0)
    if kind == "whisper":
        return T.FlaxWhisperForConditionalGeneration(T.WhisperConfig(vocab_size=V, num_mel_bins=MEL, d_model=n,
                                                                     encoder_layers=1, decoder_layers=1,
                                                                     encoder_attention_heads=H,
                                                                     decoder_attention_heads=H, encoder_ffn_dim=4 * n,
                                                                     decoder_ffn_dim=4 * n,
                                                                     max_source_positions=FRAMES // 2,
                                                                     max_target_positions=S + 4, dropout=0.0,
                                                                     attention_dropout=0.0, activation_dropout=0.0,
                                                                     decoder_start_token_id=0, pad_token_id=1,
                                                                     bos_token_id=0, eos_token_id=2,
                                                                     tie_word_embeddings=True), seed=0)
    if kind in ("t5", "mt5", "longt5"):
        _t5_clip()
    if kind in ("mt5", "longt5"):
        cc, cm = {"mt5": ("MT5Config", "FlaxMT5ForConditionalGeneration"),
                  "longt5": ("LongT5Config", "FlaxLongT5ForConditionalGeneration")}[kind]
        kw = dict(vocab_size=V, d_model=n, d_kv=n // H, d_ff=4 * n, num_layers=1, num_decoder_layers=1, num_heads=H,
                  dropout_rate=0.0, tie_word_embeddings=False)
        if kind == "longt5":
            kw["encoder_attention_type"] = "local"
        return getattr(T, cm)(getattr(T, cc)(**kw), seed=0)
    if kind == "t5":
        return T.FlaxT5ForConditionalGeneration(T.T5Config(vocab_size=V, d_model=n, d_kv=n // H, d_ff=4 * n,
                                                           num_layers=1, num_decoder_layers=1, num_heads=H,
                                                           dropout_rate=0.0, tie_word_embeddings=False), seed=0)
    if kind == "bart":
        return T.FlaxBartForConditionalGeneration(T.BartConfig(vocab_size=V, d_model=n, encoder_layers=1,
                                                               decoder_layers=1, encoder_attention_heads=H,
                                                               decoder_attention_heads=H, encoder_ffn_dim=4 * n,
                                                               decoder_ffn_dim=4 * n, max_position_embeddings=S + 4,
                                                               dropout=0.0, attention_dropout=0.0,
                                                               activation_dropout=0.0), seed=0)
    if kind == "vit":
        return T.FlaxViTForImageClassification(T.ViTConfig(image_size=8, patch_size=4, hidden_size=n,
                                                           num_hidden_layers=1, num_attention_heads=H,
                                                           intermediate_size=4 * n, num_labels=4, **NOD), seed=0)
    if kind == "beit":
        return T.FlaxBeitForImageClassification(T.BeitConfig(image_size=8, patch_size=4, hidden_size=n,
                                                             num_hidden_layers=1, num_attention_heads=H,
                                                             intermediate_size=4 * n, num_labels=4,
                                                             use_relative_position_bias=True,
                                                             layer_scale_init_value=0.1, drop_path_rate=0.0,
                                                             **NOD), seed=0)
    if kind == "dinov2":
        return T.FlaxDinov2ForImageClassification(T.Dinov2Config(image_size=8, patch_size=4, hidden_size=n,
                                                                 num_hidden_layers=1, num_attention_heads=H,
                                                                 mlp_ratio=4, num_labels=4, drop_path_rate=0.0,
                                                                 **NOD), seed=0)
    if kind == "clip":
        tc = T.CLIPTextConfig(vocab_size=V, hidden_size=n, intermediate_size=4 * n, num_hidden_layers=1,
                              num_attention_heads=H, max_position_embeddings=S + 4, projection_dim=n)
        vc = T.CLIPVisionConfig(image_size=8, patch_size=4, hidden_size=n, intermediate_size=4 * n, num_hidden_layers=1,
                                num_attention_heads=H, projection_dim=n)
        return T.FlaxCLIPModel(T.CLIPConfig(text_config=tc.to_dict(), vision_config=vc.to_dict(), projection_dim=n),
                               seed=0)
    if kind == "wav2vec2":
        return T.FlaxWav2Vec2ForCTC(T.Wav2Vec2Config(vocab_size=V, hidden_size=n, num_hidden_layers=1,
                                                     num_attention_heads=H, intermediate_size=4 * n, conv_dim=(n, n),
                                                     conv_stride=(4, 2), conv_kernel=(8, 2), num_conv_pos_embeddings=4,
                                                     num_conv_pos_embedding_groups=2, feat_extract_norm="layer",
                                                     do_stable_layer_norm=True, hidden_dropout=0.0,
                                                     activation_dropout=0.0, attention_dropout=0.0,
                                                     feat_proj_dropout=0.0, final_dropout=0.0, layerdrop=0.0,
                                                     mask_time_prob=0.0), seed=0)
    if kind == "resnet":
        return T.FlaxResNetForImageClassification(T.ResNetConfig(embedding_size=n, hidden_sizes=[n, 2 * n],
                                                                 depths=[1, 1], num_labels=4), seed=0)
    if kind == "regnet":
        return T.FlaxRegNetForImageClassification(T.RegNetConfig(embedding_size=n, hidden_sizes=[n, 2 * n],
                                                                 depths=[1, 1], groups_width=n // 2, layer_type="y",
                                                                 num_labels=4), seed=0)
    raise ValueError(kind)


CAUSAL = ("gpt2", "gptneo", "opt", "gptj", "llama", "llama_gqa", "mistral", "gemma")
SEQ2SEQ = ("t5", "mt5", "longt5", "bart", "mbart", "pegasus", "marian", "blenderbot", "blenderbot_small")
LATER = ("distilbert", "xlmr", "robertapre", "bigbird", "mbart", "pegasus", "marian", "blenderbot", "blenderbot_small",
         "mt5", "longt5", "whisper")   # token ids from 3, past the specials
MODELS = CAUSAL + ("bloom", "xglm", "bert", "roberta", "roformer", "xlmr", "robertapre", "distilbert", "electra",
                   "albert", "bigbird", "t5", "mt5", "longt5", "bart", "mbart", "pegasus", "marian", "blenderbot",
                   "blenderbot_small", "whisper", "vit", "beit", "dinov2", "clip", "wav2vec2", "resnet", "regnet")
# samples of audio: Wav2Vec2's two convolutions (kernel 8 stride 4, kernel 2 stride 2) leave 7 frames
AUDIO_T = 64


def _ce(logits, y):
    logp = jax.nn.log_softmax(logits)
    return -jnp.mean(jnp.take_along_axis(logp, y[..., None], -1))


def program_at_for(kind):
    def program_at(sizes):
        from flax.traverse_util import flatten_dict, unflatten_dict
        n = sizes["width"]
        model = _causal(n, kind) if kind in CAUSAL else _other(n, kind)
        allp = model.params
        stats = allp.get("batch_stats") if "batch_stats" in allp else None
        trainable = allp["params"] if stats is not None else allp
        params = {"/".join(k): np.asarray(v, np.float32) for k, v in flatten_dict(trainable).items()}
        rng = np.random.default_rng(1)
        if kind in CAUSAL:
            data = {"tok": rng.integers(0, V, (B, S + 1)).astype(np.int32)}
        elif kind in ("vit", "beit", "dinov2", "resnet", "regnet"):
            side = 16 if stats is not None else 8
            # a model with batch statistics is applied as its module, which takes images channels-last
            shape = (B, side, side, 3) if stats is not None else (B, 3, side, side)
            data = {"x": rng.standard_normal(shape).astype(np.float32), "y": rng.integers(0, 4, (B,)).astype(np.int32)}
        elif kind == "clip":
            data = {"x": rng.integers(0, V, (B, S)).astype(np.int32),
                    "img": rng.standard_normal((B, 3, 8, 8)).astype(np.float32), "y": np.arange(B, dtype=np.int32)}
        elif kind == "wav2vec2":
            data = {"x": rng.standard_normal((B, AUDIO_T)).astype(np.float32),
                    "y": rng.integers(0, V, (B, 7)).astype(np.int32)}
        else:
            lo = 3 if kind in LATER else 0
            data = {"x": rng.integers(lo, V, (B, S)).astype(np.int32), "y": rng.integers(0, V, (B, S)).astype(np.int32)}
            if kind == "whisper":
                data["feat"] = rng.standard_normal((B, MEL, FRAMES)).astype(np.float32)
        mask = np.ones((B, S), np.int32)
        pos = np.broadcast_to(np.arange(S, dtype=np.int32), (B, S))
        hp = mlp.opt_hp(params, "adam")

        def fn(params, data, hp):
            def loss(fp):
                tree = unflatten_dict({tuple(k.split("/")): v for k, v in fp.items()})
                if kind in CAUSAL:
                    logits = model.module.apply({"params": tree}, data["tok"][:, :-1], mask, pos,
                                                deterministic=True).logits
                    return _ce(logits, data["tok"][:, 1:])
                if stats is not None:
                    out, _ = model.module.apply({"params": tree, "batch_stats": stats}, data["x"], deterministic=False,
                                                mutable=["batch_stats"])
                    return _ce(out.logits, data["y"])
                if kind == "clip":
                    out = model(input_ids=data["x"], pixel_values=data["img"], params=tree, train=False)
                    return 0.5 * (_ce(out.logits_per_text, data["y"]) + _ce(out.logits_per_image, data["y"]))
                if kind == "whisper":
                    return _ce(model(input_features=data["feat"], decoder_input_ids=data["x"], params=tree,
                                     train=False).logits, data["y"])
                if kind in SEQ2SEQ:
                    return _ce(model(input_ids=data["x"], decoder_input_ids=data["x"], params=tree, train=False).logits,
                               data["y"])
                if kind in ("vit", "beit", "dinov2"):
                    return _ce(model(pixel_values=data["x"], params=tree, train=False).logits, data["y"])
                return _ce(model(data["x"], params=tree, train=False).logits, data["y"])
            return loss(mlp.train(loss, params, "adam", hp))

        return fn, (params, data, hp)
    return program_at


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    kind = sys.argv[1] if len(sys.argv) > 1 else "gpt2"
    res = autop(program_at_for(kind), base={"width": 16}, symbol="width")
    print(f"HuggingFace {kind}, one block")
    print(res)
