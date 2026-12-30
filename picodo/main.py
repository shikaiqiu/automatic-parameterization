import hydra
import jax.numpy as jnp
from omegaconf import DictConfig, OmegaConf, open_dict

try:
    from picodo import lin_transformer
    from picodo import mlp
    from picodo import mlp_mixer
    from picodo import monarch_transformer
    from picodo import gated_delta_net
    from picodo import gru
    from picodo import resnet
    from picodo import rnn
    from picodo import transformer
    from picodo import train
except ImportError:
    import lin_transformer
    import mlp
    import mlp_mixer
    import monarch_transformer
    import gated_delta_net
    import gru
    import resnet
    import rnn
    import transformer
    import train

def _get_arch_module(arch: str):
    if arch == "mlp":
        return mlp
    if arch == "transformer":
        return transformer
    if arch == "lin_transformer":
        return lin_transformer
    if arch == "mlp_mixer":
        return mlp_mixer
    if arch == "monarch_transformer":
        return monarch_transformer
    if arch == "gated_delta_net":
        return gated_delta_net
    if arch == "delta_net":
        return gated_delta_net.delta_net
    if arch == "decay_delta_net":
        return gated_delta_net.decay_delta_net
    if arch == "gru":
        return gru
    if arch == "resnet":
        return resnet
    if arch == "rnn":
        return rnn
    raise NotImplementedError(
        "scale=True supports scan-based Picodo residual models only "
        f"(mlp, transformer, lin_transformer, mlp_mixer, monarch_transformer, gated_delta_net, delta_net, decay_delta_net, gru, resnet, rnn), got arch={arch}"
    )


def _apply_scaled_hypers(cfg: DictConfig) -> None:
    """scale=True: every initialization, learning rate, epsilon and model multiplier at cfg's sizes,
    scaled from the base sizes (model.base_D, base_L, base_S, base_loops, base_E, opt.base_B) by AutoP."""
    train.resolve_config_shorthands(cfg)
    if not cfg.scale:
        return
    train.configure_model_for_task(cfg)
    if cfg.model.get("base_k") is not None and int(cfg.model.base_k) != int(cfg.model.k):
        raise NotImplementedError("scale=True does not scale the number of active experts k")
    from picodo.autop_program import scaled_multipliers
    model_mults, opt_mults = scaled_multipliers(cfg)
    with open_dict(cfg.model):
        cfg.model.update(model_mults)
    with open_dict(cfg.opt):
        cfg.opt.update(opt_mults)
    for section, mults in (("model", model_mults), ("opt", opt_mults)):
        for name, value in mults.items():
            print(f"Solved {section}.{name}:", value, flush=True)


@hydra.main(version_base=None, config_path="configs", config_name="default")
def main(c: DictConfig):
    wandb_config = OmegaConf.create(OmegaConf.to_container(c, resolve=True), flags={"allow_objects": True})
    train.resolve_config_shorthands(wandb_config)
    _apply_scaled_hypers(c)
    with open_dict(c):
        c._wandb_config = wandb_config
    train.train_and_evaluate(c)


if __name__ == "__main__":
    main()
