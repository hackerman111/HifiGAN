import warnings

import hydra
import torch
from hydra.utils import get_class, instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.trainer import HiFiGANTrainer, Trainer
from src.transforms import MelSpectrogram, MelSpectrogramConfig
from src.utils.init_utils import set_random_seed, setup_saving_and_logging

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="vocoder")
def main(config):
    """
    Main script for training. Instantiates the model, optimizer, scheduler,
    metrics, logger, writer, and dataloaders. Runs Trainer to train and
    evaluate the model.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.trainer.seed)

    project_config = OmegaConf.to_container(config, resolve=True)
    logger = setup_saving_and_logging(config)
    writer = instantiate(
        config.writer, logger, project_config, _recursive_=False, _convert_="all"
    )

    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device

    # setup data_loader instances
    # batch_transforms should be put on device
    dataloaders, batch_transforms = get_dataloaders(config, device)

    # build model architecture, then print to console
    model = instantiate(config.model).to(device)
    logger.info(model)

    # get function handles of loss and metrics
    gan = config.get("gan")
    loss_config = config.loss_function if gan is None else gan.generator_loss
    loss_function = instantiate(loss_config).to(device)
    metrics = instantiate(config.metrics)

    # build optimizer, learning rate scheduler
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = instantiate(config.optimizer, params=trainable_params)
    lr_scheduler = instantiate(config.lr_scheduler, optimizer=optimizer)

    # epoch_len = number of iterations for iteration-based training
    # epoch_len = None or len(dataloader) for epoch-based training
    epoch_len = config.trainer.get("epoch_len")

    trainer_class = Trainer
    gan_kwargs = {}
    if gan is not None:
        trainer_class = get_class(gan.trainer) if "trainer" in gan else HiFiGANTrainer
        discriminator = instantiate(gan.discriminator).to(device)
        discriminator_optimizer = instantiate(
            gan.optimizer, params=discriminator.parameters()
        )
        gan_kwargs = {
            "discriminator": discriminator,
            "discriminator_criterion": instantiate(gan.discriminator_loss).to(device),
            "discriminator_optimizer": discriminator_optimizer,
            "discriminator_scheduler": instantiate(
                gan.get("lr_scheduler"), optimizer=discriminator_optimizer
            ),
            "mel_transform": MelSpectrogram(
                MelSpectrogramConfig(**gan.get("mel", {}))
            ).to(device),
            "segment_size": gan.get("segment_size", 8192),
        }

    trainer = trainer_class(
        model=model,
        criterion=loss_function,
        metrics=metrics,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=epoch_len,
        logger=logger,
        writer=writer,
        batch_transforms=batch_transforms,
        skip_oom=config.trainer.get("skip_oom", gan is None),
        **gan_kwargs,
    )

    trainer.train()


if __name__ == "__main__":
    main()
