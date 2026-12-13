from pathlib import Path
from random import randint

import soundfile as sf
import torch
from hydra.utils import to_absolute_path
from omegaconf import OmegaConf

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer
from src.trainer.inferencer import HiFiGANInferencer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]
            self.optimizer.zero_grad()

        outputs = self.model(**batch)
        batch.update(outputs)

        all_losses = self.criterion(**batch)
        batch.update(all_losses)

        if self.is_train:
            batch["loss"].backward()  # sum of all losses is always called loss
            self._clip_grad_norm()
            self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

        # update metrics for each loss (in case of multiple losses)
        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item())

        for met in metric_funcs:
            metrics.update(met.name, met(**batch))
        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        if self.writer is None:
            return

        generated = batch.get("fake_audio")
        if generated is None:
            return

        target = batch.get("audio")
        if target is None:
            target = batch.get("labels")

        sample_rate = int(self.config.writer.get("audio_sample_rate", 22050))
        generated = generated[0].detach().float().cpu().squeeze()
        self.writer.add_audio("generated", generated, sample_rate=sample_rate)

        if target is not None:
            target = target[0].detach().float().cpu().squeeze()
            self.writer.add_audio("reference", target, sample_rate=sample_rate)


class HiFiGANTrainer(Trainer):
    """Train a vocoder with a discriminator that returns scores and layer features."""

    def __init__(
        self,
        *,
        discriminator,
        discriminator_criterion,
        discriminator_optimizer,
        mel_transform,
        discriminator_scheduler=None,
        segment_size=8192,
        **kwargs,
    ):
        self.discriminator = discriminator
        self.discriminator_criterion = discriminator_criterion
        self.discriminator_optimizer = discriminator_optimizer
        self.discriminator_scheduler = discriminator_scheduler
        self.mel_transform = mel_transform
        self.hop_length = mel_transform.config.hop_length
        if segment_size <= 0 or segment_size % self.hop_length:
            raise ValueError("segment_size must be a positive multiple of hop_length")
        self.segment_size = segment_size
        super().__init__(**kwargs)
        self.train_generator = self.model
        if self.cfg_trainer.get("compile_generator", False):
            self.train_generator = torch.compile(self.model)
        self.test_audio_log_period = max(
            1, int(self.cfg_trainer.get("test_audio_log_period", 1))
        )
        self.test_audio_references_logged = False
        self.test_audio_samples = self._load_test_audio_samples()

    def _load_test_audio_samples(self):
        if self.writer is None:
            return []

        audio_dir = self.cfg_trainer.get("test_audio_dir", "test_data/gt_audio")
        if audio_dir is None:
            return []

        audio_dir = Path(to_absolute_path(str(audio_dir)))
        if not audio_dir.is_dir():
            self.logger.warning(
                "Test audio directory %s was not found; W&B test audio logging is disabled.",
                audio_dir,
            )
            return []

        audio_files = sorted(audio_dir.glob("*.wav"))
        if not audio_files:
            self.logger.warning(
                "No WAV files found in %s; W&B test audio logging is disabled.",
                audio_dir,
            )
            return []

        samples = []
        for path in audio_files:
            waveform, sample_rate = sf.read(path, dtype="float32", always_2d=True)
            audio = torch.from_numpy(waveform.T.copy())
            samples.append((path.stem, audio, sample_rate))
        self.logger.info(
            "Loaded %d test audio file(s) from %s for W&B playback.",
            len(samples),
            audio_dir,
        )
        return samples

    def _log_test_audio(self, epoch):
        if not self.test_audio_samples or epoch % self.test_audio_log_period != 0:
            return

        self.writer.set_step(epoch * self.epoch_len, mode="test_data")
        inferencer = HiFiGANInferencer(self.model, self.mel_transform, self.device)
        audio_items = []
        for name, reference, sample_rate in self.test_audio_samples:
            if not self.test_audio_references_logged:
                audio_items.append((f"reference/{name}", reference, sample_rate))
            generated = inferencer.reconstruct(reference, sample_rate)
            audio_items.append((f"generated/{name}", generated, sample_rate))

        if hasattr(self.writer, "add_audios"):
            self.writer.add_audios(audio_items)
        else:
            for audio_name, audio, sample_rate in audio_items:
                self.writer.add_audio(audio_name, audio, sample_rate=sample_rate)
        self.test_audio_references_logged = True

    def _train_epoch(self, epoch):
        logs = super()._train_epoch(epoch)
        self._log_test_audio(epoch)
        return logs

    def _log_batch(self, batch_idx, batch, mode="train"):
        if mode == "train" or self.writer is None:
            return super()._log_batch(batch_idx, batch, mode)

        reference = batch["labels"][0].reshape(1, -1)
        lengths = batch.get("audio_lengths")
        if lengths is not None:
            reference = reference[..., : int(lengths[0])]
        inferencer = HiFiGANInferencer(self.model, self.mel_transform, self.device)
        generated = inferencer.reconstruct(reference, self.mel_transform.config.sr)
        super()._log_batch(
            batch_idx, {"audio": reference, "fake_audio": generated}, mode
        )

    def _audio_segment(self, batch):
        audio = batch["labels"]
        if audio.ndim == 2:
            audio = audio.unsqueeze(1)
        if audio.ndim != 3 or audio.size(1) != 1:
            raise ValueError(
                "Expected mono audio in labels with shape [B, T] or [B, 1, T]"
            )

        lengths = batch.get("audio_lengths")
        available = audio.size(-1) if lengths is None else int(lengths.min())
        size = min(self.segment_size, available)
        size -= size % self.hop_length
        if size <= self.mel_transform.config.n_fft // 2:
            raise ValueError("The audio segment is too short for the mel transform")
        start = randint(0, available - size) if self.is_train else 0
        return audio[..., start : start + size]

    def _update_discriminator(self, audio, generated):
        self.discriminator.train()
        self.discriminator_optimizer.zero_grad(set_to_none=True)
        real_score, _ = self.discriminator(audio)
        fake_score, _ = self.discriminator(generated.detach())
        loss_d = self.discriminator_criterion(real_score, fake_score)
        loss_d.backward()
        self.discriminator_optimizer.step()
        self.discriminator_optimizer.zero_grad(set_to_none=True)
        return loss_d.detach()

    def _generator_losses(self, audio, generated, real_mel):
        discriminator = self.discriminator
        was_training = discriminator.training
        trainable = [
            param for param in discriminator.parameters() if param.requires_grad
        ]
        discriminator.eval().requires_grad_(False)
        try:
            with torch.no_grad():
                real_score, real_feat = discriminator(audio)
            fake_score, fake_feat = discriminator(generated)
            fake_mel = self.mel_transform(generated.squeeze(1))
            audio_kwargs = {}
            if getattr(self.criterion, "lambda_stft", 0.0):
                audio_kwargs = {"real_audio": audio, "fake_audio": generated}
            losses = self.criterion(
                fake_score, real_feat, fake_feat, real_mel, fake_mel, **audio_kwargs
            )
            if self.is_train:
                losses["loss"].backward()
            else:
                losses["loss_d"] = self.discriminator_criterion(real_score, fake_score)
        finally:
            for param in trainable:
                param.requires_grad_(True)
            discriminator.train(was_training)
        return losses

    def _generate(self, generator, audio, real_mel, batch):
        n_frames = audio.size(-1) // self.hop_length
        return generator(real_mel[..., :n_frames])

    def process_batch(self, batch, metrics: MetricTracker):
        batch = self.transform_batch(self.move_batch_to_device(batch))
        audio = self._audio_segment(batch)

        with torch.set_grad_enabled(self.is_train):
            with torch.no_grad():
                real_mel = self.mel_transform(audio.squeeze(1))
            if self.is_train:
                self.optimizer.zero_grad(set_to_none=True)
            generator = self.train_generator if self.is_train else self.model
            generated = self._generate(generator, audio, real_mel, batch)
            if generated.shape != audio.shape:
                raise ValueError(
                    f"Generator returned {generated.shape}, expected {audio.shape}"
                )
            if self.is_train:
                loss_d = self._update_discriminator(audio, generated)
            losses = self._generator_losses(audio, generated, real_mel)
            if self.is_train:
                losses["loss_d"] = loss_d
                self._clip_grad_norm()
                self.optimizer.step()
                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()
                if self.discriminator_scheduler is not None:
                    self.discriminator_scheduler.step()

        batch.update({name: loss.detach() for name, loss in losses.items()})
        batch.update(audio=audio, fake_audio=generated.detach())
        partition = "train" if self.is_train else "inference"
        with torch.no_grad():
            for name in self.config.writer.loss_names:
                metrics.update(name, batch[name].item(), n=audio.size(0))
            for metric in self.metrics[partition]:
                metrics.update(metric.name, metric(**batch))
        return batch

    def _checkpoint_state(self, epoch):
        state = super()._checkpoint_state(epoch)
        state.update(
            config=OmegaConf.to_container(self.config, resolve=True),
            discriminator=self.discriminator.state_dict(),
            discriminator_optimizer=self.discriminator_optimizer.state_dict(),
        )
        if state["monitor_best"] is not None:
            state["monitor_best"] = float(state["monitor_best"])
        if self.discriminator_scheduler is not None:
            state["discriminator_scheduler"] = self.discriminator_scheduler.state_dict()
        return state

    def _restore_additional_checkpoint_state(self, checkpoint):
        self.discriminator.load_state_dict(checkpoint["discriminator"])
        saved_gan = checkpoint["config"].get("gan") or {}
        current_gan = self.config.get("gan") or {}
        if saved_gan.get("optimizer") == current_gan.get("optimizer"):
            self.discriminator_optimizer.load_state_dict(
                checkpoint["discriminator_optimizer"]
            )
            if (
                self.discriminator_scheduler is not None
                and "discriminator_scheduler" in checkpoint
                and saved_gan.get("lr_scheduler") == current_gan.get("lr_scheduler")
            ):
                self.discriminator_scheduler.load_state_dict(
                    checkpoint["discriminator_scheduler"]
                )


class HiFiVCTrainer(HiFiGANTrainer):
    def _generate(self, generator, audio, real_mel, batch):
        return generator(batch["content"], batch["speaker"])

    def _log_batch(self, batch_idx, batch, mode="train"):
        Trainer._log_batch(self, batch_idx, batch, mode)
