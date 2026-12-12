from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from hydra.utils import instantiate, to_absolute_path
from torch.nn import functional as F
from tqdm.auto import tqdm

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer
from src.transforms import MelSpectrogram, MelSpectrogramConfig


class HiFiGANInferencer:
    def __init__(self, generator, mel_transform, device):
        self.generator = generator.to(device).eval()
        self.mel_transform = mel_transform.to(device)
        self.device = device

    @classmethod
    def from_config(cls, config):
        settings = config.inferencer
        device = settings.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        checkpoint = torch.load(
            to_absolute_path(settings.from_pretrained),
            map_location="cpu",
            weights_only=True,
        )
        generator = instantiate(config.model)
        generator.load_state_dict(checkpoint.get("state_dict", checkpoint))
        saved_config = checkpoint.get("config") or {}
        mel_options = (saved_config.get("gan") or {}).get("mel", settings.mel)
        return cls(
            generator, MelSpectrogram(MelSpectrogramConfig(**mel_options)), device
        )

    @torch.inference_mode()
    def synthesize(self, mel):
        return self.generator(mel.to(self.device)).float().cpu().clamp(-1, 1)

    @torch.inference_mode()
    def reconstruct(self, audio, sample_rate):
        config = self.mel_transform.config
        n_samples = audio.size(-1)
        if n_samples == 0:
            raise ValueError("Cannot reconstruct empty audio")
        audio = audio.mean(dim=0, keepdim=True).to(self.device)
        if sample_rate != config.sr:
            audio = torchaudio.functional.resample(audio, sample_rate, config.sr)

        length = audio.size(-1)
        hop = config.hop_length
        minimum = max(length, config.n_fft // 2 + 1)
        n_frames = (minimum + hop - 1) // hop
        padded_length = n_frames * hop
        audio = F.pad(audio, (0, padded_length - length))
        mel = self.mel_transform(audio)[..., :n_frames]
        generated = self.generator(mel)
        if generated.shape != (1, 1, padded_length):
            raise ValueError(
                f"Generator returned {generated.shape}, expected (1, 1, {padded_length})"
            )

        generated = generated[0, :, :length].float().cpu()
        if sample_rate != config.sr:
            generated = torchaudio.functional.resample(
                generated, config.sr, sample_rate
            )
        return generated[..., :n_samples].clamp(-1, 1)

    def run_inference(self, input_path, output_dir):
        source = Path(input_path)
        output_dir = Path(output_dir)
        if source.is_file() and source.suffix.lower() == ".wav":
            files = [source]
        elif source.is_dir():
            files = sorted(
                path
                for path in source.iterdir()
                if path.is_file() and path.suffix.lower() == ".wav"
            )
        else:
            raise ValueError(f"Expected a WAV file or directory: {source}")
        if not files:
            raise ValueError(f"No WAV files in {source}")

        inputs = {path.resolve() for path in files}
        outputs = [output_dir / path.name for path in files]
        if any(path.resolve() in inputs for path in outputs):
            raise ValueError("Output directory would overwrite an input WAV")
        output_dir.mkdir(parents=True, exist_ok=True)
        for path, output in zip(files, outputs, strict=True):
            samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
            audio = torch.from_numpy(samples.T.copy())
            generated = self.reconstruct(audio, sample_rate)
            sf.write(output, generated.squeeze(0).numpy(), sample_rate)
        return outputs


class Inferencer(BaseTrainer):
    """
    Inferencer (Like Trainer but for Inference) class

    The class is used to process data without
    the need of optimizers, writers, etc.
    Required to evaluate the model on the dataset, save predictions, etc.
    """

    def __init__(
        self,
        model,
        config,
        device,
        dataloaders,
        save_path,
        metrics=None,
        batch_transforms=None,
        skip_model_load=False,
    ):
        """
        Initialize the Inferencer.

        Args:
            model (nn.Module): PyTorch model.
            config (DictConfig): run config containing inferencer config.
            device (str): device for tensors and model.
            dataloaders (dict[DataLoader]): dataloaders for different
                sets of data.
            save_path (str): path to save model predictions and other
                information.
            metrics (dict): dict with the definition of metrics for
                inference (metrics[inference]). Each metric is an instance
                of src.metrics.BaseMetric.
            batch_transforms (dict[nn.Module] | None): transforms that
                should be applied on the whole batch. Depend on the
                tensor name.
            skip_model_load (bool): if False, require the user to set
                pre-trained checkpoint path. Set this argument to True if
                the model desirable weights are defined outside of the
                Inferencer Class.
        """
        assert (
            skip_model_load or config.inferencer.get("from_pretrained") is not None
        ), "Provide checkpoint or set skip_model_load=True"

        self.config = config
        self.cfg_trainer = self.config.inferencer

        self.device = device

        self.model = model
        self.batch_transforms = batch_transforms

        # define dataloaders
        self.evaluation_dataloaders = {k: v for k, v in dataloaders.items()}

        # path definition

        self.save_path = save_path

        # define metrics
        self.metrics = metrics
        if self.metrics is not None:
            self.evaluation_metrics = MetricTracker(
                *[m.name for m in self.metrics["inference"]],
                writer=None,
            )
        else:
            self.evaluation_metrics = None

        if not skip_model_load:
            # init model
            self._from_pretrained(config.inferencer.get("from_pretrained"))

    def run_inference(self):
        """
        Run inference on each partition.

        Returns:
            part_logs (dict): part_logs[part_name] contains logs
                for the part_name partition.
        """
        part_logs = {}
        for part, dataloader in self.evaluation_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs
        return part_logs

    def process_batch(self, batch_idx, batch, metrics, part):
        """
        Run batch through the model, compute metrics, and
        save predictions to disk.

        Save directory is defined by save_path in the inference
        config and current partition.

        Args:
            batch_idx (int): the index of the current batch.
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type
                of the partition (train or inference).
            part (str): name of the partition. Used to define proper saving
                directory.
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform)
                and model outputs.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        outputs = self.model(**batch)
        batch.update(outputs)

        if metrics is not None:
            for met in self.metrics["inference"]:
                metrics.update(met.name, met(**batch))

        # Some saving logic. This is an example
        # Use if you need to save predictions on disk

        batch_size = batch["logits"].shape[0]
        current_id = batch_idx * batch_size

        for i in range(batch_size):
            # clone because of
            # https://github.com/pytorch/pytorch/issues/1995
            logits = batch["logits"][i].clone()
            label = batch["labels"][i].clone()
            pred_label = logits.argmax(dim=-1)

            output_id = current_id + i

            output = {
                "pred_label": pred_label,
                "label": label,
            }

            if self.save_path is not None:
                # you can use safetensors or other lib here
                torch.save(output, self.save_path / part / f"output_{output_id}.pth")

        return batch

    def _inference_part(self, part, dataloader):
        """
        Run inference on a given partition and save predictions

        Args:
            part (str): name of the partition.
            dataloader (DataLoader): dataloader for the given partition.
        Returns:
            logs (dict): metrics, calculated on the partition.
        """

        self.is_train = False
        self.model.eval()

        self.evaluation_metrics.reset()

        # create Save dir
        if self.save_path is not None:
            (self.save_path / part).mkdir(exist_ok=True, parents=True)

        with torch.no_grad():
            for batch_idx, batch in tqdm(
                enumerate(dataloader),
                desc=part,
                total=len(dataloader),
            ):
                batch = self.process_batch(
                    batch_idx=batch_idx,
                    batch=batch,
                    part=part,
                    metrics=self.evaluation_metrics,
                )

        return self.evaluation_metrics.result()
