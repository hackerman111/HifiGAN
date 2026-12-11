from tempfile import TemporaryFile

import torch
import torchaudio.functional as AF
from pytorch_lightning.callbacks import ModelCheckpoint
from wvmos import Wav2Vec2MOS, path

from src.metrics.base_metric import BaseMetric


class WVMOSMetric(BaseMetric):
    def __init__(self, sample_rate: int = 22050, device: str = "auto", *args, **kwargs):
        super().__init__(*args, **kwargs)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.sample_rate = sample_rate
        with torch.serialization.safe_globals([ModelCheckpoint]):
            weights = torch.load(path, map_location="cpu", weights_only=True)[
                "state_dict"
            ]
        with TemporaryFile() as checkpoint:
            torch.save({"state_dict": weights}, checkpoint)
            del weights
            checkpoint.seek(0)
            self.model = Wav2Vec2MOS(checkpoint, cuda=False).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, fake_audio: torch.Tensor, **kwargs) -> float:
        wav = fake_audio.detach().float()
        if wav.ndim == 3:
            wav = wav.squeeze(1)
        if self.sample_rate != 16000:
            wav = AF.resample(wav, self.sample_rate, 16000)
        inputs = self.model.processor(
            [w.cpu().numpy() for w in wav],
            return_tensors="pt",
            padding=True,
            sampling_rate=16000,
        ).input_values.to(self.device)
        return self.model(inputs).mean().item()
