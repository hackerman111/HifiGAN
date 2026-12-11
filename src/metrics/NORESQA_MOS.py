import soundfile as sf
import torch
import torchaudio.functional as AF
from torchaudio.pipelines import SQUIM_SUBJECTIVE

from src.metrics.base_metric import BaseMetric


class NORESQAMOSMetric(BaseMetric):
    def __init__(
        self,
        sample_rate: int = 22050,
        device: str = "auto",
        *args,
        reference_path=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.sample_rate = sample_rate
        self.target_sr = SQUIM_SUBJECTIVE.sample_rate
        self.model = SQUIM_SUBJECTIVE.get_model().to(self.device).eval()
        self.reference = None
        if reference_path is not None:
            samples, reference_sr = sf.read(
                reference_path, dtype="float32", always_2d=True
            )
            reference = torch.from_numpy(samples).mean(dim=1).unsqueeze(0)
            self.reference = AF.resample(reference, reference_sr, self.target_sr).to(
                self.device
            )

    @torch.inference_mode()
    def __call__(
        self, fake_audio: torch.Tensor, audio: torch.Tensor, **kwargs
    ) -> float:
        wav = fake_audio.detach().float().to(self.device)
        if wav.ndim == 3:
            wav = wav.squeeze(1)
        if self.sample_rate != self.target_sr:
            wav = AF.resample(wav, self.sample_rate, self.target_sr)
        if self.reference is not None:
            ref = self.reference.expand(wav.size(0), -1)
        else:
            ref = audio.detach().float().to(self.device).squeeze(1)
            ref = AF.resample(ref.roll(1, dims=0), self.sample_rate, self.target_sr)
        return self.model(wav, ref).mean().item()
