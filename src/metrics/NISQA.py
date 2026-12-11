import torch
from torchmetrics.functional.audio.nisqa import non_intrusive_speech_quality_assessment

from src.metrics.base_metric import BaseMetric


class NISQAMetric(BaseMetric):
    def __init__(self, sample_rate: int = 22050, device: str = "auto", *args, **kwargs):
        super().__init__(*args, **kwargs)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.sample_rate = sample_rate

    @torch.inference_mode()
    def __call__(self, fake_audio: torch.Tensor, **kwargs) -> float:
        wav = fake_audio.detach().float().to(self.device)
        if wav.ndim == 3:
            wav = wav.squeeze(1)
        scores = non_intrusive_speech_quality_assessment(wav, self.sample_rate)
        return scores[..., 0].mean().item()
