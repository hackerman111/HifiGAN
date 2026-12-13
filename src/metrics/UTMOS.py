import torch

from src.metrics.base_metric import BaseMetric


class UTMOSMetric(BaseMetric):
    def __init__(
        self,
        sample_rate: int = 22050,
        device: str = "auto",
        *args,
        checkpoint=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.sample_rate = sample_rate
        model = torch.hub.load(
            "tarepan/SpeechMOS:v1.2.0",
            "utmos22_strong",
            trust_repo=True,
            pretrained=checkpoint is None,
        )
        if checkpoint is not None:
            model.load_state_dict(
                torch.load(checkpoint, map_location="cpu", weights_only=True)
            )
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, fake_audio: torch.Tensor, **kwargs) -> float:
        wav = fake_audio.detach().float().to(self.device)
        if wav.ndim == 3:
            wav = wav.squeeze(1)
        return self.model(wav, self.sample_rate).mean().item()
