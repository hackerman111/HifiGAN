import torch
from torch import nn
from torch.nn import functional as F


class MultiResolutionSTFTLoss(nn.Module):
    fft_sizes = (512, 1024, 2048)

    def __init__(self):
        super().__init__()
        for size in self.fft_sizes:
            self.register_buffer(
                f"window_{size}", torch.hann_window(size), persistent=False
            )

    def _magnitude(self, audio, size):
        return torch.stft(
            audio,
            n_fft=size,
            hop_length=size // 4,
            window=getattr(self, f"window_{size}"),
            pad_mode="constant",
            return_complex=True,
        ).abs()

    def forward(self, generated, reference):
        generated = generated.squeeze(1).float()
        reference = reference.detach().squeeze(1).float()
        loss = 0.0
        for size in self.fft_sizes:
            prediction = self._magnitude(generated, size)
            target = self._magnitude(reference, size)
            error = torch.linalg.vector_norm(prediction - target)
            convergence = error / torch.linalg.vector_norm(target).clamp_min(1.0)
            log_magnitude = F.l1_loss(
                prediction.clamp_min(1e-5).log(), target.clamp_min(1e-5).log()
            )
            loss = loss + convergence + log_magnitude
        return loss / len(self.fft_sizes)


class HifiGANGeneratorLoss(nn.Module):
    def __init__(self, lambda_fm=2.0, lambda_mel=45.0, lambda_stft=0.0):
        super().__init__()
        if lambda_stft < 0:
            raise ValueError("lambda_stft must be nonnegative")
        self.lambda_fm = lambda_fm
        self.lambda_mel = lambda_mel
        self.lambda_stft = lambda_stft
        self.stft_loss = MultiResolutionSTFTLoss() if lambda_stft else None

    def forward(
        self,
        fake_score,
        real_feat,
        fake_feat,
        real_mel,
        fake_mel,
        *,
        real_audio=None,
        fake_audio=None,
    ):
        loss_adv = sum((score - 1).square().mean() for score in fake_score)
        loss_fm = sum(
            F.l1_loss(fake, real.detach())
            for real_layers, fake_layers in zip(real_feat, fake_feat, strict=True)
            for real, fake in zip(real_layers, fake_layers, strict=True)
        )
        loss_mel = F.l1_loss(fake_mel, real_mel.detach())
        loss = loss_adv + self.lambda_fm * loss_fm + self.lambda_mel * loss_mel
        loss_stft = loss_mel.new_zeros(())
        if self.stft_loss is not None:
            if real_audio is None or fake_audio is None:
                raise ValueError("STFT loss requires real_audio and fake_audio")
            loss_stft = self.stft_loss(fake_audio, real_audio)
            loss = loss + self.lambda_stft * loss_stft
        return {
            "loss": loss,
            "loss_adv": loss_adv,
            "loss_fm": loss_fm,
            "loss_mel": loss_mel,
            "loss_stft": loss_stft,
        }


class HifiGANDescriptorLoss(nn.Module):
    def forward(self, real_score, fake_score):
        return sum(
            (real - 1).square().mean() + fake.square().mean()
            for real, fake in zip(real_score, fake_score, strict=True)
        )
