from torch import nn
from torch.nn import functional as F


class HifiGANGeneratorLoss(nn.Module):
    def __init__(self, lambda_fm=2.0, lambda_mel=45.0):
        super().__init__()
        self.lambda_fm = lambda_fm
        self.lambda_mel = lambda_mel

    def forward(self, fake_score, real_feat, fake_feat, real_mel, fake_mel):
        loss_adv = sum((score - 1).square().mean() for score in fake_score)
        loss_fm = sum(
            F.l1_loss(fake, real.detach())
            for real_layers, fake_layers in zip(real_feat, fake_feat, strict=True)
            for real, fake in zip(real_layers, fake_layers, strict=True)
        )
        loss_mel = F.l1_loss(fake_mel, real_mel.detach())
        loss = loss_adv + self.lambda_fm * loss_fm + self.lambda_mel * loss_mel
        return {
            "loss": loss,
            "loss_adv": loss_adv,
            "loss_fm": loss_fm,
            "loss_mel": loss_mel,
        }


class HifiGANDescriptorLoss(nn.Module):
    def forward(self, real_score, fake_score):
        return sum(
            (real - 1).square().mean() + fake.square().mean()
            for real, fake in zip(real_score, fake_score, strict=True)
        )
