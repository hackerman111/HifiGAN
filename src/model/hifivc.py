from math import sqrt

import torch

from src.model.HiFiGan import Generator
from src.voice_features import ASR_SPECS, CONFORMER_ASR, SPEAKER_CHANNELS


class HiFiVCGenerator(Generator):
    def __init__(self, initial_channels=256, asr=CONFORMER_ASR):
        spec = ASR_SPECS[asr]
        super().__init__(
            spec.channels + SPEAKER_CHANNELS, initial_channels, spec.upsample_rates
        )
        self.asr = asr

    def forward(self, content, speaker):
        speaker = (speaker * sqrt(SPEAKER_CHANNELS)).unsqueeze(-1)
        conditioning = torch.cat(
            (content, speaker.expand(-1, -1, content.size(-1))), dim=1
        )
        return super().forward(conditioning)
