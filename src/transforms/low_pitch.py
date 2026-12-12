from fractions import Fraction
from random import choice, random

from torch import nn
from torchaudio.transforms import Resample


class RandomPlaybackSpeed(nn.Module):
    """Change pitch and tempo together by resampling at a fixed playback rate."""

    def __init__(self, semitones, probability=0.4):
        super().__init__()
        if not 0 <= probability <= 1:
            raise ValueError("probability must be between 0 and 1")
        if not semitones:
            raise ValueError("semitones must contain at least one pitch shift")

        self.probability = probability
        self.resamplers = nn.ModuleList()
        for shift in semitones:
            stretch = Fraction(2 ** (-shift / 12)).limit_denominator(64)
            self.resamplers.append(
                Resample(
                    orig_freq=stretch.denominator,
                    new_freq=stretch.numerator,
                    lowpass_filter_width=16,
                )
            )

    def forward(self, waveform):
        if random() >= self.probability:
            return waveform
        audio = choice(self.resamplers)(waveform)
        return audio / audio.abs().amax().clamp_min(1.0)


RandomLowPitch = RandomPlaybackSpeed
