from pathlib import Path

import torchaudio

wavs = torchaudio.load(
    Path("/home/papayka/AMI/HW/DLA/HW/HW3/HifiGAN/LJSpeech-1.1/wavs/LJ001-0001.wav")
)
print(wavs[0].squeeze(0).shape)
