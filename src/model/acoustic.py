import re
import warnings

import torch
from torchaudio.pipelines import TACOTRON2_GRIFFINLIM_CHAR_LJSPEECH


class TacotronAcousticModel:
    """Produce LJSpeech log-mel features for the vocoder."""

    def __init__(self, mel_config, device, cache_dir):
        bundle = TACOTRON2_GRIFFINLIM_CHAR_LJSPEECH
        self.processor = bundle.get_text_processor()
        self.model = bundle.get_tacotron2(dl_kwargs={"model_dir": cache_dir}).to(device)
        self.device = device

    @torch.inference_mode()
    def generate(self, text):
        sentences = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
        spectrograms = []
        for sentence in sentences:
            tokens, lengths = self.processor(sentence)
            mel, mel_lengths, _ = self.model.infer(
                tokens.to(self.device), lengths.to(self.device)
            )
            frame_count = int(mel_lengths[0])
            if frame_count == self.model.decoder.decoder_max_step:
                warnings.warn(f"Tacotron2 reached its frame limit for {sentence!r}")
            spectrograms.append(mel[..., :frame_count])
        return torch.cat(spectrograms, dim=-1)
