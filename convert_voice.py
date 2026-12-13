from argparse import ArgumentParser
from pathlib import Path

import soundfile as sf
import torch

from src.model.hifivc import HiFiVCGenerator
from src.voice_features import (
    ENCODER_CACHE,
    SAMPLE_RATE,
    WAV2VEC2_ASR,
    VoiceEncoders,
    read_voice_audio,
)


def load_generator(path, device):
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    config = checkpoint.get("config", {}).get("model", {})
    if config.get("_target_") != "src.model.hifivc.HiFiVCGenerator":
        raise ValueError("Expected a checkpoint from train.py --config-name=hifivc")
    generator = HiFiVCGenerator(
        initial_channels=config["initial_channels"],
        asr=config.get("asr", WAV2VEC2_ASR),
    )
    generator.load_state_dict(checkpoint["state_dict"])
    return generator.to(device).eval()


@torch.inference_mode()
def convert(generator, encoders, source, reference):
    content = encoders.content(source)
    speaker = encoders.speaker(reference)
    return generator(content, speaker)[0, 0, : source.size(-1)].cpu()


def main():
    parser = ArgumentParser(description="Convert source speech to the reference voice")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder-cache", type=Path, default=ENCODER_CACHE)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", default=device)
    args = parser.parse_args()

    generator = load_generator(args.checkpoint, args.device)
    encoders = VoiceEncoders(args.device, args.encoder_cache, asr=generator.asr)
    source = read_voice_audio(args.source)
    reference = read_voice_audio(args.reference)
    audio = convert(generator, encoders, source, reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, audio.numpy(), SAMPLE_RATE, subtype="PCM_16")


if __name__ == "__main__":
    main()
