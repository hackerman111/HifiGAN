import json
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from tqdm import tqdm

from src.voice_features import (
    ASR_SPECS,
    CONFORMER_ASR,
    ENCODER_CACHE,
    MIN_REFERENCE_SAMPLES,
    WAV2VEC2_ASR,
    VoiceEncoders,
    read_voice_audio,
)


@contextmanager
def atomic_output(path, mode="wb"):
    with NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as tmp:
        temporary_path = Path(tmp.name)
        try:
            yield tmp
            tmp.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def prepare(vctk_root, cache_dir, encoder_cache, device, asr=CONFORMER_ASR):
    audio_dir = vctk_root / "wav48_silence_trimmed"
    recordings = sorted(audio_dir.glob("*/*_mic1.flac"))
    if not recordings:
        raise FileNotFoundError(f"No VCTK mic1 FLACs found under {audio_dir}")
    encoders = None
    index = []
    for path in tqdm(recordings, desc="VCTK features"):
        key = path.relative_to(audio_dir)
        feature_path = cache_dir / key.with_suffix(".pt")
        stat = path.stat()
        source_stamp = (stat.st_size, stat.st_mtime_ns)
        if feature_path.is_file():
            cached = torch.load(feature_path, weights_only=True)
            if (
                cached.get("source_stamp") == source_stamp
                and cached.get("asr", WAV2VEC2_ASR) == asr
            ):
                index.append(key.as_posix())
                continue

        audio = read_voice_audio(path)
        if audio.size(-1) < MIN_REFERENCE_SAMPLES:
            continue
        if encoders is None:
            encoders = VoiceEncoders(device, encoder_cache, asr=asr)
        features = {
            "content": encoders.content(audio)[0].cpu().half().contiguous(),
            "speaker": encoders.speaker(audio)[0].cpu().contiguous(),
            "num_samples": audio.size(-1),
            "source_stamp": source_stamp,
            "asr": asr,
        }
        feature_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output(feature_path) as tmp:
            torch.save(features, tmp)

        index.append(key.as_posix())

    if not index:
        raise ValueError("VCTK contains no eligible recordings of at least one second")
    with atomic_output(cache_dir / "index.json", mode="w") as tmp:
        json.dump(index, tmp, indent=2)
    print(f"Cached {len(index)} of {len(recordings)} VCTK recordings in {cache_dir}")


def main():
    parser = ArgumentParser(description="Cache ASR and speaker features for VCTK")
    parser.add_argument("--vctk-root", type=Path, default=Path("data/VCTK-Corpus-0.92"))
    parser.add_argument("--asr", choices=ASR_SPECS, default=CONFORMER_ASR)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--encoder-cache", type=Path, default=ENCODER_CACHE)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", default=device)
    args = parser.parse_args()
    cache_dir = args.cache_dir or Path(f"data/vctk_hifivc_{args.asr}")
    prepare(args.vctk_root, cache_dir, args.encoder_cache, args.device, args.asr)


if __name__ == "__main__":
    main()
