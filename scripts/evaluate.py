import argparse
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
import torchaudio

from src.metrics.UTMOS import UTMOSMetric


def load_audio(path, rate):
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = torch.from_numpy(samples.mean(axis=1)).unsqueeze(0)
    if sample_rate != rate:
        mono = torchaudio.functional.resample(mono, sample_rate, rate)
    return mono


def evaluate(generated_dir, reference_dir=None, device="auto", checkpoint=None):
    files = sorted(generated_dir.glob("*.wav"))
    if not files:
        raise ValueError(f"No WAV files in {generated_dir}")
    rate = 16000
    utmos = UTMOSMetric(
        name="UTMOS", sample_rate=rate, device=device, checkpoint=checkpoint
    )
    rows = []
    for path in files:
        audio = load_audio(path, rate)
        row = {
            "id": path.stem,
            "seconds": audio.shape[-1] / rate,
            "utmos": utmos(fake_audio=audio),
        }
        reference = None if reference_dir is None else reference_dir / path.name
        if reference is not None and reference.is_file():
            target = load_audio(reference, rate)
            row["reference_seconds"] = target.shape[-1] / rate
            row["reference_utmos"] = utmos(fake_audio=target)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Score generated WAVs with UTMOS22.")
    parser.add_argument("generated", type=Path)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--output", type=Path, default=Path("metrics.csv"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--utmos-checkpoint", type=Path)
    args = parser.parse_args()
    scores = evaluate(
        args.generated, args.references, args.device, args.utmos_checkpoint
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output, index=False)
    print(scores.round(3).to_string(index=False))
    print(f"Mean UTMOS across {len(scores)} files: {scores.utmos.mean():.3f}")


if __name__ == "__main__":
    main()
