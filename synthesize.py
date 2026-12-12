from pathlib import Path

import hydra
import soundfile as sf
import torch
from hydra.utils import instantiate, to_absolute_path
from tqdm.auto import tqdm

from src.model.acoustic import TacotronAcousticModel
from src.trainer.inferencer import HiFiGANInferencer


@hydra.main(version_base=None, config_path="src/configs", config_name="synthesize")
def main(config):
    settings = config.inferencer
    if settings.text is not None and (
        settings.resynthesize or not settings.text.strip()
    ):
        raise ValueError("Provide non-empty text in synthesis mode.")
    if settings.text is None:
        utterances = instantiate(config.datasets)
    else:
        utterances = [{"id": "prompt", "text": settings.text.strip()}]

    output_dir = Path(to_absolute_path(settings.save_path))
    reference_dir = Path(to_absolute_path(config.datasets.path)) / "gt_audio"
    if settings.resynthesize and output_dir.resolve() == reference_dir.resolve():
        raise ValueError("Output directory would overwrite the references.")
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(settings.seed)
    vocoder = HiFiGANInferencer.from_config(config)
    mel_config = vocoder.mel_transform.config
    if not settings.resynthesize:
        acoustic = TacotronAcousticModel(
            mel_config, vocoder.device, to_absolute_path(settings.acoustic_cache)
        )

    for utterance in tqdm(utterances, total=len(utterances), desc="Synthesis"):
        filename = f"{utterance['id']}.wav"
        if settings.resynthesize:
            reference = reference_dir / filename
            samples, sample_rate = sf.read(reference, dtype="float32", always_2d=True)
            audio = vocoder.reconstruct(torch.from_numpy(samples.T.copy()), sample_rate)
        else:
            audio = vocoder.synthesize(acoustic.generate(utterance["text"]))[0]
            sample_rate = mel_config.sr
        sf.write(output_dir / filename, audio[0].numpy(), sample_rate)
    print(f"Saved {len(utterances)} WAV file(s) in {output_dir}")


if __name__ == "__main__":
    main()
