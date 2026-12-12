import json
import wave
from pathlib import Path
from random import Random

import pandas as pd
from hydra.utils import to_absolute_path

from .base_dataset import BaseDataset


class LJSpeech(BaseDataset):
    def __init__(
        self,
        dataset_path,
        read_dump=False,
        split=None,
        val_size=50,
        split_seed=42,
        waveform_transform=None,
    ):
        root = Path(to_absolute_path(str(dataset_path)))
        wavs_path = root / "wavs"
        json_index = root / "index.json"

        if read_dump is not False and json_index.is_file():
            with json_index.open() as file:
                index = json.load(file)
            for record in index:
                record["wav"] = str(wavs_path / Path(record["wav"]).name)
        else:
            if read_dump is True:
                raise FileNotFoundError(json_index)
            metadata = pd.read_csv(
                root / "metadata.csv", sep="|", names=["ID", "text", "norm_text"]
            )
            index = []
            for row in metadata.itertuples():
                wav_file = wavs_path / f"{row.ID}.wav"
                with wave.open(str(wav_file), "r") as wav:
                    duration = wav.getnframes() / wav.getframerate()
                index.append(
                    {"wav": str(wav_file), "len": duration, "norm_text": row.norm_text}
                )
            if read_dump is False:
                with json_index.open("w") as file:
                    json.dump(index, file, indent=4)

        if split is not None:
            index.sort(key=lambda record: record["wav"])
            val_ids = set(Random(split_seed).sample(range(len(index)), val_size))
            index = [
                record
                for position, record in enumerate(index)
                if (position in val_ids) == (split == "val")
            ]

        super().__init__(index)
        self.waveform_transform = waveform_transform

    def load_object(self, path):
        audio = super().load_object(path)
        if self.waveform_transform is not None:
            audio = self.waveform_transform(audio)
        return audio
