import json
import wave
from pathlib import Path

import pandas as pd

from .base_dataset import BaseDataset


class LJSpeech(BaseDataset):
    def __init__(self, dataset_path, read_dump=False):
        # Структура
        # wavs\
        #   - LJ001-0001.wav
        #   - ...
        # transcripts.csv id | Transcription | Normalized Transcription
        wavs_path = Path(dataset_path) / "wavs"
        metadata = Path(dataset_path) / "metadata.csv"
        json_index = Path(dataset_path) / "index.json"

        df = pd.read_csv(metadata, sep="|", names=["ID", "text", "norm_text"])
        index = []
        if read_dump is False:
            for row in df.itertuples():
                wav_file = wavs_path / f"{row.ID}.wav"
                with wave.open(str(wav_file), "r") as wav:
                    wavs_len = wav.getnframes() / wav.getframerate()
                index_app = {
                    "wav": str(wav_file),
                    "len": wavs_len,
                    "norm_text": row.norm_text,
                }
                index += [index_app]

            with open(json_index, "w") as f:
                json.dump(index, f, indent=4)
        else:
            if json_index.is_file():
                with open(json_index, "r") as f:
                    index = json.load(f)
            else:
                raise ValueError("Json dump doesnt exist")

        super().__init__(index)
