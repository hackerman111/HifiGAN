import json
from collections import defaultdict
from pathlib import Path
from random import Random, randrange

import torch
from hydra.utils import to_absolute_path
from torch.utils.data import Dataset, default_collate

from src.voice_features import ASR_SPECS, CONFORMER_ASR, WAV2VEC2_ASR, read_voice_audio


class VCTKVoiceDataset(Dataset):
    collate_fn = staticmethod(default_collate)

    def __init__(
        self,
        dataset_path,
        cache_dir,
        split,
        segment_size,
        val_speakers=8,
        split_seed=42,
        val_utterances=8,
        asr=CONFORMER_ASR,
    ):
        if split not in ("train", "val"):
            raise ValueError(f"Unknown VCTK split: {split}")
        self.asr = asr
        self.hop_length = ASR_SPECS[asr].hop_length
        if segment_size <= 0 or segment_size % self.hop_length:
            raise ValueError(
                f"segment_size must be a positive multiple of {self.hop_length}"
            )
        if val_utterances < 1:
            raise ValueError("val_utterances must be positive")
        self.audio_dir = Path(to_absolute_path(dataset_path)) / "wav48_silence_trimmed"
        self.cache_dir = Path(to_absolute_path(cache_dir))
        self.segment_frames = segment_size // self.hop_length
        self.training = split == "train"

        index_path = self.cache_dir / "index.json"
        if not index_path.is_file():
            raise FileNotFoundError(
                f"Missing {index_path}. Run prepare_hifivc.py first."
            )
        groups = defaultdict(list)
        for path in map(Path, json.loads(index_path.read_text())):
            groups[path.parent.name].append(path)
        self.groups = {
            speaker: paths for speaker, paths in groups.items() if len(paths) >= 2
        }
        speakers = sorted(self.groups)
        if not 0 < val_speakers < len(speakers):
            raise ValueError(
                f"Need both training and validation speakers, found {len(speakers)}"
            )
        rng = Random(split_seed)
        held_out = set(rng.sample(speakers, val_speakers))
        self.index = []
        for speaker in speakers:
            if (speaker in held_out) == self.training:
                continue
            positions = range(len(self.groups[speaker]))
            if not self.training and len(positions) > val_utterances:
                positions = sorted(rng.sample(positions, val_utterances))
            self.index.extend((speaker, position) for position in positions)

    def __len__(self):
        return len(self.index)

    def _features(self, path):
        record = torch.load(self.cache_dir / path.with_suffix(".pt"), weights_only=True)
        if record.get("asr", WAV2VEC2_ASR) != self.asr:
            raise ValueError(
                f"{path} has incompatible ASR features. "
                f"Run prepare_hifivc.py --asr {self.asr} --cache-dir {self.cache_dir}."
            )
        return record

    def __getitem__(self, index):
        speaker, position = self.index[index]
        paths = self.groups[speaker]
        source = paths[position]
        offset = randrange(1, len(paths)) if self.training else 1
        reference = paths[(position + offset) % len(paths)]
        source_audio = read_voice_audio(self.audio_dir / source)
        source_features = self._features(source)
        if source_audio.size(-1) != source_features["num_samples"]:
            raise ValueError(
                f"Audio length changed for {source}; rerun prepare_hifivc.py"
            )

        last_start = source_audio.size(-1) // self.hop_length - self.segment_frames
        if last_start < 0:
            raise ValueError(f"{source} is shorter than segment_size")
        start = randrange(last_start + 1) if self.training else last_start // 2
        end = start + self.segment_frames
        return {
            "labels": source_audio[0, start * self.hop_length : end * self.hop_length],
            "content": source_features["content"][:, start:end].float(),
            "speaker": self._features(reference)["speaker"],
        }
