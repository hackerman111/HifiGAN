from pathlib import Path

from hydra.utils import to_absolute_path
from torch.utils.data import Dataset


class CustomDirDataset(Dataset):
    """Read one UTF-8 transcription per utterance."""

    def __init__(self, path):
        transcriptions = Path(to_absolute_path(path)) / "transcriptions"
        self.files = sorted(path for path in transcriptions.glob("*.txt") if path.is_file())
        if not self.files:
            raise ValueError(f"No .txt transcriptions found in {transcriptions}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        text = path.read_text(encoding="utf-8-sig").strip()
        if not text:
            raise ValueError(f"Empty transcription: {path}")
        return {"id": path.stem, "text": text}
