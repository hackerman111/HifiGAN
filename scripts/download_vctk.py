from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, hf_hub_download
from pyarrow.parquet import ParquetFile

REPO_ID = "thelarryproject/vctk"


def unpack(shard, audio_dir):
    count = 0
    partial = shard.with_name("recording.flac")
    with ParquetFile(shard) as parquet:
        batches = parquet.iter_batches(
            columns=["mic_id", "path", "audio"], batch_size=64
        )
        for batch in batches:
            for row in batch.to_pylist():
                if row["mic_id"] != "mic1":
                    continue
                relative = Path(row["path"])
                if (
                    len(relative.parts) != 2
                    or ".." in relative.parts
                    or relative.is_absolute()
                ):
                    raise ValueError(f"Invalid VCTK path: {relative}")
                data = row["audio"]["bytes"] or b""
                if not relative.name.endswith("_mic1.flac") or not data.startswith(
                    b"fLaC"
                ):
                    raise ValueError(f"Expected embedded mic1 FLAC: {relative}")
                target = audio_dir / relative
                if not target.is_file() or target.read_bytes() != data:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    partial.write_bytes(data)
                    partial.replace(target)
                count += 1
    return count


def download(root):
    repo = HfApi().dataset_info(REPO_ID)
    shards = sorted(
        item.rfilename
        for item in repo.siblings
        if item.rfilename.startswith("train/") and item.rfilename.endswith(".parquet")
    )
    if not shards:
        raise FileNotFoundError(f"No VCTK Parquet files found in {REPO_ID}")

    root.mkdir(parents=True, exist_ok=True)
    audio_dir = root / "wav48_silence_trimmed"
    count = 0
    for index, filename in enumerate(shards, 1):
        print(f"[{index}/{len(shards)}] {filename}", flush=True)
        with TemporaryDirectory(dir=root) as staging:
            shard = hf_hub_download(
                REPO_ID,
                filename,
                repo_type="dataset",
                revision=repo.sha,
                local_dir=staging,
            )
            count += unpack(Path(shard), audio_dir)
    print(f"VCTK mic1: {count} recordings in {audio_dir}")


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Download and unpack VCTK mic1 from Hugging Face"
    )
    parser.add_argument("--vctk-root", type=Path, default=Path("data/VCTK-Corpus-0.92"))
    download(parser.parse_args().vctk_root)
