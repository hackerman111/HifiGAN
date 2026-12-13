import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlencode, urlparse
from urllib.request import urlopen

HF_REPO = "papayka/HifiGan"
# Tag -> default checkpoint inside the Hugging Face repo folder of the same name.
CHECKPOINTS = {
    "baseline": "model_best.pth",
    "bass": "checkpoint-epoch340.pth",
    "bass-stft": "model_best.pth",
    "bass-stft-cont": "model_best.pth",
    "hifivc": "model_best.pth",
}
YANDEX_HOSTS = {
    "disk.360.yandex.ru",
    "disk.yandex.ru",
    "disk.yandex.com",
    "disk.yandex.kz",
    "yadi.sk",
    "360.yandex.ru",
}


def download(url, output):
    source = Path(url)
    if source.is_file():
        shutil.copyfile(source, output)
        return
    if urlparse(url).hostname in YANDEX_HOSTS:
        query = urlencode({"public_key": url})
        endpoint = "https://cloud-api.yandex.net/v1/disk/public/resources/download"
        with urlopen(f"{endpoint}?{query}", timeout=60) as response:
            url = json.load(response)["href"]
    with urlopen(url, timeout=120) as response, output.open("wb") as file:
        shutil.copyfileobj(response, file, length=1024 * 1024)


def extract(url, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        archive = Path(temp) / "download.zip"
        download(url, archive)
        with zipfile.ZipFile(archive) as zipped:
            root = destination.resolve()
            for entry in zipped.infolist():
                if not (root / entry.filename).resolve().is_relative_to(root):
                    raise ValueError(f"Unsafe archive path: {entry.filename}")
            zipped.extractall(root)


def fetch_checkpoint(tag, epoch):
    from huggingface_hub import hf_hub_download

    name = f"checkpoint-epoch{epoch}.pth" if epoch else CHECKPOINTS[tag]
    checkpoint = hf_hub_download(HF_REPO, f"{tag}/{name}")
    return Path(checkpoint).absolute()


def fetch_generator(tag, epoch, destination):
    """Download a HiFi-GAN checkpoint and keep only the generator."""
    from scripts.export_generator import export

    checkpoint = fetch_checkpoint(tag, epoch)
    output = destination / "generator.pth"
    export(checkpoint, output)
    return output.resolve()


def dataset_root(destination):
    roots = sorted(
        path.parent
        for path in destination.rglob("transcriptions")
        if path.is_dir() and any(path.glob("*.txt")) and "__MACOSX" not in path.parts
    )
    if len(roots) != 1:
        raise ValueError(f"Expected one dataset root in {destination}, found {roots}")
    return roots[0].resolve()


def main():
    parser = argparse.ArgumentParser(
        description="Download the HW3 resources or course dataset."
    )
    parser.add_argument("kind", choices=["resources", "checkpoint", "dataset"])
    parser.add_argument("--url")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tag", choices=sorted(CHECKPOINTS), default="baseline",
                        help="training run (folder in the Hugging Face repo)")
    parser.add_argument("--epoch", type=int,
                        help="use checkpoint-epoch<N>.pth instead of the tag default")
    args = parser.parse_args()
    if args.kind == "resources":
        if args.tag == "hifivc":
            parser.error("Use checkpoint --tag hifivc for voice conversion weights")
        destination = args.output or Path("saved/submission")
        print(fetch_generator(args.tag, args.epoch, destination))
    elif args.kind == "checkpoint":
        if args.output is not None:
            parser.error("The checkpoint command returns the path in the Hugging Face cache")
        print(fetch_checkpoint(args.tag, args.epoch))
    else:
        if not args.url:
            parser.error("dataset requires --url")
        destination = args.output or Path("data/course")
        extract(args.url, destination)
        print(dataset_root(destination))


if __name__ == "__main__":
    main()
