import argparse
from pathlib import Path

import torch
from omegaconf import OmegaConf


def export(source, output):
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    config = checkpoint.get("config") or {}
    if OmegaConf.is_config(config):
        config = OmegaConf.to_container(config, resolve=True)
    mel = (config.get("gan") or {}).get("mel", {})
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": checkpoint["state_dict"],
            "epoch": checkpoint.get("epoch"),
            "config": {"gan": {"mel": mel}},
        },
        output,
    )
    print(f"Exported generator from epoch {checkpoint.get('epoch')} to {output}")


def main():
    parser = argparse.ArgumentParser(description="Export a trusted local training checkpoint.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
