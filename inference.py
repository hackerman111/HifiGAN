from pathlib import Path

import hydra
from hydra.utils import to_absolute_path

from src.trainer.inferencer import HiFiGANInferencer


@hydra.main(version_base=None, config_path="src/configs", config_name="inference")
def main(config):
    settings = config.inferencer
    inferencer = HiFiGANInferencer.from_config(config)
    output_dir = Path(to_absolute_path(settings.save_path))
    outputs = inferencer.run_inference(
        to_absolute_path(settings.input_path), output_dir
    )
    print(f"Saved {len(outputs)} WAV file(s) in {output_dir}")


if __name__ == "__main__":
    main()
