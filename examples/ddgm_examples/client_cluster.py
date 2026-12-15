"""Backward-compatible cluster entry point for the maintained DDGM client."""

from __future__ import annotations

import argparse
from pathlib import Path

from examples.ddgm_examples.client import main
from fl4health.utils.config import load_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DDGM cluster client")
    parser.add_argument("--dataset_path", type=Path, default=Path("examples/datasets/mnist_data/"))
    parser.add_argument("--config_path", default="examples/ddgm_examples/config.yaml")
    parser.add_argument("--client_number", type=int, required=True)
    parser.add_argument("--server_address", default="0.0.0.0:8081")
    arguments = parser.parse_args()
    main(
        load_config(arguments.config_path),
        arguments.client_number,
        arguments.dataset_path,
        arguments.server_address,
    )
