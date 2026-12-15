"""Client entry point for the DDGM FEMNIST/MNIST experiment."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sized
from logging import INFO
from pathlib import Path

import flwr as fl
import torch
from flwr.common.logger import log
from flwr.common.typing import Config, NDArrays, Scalar
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import NaturalIdPartitioner
from torch.nn import CrossEntropyLoss, Module
from torch.nn.modules.loss import _Loss
from torch.optim import SGD, Optimizer
from torch.utils.data import DataLoader

from examples.ddgm_examples.tff_femnist import load_tff_femnist_client_data
from examples.models.cnn_model import FEMnistNet, MnistNet
from fl4health.clients.ddgm_client import DDGMClient
from fl4health.metrics import Accuracy
from fl4health.utils.config import load_config, narrow_dict_type
from fl4health.utils.load_data import load_femnist_data, load_mnist_data
from fl4health.utils.random import set_all_random_seeds


class ExampleDDGMClient(DDGMClient):
    def _select_logical_writer(self, config: Config) -> int | None:
        """Assign this reusable Flower worker to the logical FEMNIST writer requested by the server."""
        logical_client_id = config.get("logical_client_id")
        if logical_client_id is None:
            return None
        population_size = config.get("logical_population_size")
        if isinstance(logical_client_id, bool) or not isinstance(logical_client_id, int):
            raise ValueError("logical_client_id must be an integer")
        if isinstance(population_size, bool) or not isinstance(population_size, int) or population_size <= 0:
            raise ValueError("logical_population_size must be a positive integer")
        if not 0 <= logical_client_id < population_size:
            raise ValueError("logical_client_id is outside the configured logical population")

        if self.client_number != logical_client_id:
            self.client_number = logical_client_id
            # BasicClient caches its model, optimizer, and data loaders. Re-running setup ensures that no optimizer
            # or dataset state leaks from the previously assigned logical writer. The global model is installed by
            # the normal fit/evaluate path immediately after setup.
            self.initialized = False
        return logical_client_id

    def _fit_ddgm_payload(self, parameters: NDArrays, config: Config) -> tuple[NDArrays, int, dict[str, Scalar]]:
        # Only select the writer once the secure transcript has been verified.
        logical_client_id = self._select_logical_writer(config)
        if self.poisson_sampling:
            if logical_client_id is None or self.dataset_name != "femnist":
                raise ValueError("Poisson sampling requires an individual FEMNIST writer")
            # Isolate model initialization and dropout from the number and order of
            # other writers. Sampling, rounding and noise use separate OS randomness.
            seed = (
                int(self.privacy_settings.get("experiment_seed", 42))
                + int(config["current_server_round"]) * int(config["logical_population_size"])
                + logical_client_id
            ) % (2**63)
            with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
                torch.random.default_generator.manual_seed(seed)
                if self.device.type == "cuda":
                    torch.cuda.manual_seed(seed)
                return super()._fit_ddgm_payload(parameters, config)
        payload, num_examples, metrics = super()._fit_ddgm_payload(parameters, config)
        if self.debug_mode and logical_client_id is not None:
            metrics["logical_client_id"] = logical_client_id
        return payload, num_examples, metrics

    def evaluate(self, parameters: NDArrays, config: Config) -> tuple[float, int, dict[str, Scalar]]:
        if self.debug_mode and config.get("debug_mode") is True:
            self._select_logical_writer(config)
        return super().evaluate(parameters, config)

    def get_model(self, config: Config) -> Module:
        if self.dataset_name == "mnist":
            return MnistNet().to(self.device)
        if self.dataset_name == "femnist":
            return FEMnistNet(
                reference_initialization=bool(self.privacy_settings.get("reference_model_initialization", False)),
                initialization_seed=int(self.privacy_settings.get("model_initialization_seed", 0)),
            ).to(self.device)
        raise ValueError(f"unsupported DDGM dataset {self.dataset_name!r}")

    def get_criterion(self, config: Config) -> _Loss:
        return CrossEntropyLoss()

    def get_optimizer(self, config: Config) -> Optimizer:
        learning_rate = float(config.get("client_learning_rate", 0.032))
        return SGD(self.model.parameters(), lr=learning_rate)

    def get_data_loaders(self, config: Config) -> tuple[DataLoader, DataLoader]:
        batch_size = narrow_dict_type(config, "batch_size", int)
        if self.dataset_name == "mnist":
            train_loader, val_loader, _ = load_mnist_data(self.data_path, batch_size)
        elif self.dataset_name == "femnist":
            if self.client_number is None:
                raise ValueError("FEMNIST requires a client partition number")
            data_source = str(self.privacy_settings.get("femnist_data_source", "flower"))
            # Schedulers and containers often expose the host CPU count even when this process is restricted to a
            # smaller affinity set. Size worker pools from the CPUs this process can actually use.
            total_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
            available_cpus = max(1, total_cpus - 1)
            num_workers = max(0, min(3, available_cpus // self.n_clients_per_node))
            if data_source == "tff":
                current_round = int(config.get("current_server_round", 0))
                experiment_seed = int(self.privacy_settings.get("experiment_seed", 42))
                shuffle_seed = (experiment_seed + current_round * 3_400 + self.client_number) % (2**63)
                train_loader, val_loader, _ = load_tff_femnist_client_data(
                    self.data_path,
                    self.client_number,
                    batch_size,
                    shuffle_seed=shuffle_seed,
                    num_workers=num_workers,
                )
                return train_loader, val_loader
            if data_source != "flower":
                raise ValueError(f"unsupported FEMNIST data source {data_source!r}")
            federated_dataset = getattr(self, "_femnist_dataset", None)
            if federated_dataset is None:
                federated_dataset = FederatedDataset(
                    dataset="flwrlabs/femnist",
                    partitioners={"train": NaturalIdPartitioner(partition_by="writer_id")},
                )
                self._femnist_dataset = federated_dataset
            train_loader, val_loader, _ = load_femnist_data(
                batch_size,
                self.client_number,
                partition_by="writer_id",
                num_workers=num_workers,
                federated_dataset=federated_dataset,
            )
        else:
            raise ValueError(f"unsupported DDGM dataset {self.dataset_name!r}")
        if self.debug_mode and isinstance(train_loader.dataset, Sized):
            log(INFO, f"Loaded {len(train_loader.dataset)} local training examples")
        return train_loader, val_loader


def main(config: dict, client_number: int, dataset_path: Path, server_address: str) -> None:
    # Seed local training only. Private randomness is independent of these seeds.
    experiment_seed = (int(config.get("experiment_seed", 42)) + client_number) % (2**32)
    set_all_random_seeds(experiment_seed)
    privacy_settings = {
        "dataset": config["dataset"],
        "n_clients_per_node": config.get("n_clients_per_node", 1),
        "clipping_object": "diff_params",
        "debug_mode": config.get("debug_mode", False),
        "enable_dp": config["enable_dp"],
        "poisson_sampling": config.get("poisson_sampling", False),
        "n_clients": config["n_clients"],
        "n_worker_clients": config.get("n_worker_clients", config["n_clients"]),
        "clients_per_round": config.get("clients_per_round", config.get("n_worker_clients", config["n_clients"])),
        "femnist_data_source": config.get("femnist_data_source", "flower"),
        "reference_model_initialization": config.get("reference_model_initialization", False),
        "model_initialization_seed": config.get("model_initialization_seed", 0),
        "experiment_seed": config.get("experiment_seed", 42),
    }
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    client = ExampleDDGMClient(
        data_path=dataset_path,
        metrics=[Accuracy("accuracy")] if config.get("debug_mode") is True else [],
        device=device,
        privacy_settings=privacy_settings,
        client_number=client_number,
    )
    fl.client.start_client(server_address=server_address, client=client.to_client())
    client.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DDGM client")
    parser.add_argument("--dataset_path", type=Path)
    parser.add_argument("--config_path", default="examples/ddgm_examples/config.yaml")
    parser.add_argument("--client_number", type=int, required=True)
    parser.add_argument("--server_address", default="0.0.0.0:8081")
    arguments = parser.parse_args()
    loaded_config = load_config(arguments.config_path)
    configured_data_path = Path(str(loaded_config.get("dataset_path", "examples/datasets/mnist_data/")))
    main(
        loaded_config,
        arguments.client_number,
        arguments.dataset_path or configured_data_path,
        arguments.server_address,
    )
