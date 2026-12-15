"""Official TensorFlow Federated FEMNIST data and evaluation utilities."""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass
from logging import INFO
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np
import torch
from flwr.common import ndarrays_to_parameters
from flwr.common.logger import log
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader, TensorDataset

from fl4health.parameter_exchange.full_exchanger import FullParameterExchanger


if TYPE_CHECKING:
    from flwr.common import NDArrays, Scalar
    from torch import nn

    from fl4health.checkpointing.server_module import BaseServerCheckpointAndStateModule


TFF_FEMNIST_TRAIN_FILE = "fed_emnist_train.h5"
TFF_FEMNIST_TEST_FILE = "fed_emnist_test.h5"
TFF_FEMNIST_NUM_CLIENTS = 3_400
TFF_FEMNIST_NUM_TRAIN_EXAMPLES = 671_585
TFF_FEMNIST_NUM_TEST_EXAMPLES = 77_483
TFF_FEMNIST_NUM_CLASSES = 62


@dataclass(frozen=True)
class TFFFEMNISTStatistics:
    """Validated sizes of an official TFF FEMNIST train/test pair."""

    num_clients: int
    num_train_examples: int
    num_test_examples: int


def _dataset_paths(data_path: Path) -> tuple[Path, Path]:
    return data_path / TFF_FEMNIST_TRAIN_FILE, data_path / TFF_FEMNIST_TEST_FILE


def _client_ids(file: h5py.File) -> list[str]:
    if "examples" not in file or not isinstance(file["examples"], h5py.Group):
        raise ValueError("TFF FEMNIST HDF5 file is missing its 'examples' group")
    return sorted(file["examples"].keys())


def _validate_client_group(group: h5py.Group, client_id: str) -> int:
    if set(group.keys()) != {"label", "pixels"}:
        raise ValueError(f"TFF FEMNIST writer {client_id!r} must contain exactly 'label' and 'pixels'")
    labels = group["label"]
    pixels = group["pixels"]
    if labels.ndim != 1 or pixels.shape[1:] != (28, 28):
        raise ValueError(
            f"TFF FEMNIST writer {client_id!r} has invalid shapes: labels={labels.shape}, pixels={pixels.shape}"
        )
    if labels.shape[0] != pixels.shape[0]:
        raise ValueError(f"TFF FEMNIST writer {client_id!r} has different label and image counts")
    if labels.dtype.kind not in {"i", "u"} or pixels.dtype.kind != "f":
        raise TypeError(
            f"TFF FEMNIST writer {client_id!r} has invalid dtypes: labels={labels.dtype}, pixels={pixels.dtype}"
        )
    return int(labels.shape[0])


def validate_tff_femnist_data(
    data_path: Path,
    *,
    expected_num_clients: int = TFF_FEMNIST_NUM_CLIENTS,
    expected_train_examples: int = TFF_FEMNIST_NUM_TRAIN_EXAMPLES,
    expected_test_examples: int = TFF_FEMNIST_NUM_TEST_EXAMPLES,
) -> TFFFEMNISTStatistics:
    """Validate the official train/test split without reading all image values."""
    train_path, test_path = _dataset_paths(data_path)
    missing = [str(path) for path in (train_path, test_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing official TFF FEMNIST file(s): {missing}")

    with h5py.File(train_path, "r") as train_file, h5py.File(test_path, "r") as test_file:
        train_ids = _client_ids(train_file)
        test_ids = _client_ids(test_file)
        if train_ids != test_ids:
            raise ValueError("TFF FEMNIST train and test writer IDs do not match")
        if len(train_ids) != expected_num_clients:
            raise ValueError(f"Expected {expected_num_clients} TFF FEMNIST writers, found {len(train_ids)}")

        train_examples = sum(
            _validate_client_group(train_file["examples"][client_id], client_id) for client_id in train_ids
        )
        test_examples = sum(
            _validate_client_group(test_file["examples"][client_id], client_id) for client_id in test_ids
        )

    if train_examples != expected_train_examples:
        raise ValueError(f"Expected {expected_train_examples} TFF FEMNIST training examples, found {train_examples}")
    if test_examples != expected_test_examples:
        raise ValueError(f"Expected {expected_test_examples} TFF FEMNIST test examples, found {test_examples}")
    return TFFFEMNISTStatistics(len(train_ids), train_examples, test_examples)


def get_tff_femnist_writer_ids(data_path: Path) -> list[str]:
    """Return the stable logical-client order used by the paper experiment."""
    train_path, _ = _dataset_paths(data_path)
    if not train_path.is_file():
        raise FileNotFoundError(f"Official TFF FEMNIST training file not found: {train_path}")
    with h5py.File(train_path, "r") as train_file:
        return _client_ids(train_file)


def load_tff_femnist_client_data(
    data_path: Path,
    logical_client_id: int,
    batch_size: int,
    *,
    shuffle_seed: int,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, dict[str, int]]:
    """Load one complete official TFF writer training partition."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    writer_ids = get_tff_femnist_writer_ids(data_path)
    if not 0 <= logical_client_id < len(writer_ids):
        raise ValueError(f"logical_client_id must be in [0, {len(writer_ids)}), got {logical_client_id}")

    writer_id = writer_ids[logical_client_id]
    train_path, _ = _dataset_paths(data_path)
    with h5py.File(train_path, "r") as train_file:
        group = train_file["examples"][writer_id]
        _validate_client_group(group, writer_id)
        pixels = np.asarray(group["pixels"], dtype=np.float32)
        labels = np.asarray(group["label"], dtype=np.int64)

    inputs = torch.from_numpy(pixels).unsqueeze(1)
    targets = torch.from_numpy(labels)
    if not torch.isfinite(inputs).all() or torch.any(inputs < 0) or torch.any(inputs > 1):
        raise ValueError(f"TFF FEMNIST writer {writer_id!r} has pixels outside [0, 1]")
    if torch.any(targets < 0) or torch.any(targets >= TFF_FEMNIST_NUM_CLASSES):
        raise ValueError(f"TFF FEMNIST writer {writer_id!r} has labels outside [0, 62)")

    train_dataset = TensorDataset(inputs, targets)
    generator = torch.Generator().manual_seed(shuffle_seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    # The paper does not split client training data. Evaluation is centralized on the official test split.
    empty_validation = TensorDataset(torch.empty((0, 1, 28, 28)), torch.empty((0,), dtype=torch.int64))
    validation_loader = DataLoader(empty_validation, batch_size=batch_size, num_workers=0)
    return train_loader, validation_loader, {"train_set": len(train_dataset), "validation_set": 0}


def load_tff_femnist_central_test_data(data_path: Path) -> TensorDataset:
    """Materialize the official centralized test split once in the server process."""
    _, test_path = _dataset_paths(data_path)
    if not test_path.is_file():
        raise FileNotFoundError(f"Official TFF FEMNIST test file not found: {test_path}")

    pixel_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    with h5py.File(test_path, "r") as test_file:
        for writer_id in _client_ids(test_file):
            group = test_file["examples"][writer_id]
            _validate_client_group(group, writer_id)
            pixel_parts.append(np.asarray(group["pixels"], dtype=np.float32))
            label_parts.append(np.asarray(group["label"], dtype=np.int64))

    pixels = np.concatenate(pixel_parts, axis=0)
    labels = np.concatenate(label_parts, axis=0)
    inputs = torch.from_numpy(pixels).unsqueeze(1)
    targets = torch.from_numpy(labels)
    if not torch.isfinite(inputs).all() or torch.any(inputs < 0) or torch.any(inputs > 1):
        raise ValueError("The centralized TFF FEMNIST test set has pixels outside [0, 1]")
    if torch.any(targets < 0) or torch.any(targets >= TFF_FEMNIST_NUM_CLASSES):
        raise ValueError("The centralized TFF FEMNIST test set has labels outside [0, 62)")
    return TensorDataset(inputs, targets)


class TFFFEMNISTCentralEvaluator:
    """Evaluate every global model on the official test set and report the paper's final-100 metric."""

    def __init__(
        self,
        *,
        model: nn.Module,
        data_path: Path,
        checkpoint_and_state_module: BaseServerCheckpointAndStateModule,
        total_rounds: int,
        batch_size: int = 64,
        final_average_rounds: int = 100,
        num_workers: int = 0,
        device: torch.device | None = None,
    ) -> None:
        if total_rounds <= 0:
            raise ValueError("total_rounds must be positive")
        if not 0 < final_average_rounds <= total_rounds:
            raise ValueError("final_average_rounds must be in [1, total_rounds]")
        if batch_size <= 0 or num_workers < 0:
            raise ValueError("central evaluation batch_size must be positive and num_workers non-negative")

        self.model = model
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        self.parameter_exchanger = FullParameterExchanger()
        self.checkpoint_and_state_module = checkpoint_and_state_module
        self.total_rounds = total_rounds
        self.final_average_rounds = final_average_rounds
        self.test_dataset = load_tff_femnist_central_test_data(data_path)
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
        self.criterion = CrossEntropyLoss(reduction="sum")
        self.accuracy_by_round: dict[int, float] = {}
        model_checkpointers = checkpoint_and_state_module.model_checkpointers
        if not model_checkpointers:
            raise ValueError("Central paper evaluation requires at least one model checkpointer")
        checkpoint_path = Path(str(model_checkpointers[0].checkpoint_path))
        self.output_dir = checkpoint_path.parent
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "central_test_metrics.csv"
        self.summary_path = self.output_dir / "paper_utility_summary.json"
        if self.metrics_path.exists() and self.metrics_path.stat().st_size > 0:
            raise FileExistsError(f"Refusing to append a new experiment to existing metrics: {self.metrics_path}")

    def _write_metrics(self, record: dict[str, float | int]) -> None:
        write_header = not self.metrics_path.exists() or self.metrics_path.stat().st_size == 0
        with self.metrics_path.open("a", encoding="utf-8", newline="") as metrics_file:
            writer = csv.DictWriter(metrics_file, fieldnames=list(record))
            if write_header:
                writer.writeheader()
            writer.writerow(record)

    def _write_final_summary(self, final_accuracy: float) -> float:
        first_round = self.total_rounds - self.final_average_rounds + 1
        required_rounds = list(range(first_round, self.total_rounds + 1))
        missing_rounds = [
            round_number for round_number in required_rounds if round_number not in self.accuracy_by_round
        ]
        if missing_rounds:
            raise RuntimeError(f"Cannot compute paper final-round average; missing evaluations for {missing_rounds}")
        accuracies = [self.accuracy_by_round[round_number] for round_number in required_rounds]
        mean_accuracy = math.fsum(accuracies) / len(accuracies)
        summary = {
            "metric": "central_test_accuracy",
            "averaging_round_start": first_round,
            "averaging_round_end": self.total_rounds,
            "averaging_round_count": self.final_average_rounds,
            "mean_accuracy": mean_accuracy,
            "final_round_accuracy": final_accuracy,
            "minimum_accuracy": min(accuracies),
            "maximum_accuracy": max(accuracies),
            "num_test_examples": len(self.test_dataset),
        }
        temporary_path = self.summary_path.with_suffix(".json.tmp")
        with temporary_path.open("w", encoding="utf-8") as summary_file:
            json.dump(summary, summary_file, indent=2, sort_keys=True)
            summary_file.write("\n")
        temporary_path.replace(self.summary_path)
        return mean_accuracy

    def __call__(
        self,
        server_round: int,
        parameters: NDArrays,
        config: dict[str, Scalar],
    ) -> tuple[float, dict[str, Scalar]]:
        """Match Flower's centralized evaluation callback interface."""
        del config
        if not 0 <= server_round <= self.total_rounds:
            raise ValueError(f"server_round must be in [0, {self.total_rounds}], got {server_round}")
        self.parameter_exchanger.pull_parameters(parameters, self.model)
        self.model.to(self.device)
        self.model.eval()

        start_time = time.perf_counter()
        total_loss = 0.0
        total_correct = 0
        total_examples = 0
        with torch.inference_mode():
            for inputs, targets in self.test_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                logits = self.model(inputs)
                total_loss += float(self.criterion(logits, targets).item())
                total_correct += int((torch.argmax(logits, dim=1) == targets).sum().item())
                total_examples += int(targets.numel())

        if total_examples != len(self.test_dataset) or total_examples <= 0:
            raise RuntimeError(
                f"Central evaluation processed {total_examples} examples, expected {len(self.test_dataset)}"
            )
        loss = total_loss / total_examples
        accuracy = total_correct / total_examples
        if not math.isfinite(loss) or not math.isfinite(accuracy):
            raise ValueError("Central TFF FEMNIST evaluation produced non-finite metrics")
        elapsed_seconds = time.perf_counter() - start_time
        self.accuracy_by_round[server_round] = accuracy
        self._write_metrics(
            {
                "round": server_round,
                "loss": loss,
                "accuracy": accuracy,
                "num_examples": total_examples,
                "elapsed_seconds": elapsed_seconds,
            }
        )

        metrics: dict[str, Scalar] = {
            "central_test_accuracy": accuracy,
            "central_test_num_examples": total_examples,
            "central_test_elapsed_seconds": elapsed_seconds,
        }
        if server_round > 0:
            self.checkpoint_and_state_module.maybe_checkpoint(
                ndarrays_to_parameters(parameters),
                loss,
                metrics,
            )
        if server_round == self.total_rounds:
            mean_accuracy = self._write_final_summary(accuracy)
            metrics["central_test_accuracy_last_100_mean"] = mean_accuracy
            log(
                INFO,
                f"Paper FEMNIST utility: mean centralized test accuracy over rounds "
                f"{self.total_rounds - self.final_average_rounds + 1}-{self.total_rounds} is {mean_accuracy:.8f}",
            )
        return loss, metrics
