import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from examples.ddgm_examples.server import derive_mechanism_config, validate_paper_femnist_config
from examples.ddgm_examples.tff_femnist import (
    TFFFEMNISTCentralEvaluator,
    load_tff_femnist_central_test_data,
    load_tff_femnist_client_data,
    validate_tff_femnist_data,
)
from examples.models.cnn_model import FEMnistNet
from fl4health.checkpointing.checkpointer import LatestTorchModuleCheckpointer
from fl4health.checkpointing.server_module import BaseServerCheckpointAndStateModule
from fl4health.parameter_exchange.full_exchanger import FullParameterExchanger
from fl4health.utils.config import load_config


def _write_hdf5(path: Path, clients: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    with h5py.File(path, "w") as output_file:
        examples = output_file.create_group("examples")
        for client_id, (pixels, labels) in clients.items():
            writer = examples.create_group(client_id)
            writer.create_dataset("pixels", data=pixels.astype(np.float32))
            writer.create_dataset("label", data=labels.astype(np.int32))


@pytest.fixture
def tiny_tff_femnist(tmp_path: Path) -> Path:
    train_clients = {
        "writer-b": (np.full((2, 28, 28), 0.5), np.array([2, 3])),
        "writer-a": (np.stack([np.zeros((28, 28)), np.ones((28, 28))]), np.array([0, 1])),
    }
    test_clients = {
        "writer-b": (np.full((1, 28, 28), 0.25), np.array([1])),
        "writer-a": (np.stack([np.zeros((28, 28)), np.ones((28, 28))]), np.array([0, 1])),
    }
    _write_hdf5(tmp_path / "fed_emnist_train.h5", train_clients)
    _write_hdf5(tmp_path / "fed_emnist_test.h5", test_clients)
    return tmp_path


def test_official_tff_data_validation_and_logical_writer_mapping(tiny_tff_femnist: Path) -> None:
    statistics = validate_tff_femnist_data(
        tiny_tff_femnist,
        expected_num_clients=2,
        expected_train_examples=4,
        expected_test_examples=3,
    )
    assert statistics.num_clients == 2
    assert statistics.num_train_examples == 4
    assert statistics.num_test_examples == 3

    train_loader, validation_loader, sizes = load_tff_femnist_client_data(
        tiny_tff_femnist,
        logical_client_id=0,
        batch_size=2,
        shuffle_seed=42,
    )
    assert sizes == {"train_set": 2, "validation_set": 0}
    assert isinstance(validation_loader.dataset, TensorDataset) and len(validation_loader.dataset) == 0
    assert train_loader.dataset.tensors[0].shape == (2, 1, 28, 28)  # type: ignore[attr-defined]
    # Sorted writer IDs make logical writer 0 map to writer-a, whose pixels are all zero or all one.
    assert set(train_loader.dataset.tensors[1].tolist()) == {0, 1}  # type: ignore[attr-defined]

    with pytest.raises(ValueError, match="logical_client_id"):
        load_tff_femnist_client_data(tiny_tff_femnist, 2, 2, shuffle_seed=42)


def test_central_test_loader_and_final_utility_summary(tiny_tff_femnist: Path, tmp_path: Path) -> None:
    dataset = load_tff_femnist_central_test_data(tiny_tff_femnist)
    assert dataset.tensors[0].shape == (3, 1, 28, 28)
    assert dataset.tensors[1].tolist() == [0, 1, 1]

    model = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 2))
    with torch.no_grad():
        model[1].weight.zero_()
        model[1].bias.zero_()
    exchanger = FullParameterExchanger()
    checkpoint_module = BaseServerCheckpointAndStateModule(
        model=model,
        parameter_exchanger=exchanger,
        model_checkpointers=LatestTorchModuleCheckpointer(str(tmp_path), "latest.pkl"),
    )
    evaluator = TFFFEMNISTCentralEvaluator(
        model=model,
        data_path=tiny_tff_femnist,
        checkpoint_and_state_module=checkpoint_module,
        total_rounds=2,
        batch_size=2,
        final_average_rounds=2,
    )
    parameters = exchanger.push_parameters(model)
    loss_1, metrics_1 = evaluator(1, parameters, {})
    loss_2, metrics_2 = evaluator(2, parameters, {})

    assert loss_1 == pytest.approx(math.log(2))
    assert loss_2 == pytest.approx(math.log(2))
    assert metrics_1["central_test_accuracy"] == pytest.approx(1 / 3)
    assert metrics_2["central_test_accuracy_last_100_mean"] == pytest.approx(1 / 3)
    assert (tmp_path / "latest.pkl").is_file()
    summary = json.loads((tmp_path / "paper_utility_summary.json").read_text(encoding="utf-8"))
    assert summary["averaging_round_start"] == 1
    assert summary["averaging_round_end"] == 2
    assert summary["mean_accuracy"] == pytest.approx(1 / 3)


def test_reference_femnist_initialization_is_deterministic_glorot_with_zero_biases() -> None:
    first = FEMnistNet(reference_initialization=True, initialization_seed=0)
    second = FEMnistNet(reference_initialization=True, initialization_seed=0)
    assert sum(parameter.numel() for parameter in first.parameters()) == 1_018_174
    assert all(
        torch.equal(first_value, second_value)
        for first_value, second_value in zip(first.parameters(), second.parameters())
    )
    layers = (first.conv1, first.conv2, first.fc1, first.fc2)
    assert all(layer.bias is not None and torch.count_nonzero(layer.bias).item() == 0 for layer in layers)


def test_paper_config_is_locked_to_the_selected_reference_condition() -> None:
    config = load_config("examples/ddgm_examples/paper_femnist_config.yaml")
    validate_paper_femnist_config(config)

    config["k_stddevs"] = 4
    with pytest.raises(ValueError, match="k_stddevs=3"):
        validate_paper_femnist_config(config)


def test_paper_config_calibrates_independent_and_fixed_size_sampling() -> None:
    config = load_config("examples/ddgm_examples/paper_femnist_config.yaml")
    model = FEMnistNet()
    mechanism = derive_mechanism_config(config, model)
    assert mechanism["poisson_sampling"] is True
    assert mechanism["debug_mode"] is False
    assert "logical_sampling_seed" not in mechanism
    assert mechanism["n_server_rounds"] == 1500
    assert mechanism["sampling_ratio"] == 100 / 3400
    assert 9.99998 < mechanism["calibrated_epsilon"] <= 10.0
    assert mechanism["local_noise_stddev"] == pytest.approx(0.00267944, abs=1e-8)
    assert mechanism["granularity"] == pytest.approx(2.46772e-6, abs=1e-11)
    fixed = derive_mechanism_config({**config, "poisson_sampling": False}, model)
    assert fixed["local_noise_stddev"] == pytest.approx(0.00768047, abs=1e-7)
    assert 9.99998 < fixed["calibrated_epsilon"] <= 10.0
    with pytest.raises(ValueError, match="logical_sampling_seed"):
        derive_mechanism_config({**config, "logical_sampling_seed": 42}, model)
    with pytest.raises(ValueError, match="debug_mode"):
        derive_mechanism_config({**config, "debug_mode": "false"}, model)
    with pytest.raises(ValueError, match="poisson_sampling"):
        derive_mechanism_config({**config, "poisson_sampling": "false"}, model)
    with pytest.raises(ValueError, match="Poisson"):
        derive_mechanism_config({**config, "n_worker_clients": 101}, model)
    with pytest.raises(ValueError, match="Poisson"):
        derive_mechanism_config({**config, "debug_mode": True}, model)
    assert load_config("examples/ddgm_examples/config.yaml")["debug_mode"] is False
