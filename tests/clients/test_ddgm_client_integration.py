from pathlib import Path

import numpy as np
import pytest
import torch
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.common.typing import Config
from flwr.server.client_proxy import ClientProxy
from torch import nn
from torch.nn.modules.loss import _Loss
from torch.nn.utils import vector_to_parameters
from torch.optim import SGD, Optimizer
from torch.utils.data import DataLoader, TensorDataset

from examples.ddgm_examples.client import ExampleDDGMClient
from fl4health.clients import ddgm_client as ddgm_client_module
from fl4health.clients.ddgm_client import DDGMClient
from fl4health.privacy_mechanisms.discrete_gaussian_mechanism import fwht
from fl4health.security.ddgm_secure_aggregation import (
    SECAGG_ASSIGNMENT_SALT_KEY,
    SECAGG_ATTESTATIONS_KEY,
    SECAGG_COHORT_DIGEST_KEY,
    SECAGG_COHORT_SIZE_KEY,
    SECAGG_EXPERIMENT_KEY,
    SECAGG_NEIGHBOR_COUNT_KEY,
    SECAGG_PARTICIPANT_KEY,
    SECAGG_ROSTER_KEY,
    SECAGG_ROUND_KEY,
    SECAGG_SESSION_KEY,
    SECAGG_STAGE_ATTEST,
    SECAGG_STAGE_COLLECT,
    SECAGG_STAGE_KEY,
    SECAGG_STAGE_SETUP,
    DDGMSecureAggregationError,
    ParticipantPublicKeys,
    aggregate_masked_vectors,
    compute_cohort_digest,
    serialize_attestations,
    serialize_roster,
)
from fl4health.strategies.ddgm_strategy import DDGMStrategy
from fl4health.utils.parameter_extraction import get_all_model_parameters
from tests.test_utils.custom_client_proxy import CustomClientProxy


class TinyDDGMClient(DDGMClient):
    def get_model(self, config: Config) -> nn.Module:
        return nn.Linear(2, 1, bias=False)

    def get_criterion(self, config: Config) -> _Loss:
        return nn.MSELoss()

    def get_optimizer(self, config: Config) -> Optimizer:
        return SGD(self.model.parameters(), lr=0.1)

    def get_data_loaders(self, config: Config) -> tuple[DataLoader, DataLoader]:
        dataset = TensorDataset(torch.zeros((2, 2)), torch.zeros((2, 1)))
        loader = DataLoader(dataset, batch_size=1)
        return loader, loader


def test_reusable_example_worker_switches_and_validates_logical_writer() -> None:
    client = ExampleDDGMClient(
        data_path=Path("/tmp"),
        metrics=[],
        device=torch.device("cpu"),
        client_number=0,
        privacy_settings={"dataset": "femnist", "clipping_object": "diff_params"},
    )
    client.initialized = True

    assert client._select_logical_writer({"logical_client_id": 4, "logical_population_size": 10}) == 4
    assert client.client_number == 4
    assert not client.initialized

    with pytest.raises(ValueError, match="outside"):
        client._select_logical_writer({"logical_client_id": 10, "logical_population_size": 10})
    with pytest.raises(ValueError, match="integer"):
        client._select_logical_writer({"logical_client_id": True, "logical_population_size": 10})


def test_evaluation_does_not_require_fit_only_mechanism_config() -> None:
    model = nn.Linear(2, 1, bias=False)
    client = TinyDDGMClient(
        data_path=Path("/tmp"),
        metrics=[],
        device=torch.device("cpu"),
        privacy_settings={"clipping_object": "diff_params", "debug_mode": True},
    )

    with pytest.raises(DDGMSecureAggregationError, match="centralized"):
        client.evaluate([], {"debug_mode": False})
    loss, num_examples, _ = client.evaluate(
        parameters_to_ndarrays(get_all_model_parameters(model)),
        {"batch_size": 1, "current_server_round": 1, "debug_mode": True},
    )

    assert loss == pytest.approx(0.0)
    assert num_examples == 2


def make_client_payload(
    initial_parameters: list[np.ndarray],
    transformed_integer_update: torch.Tensor,
    config: Config,
    expected_integer_noise: torch.Tensor | None = None,
) -> tuple[list[np.ndarray], torch.Tensor]:
    client = TinyDDGMClient(
        data_path=Path("/tmp"),
        metrics=[],
        device=torch.device("cpu"),
        privacy_settings={"clipping_object": "diff_params", "debug_mode": True},
    )
    client.setup_client(config)
    client.set_parameters(initial_parameters, config, fitting_round=True)
    assert client.model is not None and client.sign_vector is not None
    expected_update = float(config["granularity"]) * client.sign_vector * fwht(transformed_integer_update)
    global_vector = torch.nn.utils.parameters_to_vector(client.model.parameters()).detach()
    vector_to_parameters(global_vector - expected_update, client.model.parameters())
    client.update_after_train(0, {}, config)
    assert client.ddgm_returned_vector is not None and client.ground_truth_vector is not None
    assert client.ddgm_returned_vector.dtype == np.int64
    expected_encoded = transformed_integer_update
    if expected_integer_noise is not None:
        expected_encoded = expected_encoded + expected_integer_noise
    assert np.array_equal(
        client.ddgm_returned_vector,
        torch.remainder(expected_encoded, int(config["arithmetic_modulus"])).numpy(),
    )
    return [client.ddgm_returned_vector, client.ground_truth_vector], expected_update


def test_client_encoding_to_server_decoding_round_trip() -> None:
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.5, -0.25]]))
    initial_parameters_message = get_all_model_parameters(model)
    initial_arrays = parameters_to_ndarrays(initial_parameters_message)
    config: Config = {
        "batch_size": 1,
        "local_steps": 1,
        "current_server_round": 1,
        "enable_dp": False,
        "clipping_bound": 10.0,
        "granularity": 0.25,
        "local_noise_stddev": 0.0,
        "bias": 0.0,
        "arithmetic_modulus": 64,
        "expected_clients_per_round": 2,
        "hadamard_seed": 43,
        "model_dim": 2,
        "padded_model_dim": 2,
        "debug_mode": True,
    }
    payload_1, update_1 = make_client_payload(initial_arrays, torch.tensor([1, 2]), config)
    payload_2, update_2 = make_client_payload(initial_arrays, torch.tensor([-2, 1]), config)

    strategy = DDGMStrategy(
        server_model=model,
        expected_clients_per_round=2,
        min_available_clients=2,
        initial_parameters=initial_parameters_message,
        server_momentum=0.0,
        ddgm_config={
            "enable_dp": False,
            "clipping_bound": 10.0,
            "granularity": 0.25,
            "local_noise_stddev": 0.0,
            "bias": 0.0,
            "model_dim": 2,
            "padded_model_dim": 2,
            "global_lr": 1.0,
            "arithmetic_modulus": 64,
            "sign_vector_seed": 42,
            "debug_mode": True,
        },
    )
    fit_results: list[tuple[ClientProxy, FitRes]] = [
        (
            CustomClientProxy("one"),
            FitRes(Status(Code.OK, ""), ndarrays_to_parameters(payload_1), 1, {}),
        ),
        (
            CustomClientProxy("two"),
            FitRes(Status(Code.OK, ""), ndarrays_to_parameters(payload_2), 1000, {}),
        ),
    ]
    parameters, _ = strategy.aggregate_fit(1, fit_results, [])
    assert parameters is not None
    updated_vector = torch.from_numpy(parameters_to_ndarrays(parameters)[0]).reshape(-1).to(torch.float64)
    expected_vector = torch.tensor([0.5, -0.25], dtype=torch.float64) - (update_1 + update_2) / 2
    assert torch.allclose(updated_vector, expected_vector, atol=1e-7, rtol=1e-7)


def test_client_uses_per_client_sigma_over_gamma_as_discrete_noise_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = nn.Linear(2, 1, bias=False)
    initial_parameters = parameters_to_ndarrays(get_all_model_parameters(model))
    fixed_noise = torch.tensor([1, -1], dtype=torch.int64)
    observed_calls: list[tuple[int, float]] = []

    def fixed_sampler(dim: int, variance: float) -> np.ndarray:
        observed_calls.append((dim, variance))
        return fixed_noise.numpy()

    monkeypatch.setattr(ddgm_client_module, "generate_discrete_gaussian_vector", fixed_sampler)
    config: Config = {
        "batch_size": 1,
        "local_steps": 1,
        "current_server_round": 1,
        "enable_dp": True,
        "clipping_bound": 10.0,
        "granularity": 0.25,
        "local_noise_stddev": 0.5,
        "bias": 0.0,
        "arithmetic_modulus": 64,
        "expected_clients_per_round": 1,
        "hadamard_seed": 43,
        "model_dim": 2,
        "padded_model_dim": 2,
        "debug_mode": True,
    }
    transformed_update = torch.tensor([1, 2], dtype=torch.int64)
    payload, _ = make_client_payload(
        initial_parameters,
        transformed_update,
        config,
        expected_integer_noise=fixed_noise,
    )
    assert observed_calls == [(2, 4.0)]
    assert np.array_equal(payload[0], torch.remainder(transformed_update + fixed_noise, 64).numpy())


def test_client_secure_protocol_masks_an_exact_zero_sum_and_rejects_replay() -> None:  # noqa: PLR0914
    clients = [
        TinyDDGMClient(
            data_path=Path("/tmp"),
            metrics=[],
            device=torch.device("cpu"),
            privacy_settings={"clipping_object": "diff_params", "debug_mode": False},
        )
        for _ in range(2)
    ]
    model = nn.Linear(2, 1, bias=False)
    initial_arrays = parameters_to_ndarrays(get_all_model_parameters(model))
    base_config: Config = {
        "batch_size": 1,
        "local_steps": 1,
        "current_server_round": 1,
        "enable_dp": False,
        "clipping_bound": 10.0,
        "granularity": 0.25,
        "local_noise_stddev": 0.0,
        "bias": 0.0,
        "arithmetic_modulus": 2**16,
        "expected_clients_per_round": 2,
        "hadamard_seed": 43,
        "model_dim": 2,
        "padded_model_dim": 2,
        "debug_mode": False,
        SECAGG_EXPERIMENT_KEY: "experiment",
        SECAGG_ROUND_KEY: 1,
        SECAGG_SESSION_KEY: "session",
        SECAGG_COHORT_SIZE_KEY: 2,
    }

    setup_responses = []
    for participant_id, client in enumerate(clients, start=1):
        setup_config = {
            **base_config,
            SECAGG_STAGE_KEY: SECAGG_STAGE_SETUP,
            SECAGG_PARTICIPANT_KEY: participant_id,
        }
        setup_responses.append(client.fit([], setup_config))
    roster_payload = serialize_roster(
        [
            ParticipantPublicKeys(
                participant_id,
                setup_response[0][0].tobytes(),
                setup_response[0][1].tobytes(),
            )
            for participant_id, setup_response in enumerate(setup_responses, start=1)
        ]
    )
    digest = compute_cohort_digest(
        experiment_id="experiment",
        server_round=1,
        session_id="session",
        neighbor_count=1,
        roster_payload=roster_payload,
    )

    attestations = {}
    for participant_id, client in enumerate(clients, start=1):
        attest_config = {
            **base_config,
            SECAGG_STAGE_KEY: SECAGG_STAGE_ATTEST,
            SECAGG_PARTICIPANT_KEY: participant_id,
            SECAGG_ROSTER_KEY: roster_payload,
            SECAGG_COHORT_DIGEST_KEY: digest,
            SECAGG_NEIGHBOR_COUNT_KEY: 1,
        }
        response, _, _ = client.fit([], attest_config)
        attestations[participant_id] = response[0].tobytes()
    attestation_payload = serialize_attestations(attestations, cohort_size=2)

    masked_vectors = []
    collect_configs = []
    for participant_id, client in enumerate(clients, start=1):
        collect_config = {
            **base_config,
            SECAGG_STAGE_KEY: SECAGG_STAGE_COLLECT,
            SECAGG_PARTICIPANT_KEY: participant_id,
            SECAGG_COHORT_DIGEST_KEY: digest,
            SECAGG_ATTESTATIONS_KEY: attestation_payload,
        }
        collect_configs.append(collect_config)
        response, num_examples, metrics = client.fit(initial_arrays, collect_config)
        assert num_examples == 1
        assert metrics[SECAGG_STAGE_KEY] == SECAGG_STAGE_COLLECT
        assert response[0].dtype == np.uint16
        masked_vectors.append(response[0])

    assert np.array_equal(
        aggregate_masked_vectors(masked_vectors, expected_dimension=2),
        np.zeros(2, dtype=np.uint16),
    )
    with pytest.raises(DDGMSecureAggregationError, match="expected 'attest'"):
        clients[0].fit(initial_arrays, collect_configs[0])


def test_client_requires_secure_stage_when_debug_mode_is_off() -> None:
    client = TinyDDGMClient(
        data_path=Path("/tmp"),
        metrics=[],
        device=torch.device("cpu"),
        privacy_settings={"clipping_object": "diff_params", "debug_mode": False},
    )
    with pytest.raises(DDGMSecureAggregationError, match="cryptography is required"):
        client.fit([], {"debug_mode": False})
    for value in (True, "false", 1):
        with pytest.raises(DDGMSecureAggregationError, match="debug_mode"):
            client.fit([], {"debug_mode": value})
    assert not client.initialized
    with pytest.raises(DDGMSecureAggregationError, match="centralized"):
        client.evaluate([], {"debug_mode": True})
    assert client.get_properties({}) == {}
    assert client.get_parameters({}) == []


def test_ambiguous_local_debug_flag_is_rejected() -> None:
    with pytest.raises(DDGMSecureAggregationError, match="debug_mode"):
        TinyDDGMClient(Path("/tmp"), [], torch.device("cpu"), privacy_settings={"debug_mode": "false"})


def test_server_cannot_turn_off_locally_required_noise() -> None:
    client = TinyDDGMClient(Path("/tmp"), [], torch.device("cpu"), privacy_settings={"enable_dp": True})
    with pytest.raises(DDGMSecureAggregationError, match="locally required"):
        client.fit([], {SECAGG_STAGE_KEY: SECAGG_STAGE_SETUP, "enable_dp": False})
    assert client._secure_aggregation_state is None and not client.initialized


def test_poisson_client_pins_mode_and_public_partition_before_training() -> None:
    settings: Config = {"enable_dp": True, "poisson_sampling": True, "n_clients": 10, "n_worker_clients": 2}
    client = TinyDDGMClient(Path("/tmp"), [], torch.device("cpu"), privacy_settings=settings)
    config: Config = {
        SECAGG_STAGE_KEY: SECAGG_STAGE_SETUP,
        SECAGG_ROUND_KEY: 1,
        SECAGG_SESSION_KEY: "session",
        SECAGG_EXPERIMENT_KEY: "experiment",
        SECAGG_PARTICIPANT_KEY: 1,
        SECAGG_COHORT_SIZE_KEY: 2,
        "current_server_round": 1,
        "expected_clients_per_round": 2,
        "logical_population_size": 10,
        "enable_dp": True,
        "poisson_sampling": True,
    }
    with pytest.raises(DDGMSecureAggregationError, match="poisson_sampling"):
        client.fit([], {**config, "poisson_sampling": False})
    with pytest.raises(DDGMSecureAggregationError, match="population"):
        client.fit([], {**config, "logical_population_size": 9})
    client.fit([], config)
    config[SECAGG_STAGE_KEY] = SECAGG_STAGE_ATTEST
    with pytest.raises(DDGMSecureAggregationError, match="assignment changed"):
        client.fit([], {**config, "logical_population_size": 9})
    with pytest.raises(DDGMSecureAggregationError, match="forbids"):
        client.fit([], {**config, "logical_client_id": 0})
    assert not client.initialized


def test_assignment_cannot_change_after_setup() -> None:
    client = TinyDDGMClient(Path("/tmp"), [], torch.device("cpu"))
    config: Config = {
        SECAGG_STAGE_KEY: SECAGG_STAGE_SETUP,
        SECAGG_ROUND_KEY: 1,
        SECAGG_SESSION_KEY: "session",
        SECAGG_EXPERIMENT_KEY: "experiment",
        SECAGG_PARTICIPANT_KEY: 1,
        SECAGG_COHORT_SIZE_KEY: 2,
        SECAGG_ASSIGNMENT_SALT_KEY: bytes(32),
        "current_server_round": 1,
        "expected_clients_per_round": 2,
        "logical_client_id": 2,
        "logical_population_size": 7,
    }
    client.fit([], config)
    config[SECAGG_STAGE_KEY] = SECAGG_STAGE_ATTEST
    with pytest.raises(DDGMSecureAggregationError, match="assignment changed"):
        client.fit([], {**config, "logical_client_id": 3})
    with pytest.raises(DDGMSecureAggregationError, match="assignment changed"):
        client.fit([], {**config, SECAGG_ASSIGNMENT_SALT_KEY: bytes([1]) * 32})
    with pytest.raises(DDGMSecureAggregationError, match="training round"):
        client.fit([], {**config, "current_server_round": 2})
    with pytest.raises(DDGMSecureAggregationError, match="contributor count"):
        client.fit([], {**config, "expected_clients_per_round": 3})
