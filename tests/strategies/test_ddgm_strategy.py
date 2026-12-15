from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from flwr.common import Code, FitRes, Parameters, Status, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_proxy import ClientProxy
from torch import nn

from fl4health.privacy_mechanisms.discrete_gaussian_mechanism import fwht
from fl4health.privacy_mechanisms.slow_discrete_gaussian_mechanism import generate_random_sign_vector
from fl4health.strategies import ddgm_strategy
from fl4health.strategies.ddgm_strategy import DDGMStrategy
from fl4health.utils.parameter_extraction import get_all_model_parameters
from tests.test_utils.custom_client_proxy import CustomClientProxy


class FixedClientManager:
    def __init__(self, clients: list[CustomClientProxy]) -> None:
        self.clients = clients

    def num_available(self) -> int:
        return len(self.clients)

    def sample(self, num_clients: int, min_num_clients: int) -> list[CustomClientProxy]:
        assert min_num_clients <= len(self.clients)
        return self.clients[:num_clients]


def make_strategy(
    *,
    expected_clients: int = 2,
    debug_mode: bool = True,
    modulus: int = 64,
    population_size: int | None = None,
    physical_workers: int | None = None,
    enable_dp: bool = False,
) -> DDGMStrategy:
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.5, -0.25]]))
    config = {
        "enable_dp": enable_dp,
        "clipping_bound": 10.0,
        "granularity": 0.25,
        "local_noise_stddev": 0.5 if enable_dp else 0.0,
        "bias": 0.0,
        "model_dim": 2,
        "padded_model_dim": 2,
        "global_lr": 1.0,
        "arithmetic_modulus": modulus,
        "sign_vector_seed": 42,
        "debug_mode": debug_mode,
    }
    if population_size is not None:
        assert physical_workers is not None
        config.update(
            {
                "population_size": population_size,
                "physical_worker_count": physical_workers,
                "virtual_client_sampling": physical_workers < population_size,
                "federated_evaluation_interval": 1,
            }
        )
        if debug_mode:
            config["logical_sampling_seed"] = 1234
    min_available_clients = physical_workers if physical_workers is not None else expected_clients
    return DDGMStrategy(
        server_model=model,
        expected_clients_per_round=expected_clients,
        min_available_clients=min_available_clients,
        initial_parameters=get_all_model_parameters(model),
        server_momentum=0.0,
        ddgm_config=config,
    )


def make_fit_res(
    modular_vector: np.ndarray,
    debug_vector: np.ndarray,
    num_examples: int,
    metrics: dict | None = None,
) -> FitRes:
    return FitRes(
        status=Status(Code.OK, ""),
        parameters=ndarrays_to_parameters([modular_vector, debug_vector]),
        num_examples=num_examples,
        metrics=metrics or {},
    )


def test_private_sampling_uses_the_whole_physical_population(monkeypatch: pytest.MonkeyPatch) -> None:
    strategy = make_strategy(debug_mode=False, population_size=5, physical_workers=5, enable_dp=True)
    clients = [CustomClientProxy(str(index)) for index in range(5)]
    manager = FixedClientManager(clients)
    private_rng = Mock()
    private_rng.sample.return_value = clients[-2:]
    monkeypatch.setattr(ddgm_strategy.secrets, "SystemRandom", lambda: private_rng)
    parameters = get_all_model_parameters(strategy.server_model)
    instructions = strategy.configure_fit(1, parameters, manager)  # type: ignore[arg-type]
    private_rng.sample.assert_called_once_with(clients, 2)
    assert [client.cid for client, _ in instructions] == ["3", "4"]
    clients.append(CustomClientProxy("extra"))
    with pytest.raises(RuntimeError, match="distinct population"):
        strategy.configure_fit(2, parameters, manager)  # type: ignore[arg-type]


def test_virtual_workers_receive_unique_reproducible_logical_writer_assignments() -> None:
    strategy = make_strategy(expected_clients=2, population_size=7, physical_workers=2)
    clients = [CustomClientProxy("worker-0"), CustomClientProxy("worker-1")]
    manager = FixedClientManager(clients)
    parameters: Parameters = get_all_model_parameters(strategy.server_model)

    first = strategy.configure_fit(1, parameters, manager)  # type: ignore[arg-type]
    first_ids = [int(instruction.config["logical_client_id"]) for _, instruction in first]
    assert len(set(first_ids)) == 2
    assert all(0 <= logical_id < 7 for logical_id in first_ids)
    assert all(instruction.config["logical_population_size"] == 7 for _, instruction in first)

    repeated_strategy = make_strategy(expected_clients=2, population_size=7, physical_workers=2)
    repeated = repeated_strategy.configure_fit(1, parameters, manager)  # type: ignore[arg-type]
    assert [instruction.config["logical_client_id"] for _, instruction in repeated] == first_ids

    second = strategy.configure_fit(2, parameters, manager)  # type: ignore[arg-type]
    assert [instruction.config["logical_client_id"] for _, instruction in second] != first_ids


@pytest.mark.parametrize("population_size", [2, 7])
def test_debug_evaluation_requires_explicit_server_opt_in(population_size: int) -> None:
    strategy = make_strategy(population_size=population_size, physical_workers=2)
    strategy.fraction_evaluate = 1.0
    manager = FixedClientManager([CustomClientProxy("worker-0"), CustomClientProxy("worker-1")])
    parameters = get_all_model_parameters(strategy.server_model)
    instructions = strategy.configure_evaluate(1, parameters, manager)  # type: ignore[arg-type]
    assert len(instructions) == 2
    assert all(ins.config["debug_mode"] is True for _, ins in instructions)


def test_virtual_aggregation_rejects_wrong_logical_writer_submission() -> None:
    strategy = make_strategy(expected_clients=2, population_size=7, physical_workers=2)
    clients = [CustomClientProxy("worker-0"), CustomClientProxy("worker-1")]
    manager = FixedClientManager(clients)
    parameters = get_all_model_parameters(strategy.server_model)
    instructions = strategy.configure_fit(1, parameters, manager)  # type: ignore[arg-type]
    expected_ids = [int(instruction.config["logical_client_id"]) for _, instruction in instructions]
    modular = np.zeros(2, dtype=np.int64)
    debug = np.zeros(2, dtype=np.float64)
    results: list[tuple[ClientProxy, FitRes]] = [
        (clients[0], make_fit_res(modular, debug, 1, {"logical_client_id": expected_ids[0]})),
        (clients[1], make_fit_res(modular, debug, 1, {"logical_client_id": expected_ids[1] + 1})),
    ]

    with pytest.raises(RuntimeError, match="reported logical writer"):
        strategy.aggregate_fit(1, results, [])


def test_virtual_aggregation_accepts_the_assigned_distinct_logical_writers() -> None:
    strategy = make_strategy(expected_clients=2, population_size=7, physical_workers=2)
    clients = [CustomClientProxy("worker-0"), CustomClientProxy("worker-1")]
    manager = FixedClientManager(clients)
    parameters = get_all_model_parameters(strategy.server_model)
    instructions = strategy.configure_fit(1, parameters, manager)  # type: ignore[arg-type]
    expected_ids = [int(instruction.config["logical_client_id"]) for _, instruction in instructions]
    modular = np.zeros(2, dtype=np.int64)
    debug = np.zeros(2, dtype=np.float64)
    results: list[tuple[ClientProxy, FitRes]] = [
        (clients[0], make_fit_res(modular, debug, 1, {"logical_client_id": expected_ids[0]})),
        (clients[1], make_fit_res(modular, debug, 1, {"logical_client_id": expected_ids[1]})),
    ]

    aggregated_parameters, metrics = strategy.aggregate_fit(1, results, [])
    assert aggregated_parameters is not None
    assert metrics["ddgm_num_contributors"] == 2
    assert "logical_client_id" not in metrics


def test_modular_sum_is_exact_near_int64_limit() -> None:
    modulus = 2**62
    strategy = make_strategy(modulus=modulus)
    first = torch.tensor([modulus - 1, modulus - 1], dtype=torch.int64)
    second = torch.tensor([modulus - 1, 2], dtype=torch.int64)
    assert torch.equal(strategy.aggregate_modular_sum([first, second]), torch.tensor([modulus - 2, 1]))
    with pytest.raises(TypeError):
        strategy.aggregate_modular_sum([first.to(torch.float64)])
    with pytest.raises(ValueError):
        strategy.aggregate_modular_sum([torch.tensor([modulus, 0], dtype=torch.int64)])


def test_decode_and_model_update_are_uniform_not_sample_weighted() -> None:
    strategy = make_strategy()
    server_round = 1
    signs = generate_random_sign_vector(2, seed=43)
    transformed_1 = torch.tensor([1, 2], dtype=torch.int64)
    transformed_2 = torch.tensor([-2, 1], dtype=torch.int64)
    update_1 = 0.25 * signs * fwht(transformed_1)
    update_2 = 0.25 * signs * fwht(transformed_2)
    expected_average = (update_1 + update_2) / 2

    result_1 = make_fit_res(
        torch.remainder(transformed_1, 64).numpy(),
        update_1.numpy(),
        num_examples=1,
    )
    result_2 = make_fit_res(
        torch.remainder(transformed_2, 64).numpy(),
        update_2.numpy(),
        num_examples=10_000,
    )
    initial = torch.tensor([0.5, -0.25], dtype=torch.float64)
    parameters, metrics = strategy.aggregate_fit(
        server_round,
        [(CustomClientProxy("one"), result_1), (CustomClientProxy("two"), result_2)],
        [],
    )
    assert parameters is not None
    updated = torch.from_numpy(parameters_to_ndarrays(parameters)[0]).reshape(-1).to(torch.float64)
    assert torch.allclose(updated, initial - expected_average, atol=1e-7, rtol=1e-7)
    assert metrics["ddgm_num_contributors"] == 2


def test_aggregation_fails_closed_on_missing_failed_or_duplicate_clients() -> None:
    strategy = make_strategy()
    modular = np.zeros(2, dtype=np.int64)
    debug = np.zeros(2, dtype=np.float64)
    result = make_fit_res(modular, debug, 1)
    with pytest.raises(RuntimeError, match="expected exactly 2"):
        strategy.aggregate_fit(1, [(CustomClientProxy("one"), result)], [])

    parameters, metrics = strategy.aggregate_fit(
        1,
        [(CustomClientProxy("one"), result), (CustomClientProxy("two"), result)],
        [RuntimeError("dropout")],
    )
    assert parameters is None and metrics == {}

    with pytest.raises(RuntimeError, match="duplicate"):
        strategy.aggregate_fit(
            1,
            [(CustomClientProxy("same"), result), (CustomClientProxy("same"), result)],
            [],
        )


def test_strategy_rejects_weighting_and_failure_acceptance() -> None:
    model = nn.Linear(2, 1, bias=False)
    config = {
        "enable_dp": False,
        "clipping_bound": 10.0,
        "granularity": 1.0,
        "local_noise_stddev": 0.0,
        "bias": 0.0,
        "model_dim": 2,
        "padded_model_dim": 2,
        "global_lr": 1.0,
        "arithmetic_modulus": 64,
        "sign_vector_seed": 42,
    }
    common: dict[str, Any] = {
        "server_model": model,
        "expected_clients_per_round": 2,
        "initial_parameters": get_all_model_parameters(model),
        "ddgm_config": config,
    }
    with pytest.raises(ValueError, match="weighting"):
        DDGMStrategy(**common, weighted_aggregation=True)
    with pytest.raises(ValueError, match="accept_failures"):
        DDGMStrategy(**common, accept_failures=True)


def test_secure_aggregate_only_boundary_matches_debug_oracle() -> None:
    strategy = make_strategy(debug_mode=False, modulus=2**16)
    server_round = 1
    transformed_1 = torch.tensor([1, 2], dtype=torch.int64)
    transformed_2 = torch.tensor([-2, 1], dtype=torch.int64)
    modular_sum = torch.remainder(transformed_1 + transformed_2, 2**16).numpy().astype(np.uint16)
    empty_parameters = ndarrays_to_parameters([])
    results: list[tuple[ClientProxy, FitRes]] = [
        (
            CustomClientProxy("one"),
            FitRes(Status(Code.OK, ""), empty_parameters, 1, {}),
        ),
        (
            CustomClientProxy("two"),
            FitRes(Status(Code.OK, ""), empty_parameters, 10_000, {}),
        ),
    ]

    parameters, metrics = strategy.aggregate_secure_fit(server_round, modular_sum, results)

    assert parameters is not None
    signs = generate_random_sign_vector(2, seed=43)
    expected_average = (0.25 * signs * fwht(transformed_1) + 0.25 * signs * fwht(transformed_2)) / 2
    updated = torch.from_numpy(parameters_to_ndarrays(parameters)[0]).reshape(-1).to(torch.float64)
    assert torch.allclose(updated, torch.tensor([0.5, -0.25], dtype=torch.float64) - expected_average, atol=1e-7)
    assert metrics["ddgm_secure_aggregation"] is True


def test_production_strategy_rejects_individual_plaintext_payloads() -> None:
    strategy = make_strategy(debug_mode=False, modulus=2**16)
    modular = np.zeros(2, dtype=np.int64)
    individual_result = FitRes(Status(Code.OK, ""), ndarrays_to_parameters([modular]), 1, {})
    with pytest.raises(RuntimeError, match="plaintext strategy aggregation is disabled"):
        strategy.aggregate_fit(
            1,
            [(CustomClientProxy("one"), individual_result), (CustomClientProxy("two"), individual_result)],
            [],
        )
