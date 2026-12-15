from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from flwr.common import Code, FitIns, FitRes, GetParametersIns, Status, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.common.typing import Config, NDArrays, Scalar
from flwr.server.client_proxy import ClientProxy
from torch import nn
from torch.nn.modules.loss import _Loss
from torch.optim import SGD, Optimizer
from torch.utils.data import DataLoader, TensorDataset

from fl4health.checkpointing.server_module import BaseServerCheckpointAndStateModule
from fl4health.clients import ddgm_client as client_module
from fl4health.clients.ddgm_client import DDGMClient
from fl4health.metrics import Accuracy
from fl4health.security.ddgm_secure_aggregation import SECAGG_STAGE_KEY, PoissonPartition
from fl4health.servers import ddgm_server as server_module
from fl4health.servers.ddgm_server import DDGMServer
from fl4health.strategies.ddgm_strategy import DDGMStrategy
from fl4health.utils.parameter_extraction import get_all_model_parameters
from tests.test_utils.custom_client_proxy import CustomClientProxy


class ZeroUpdateDDGMClient(DDGMClient):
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


class TrainingClient(ZeroUpdateDDGMClient):
    """Exercise a nonzero update, local metrics and reusable worker assignments."""

    def get_data_loaders(self, config: Config) -> tuple[DataLoader, DataLoader]:
        self.client_number = int(config["logical_client_id"])
        dataset = TensorDataset(torch.ones((3, 2)), torch.ones((3, 1)))
        loader = DataLoader(dataset, batch_size=1)
        return loader, loader


class InProcessClientProxy(CustomClientProxy):
    def __init__(self, cid: str, client: DDGMClient) -> None:
        super().__init__(cid)
        self.client = client
        self.fit_configs: list[Config] = []
        self.fail_stage: str | None = None
        self.responses: list[FitRes] = []

    def fit(self, ins: FitIns, timeout: float | None, group_id: int | None) -> FitRes:
        del timeout, group_id
        self.fit_configs.append(dict(ins.config))
        if self.fail_stage is not None and ins.config.get(SECAGG_STAGE_KEY) == self.fail_stage:
            raise RuntimeError(f"injected {self.fail_stage} failure")
        payload, num_examples, metrics = self.client.fit(parameters_to_ndarrays(ins.parameters), ins.config)
        response = FitRes(Status(Code.OK, ""), ndarrays_to_parameters(payload), num_examples, metrics)
        self.responses.append(response)
        return response


class FixedClientManager:
    def __init__(self, clients: list[InProcessClientProxy]) -> None:
        self.clients = clients

    def sample(self, num_clients: int, min_num_clients: int) -> list[InProcessClientProxy]:
        assert min_num_clients <= len(self.clients)
        return self.clients[:num_clients]

    def num_available(self) -> int:
        return len(self.clients)


class BoundaryTrackingStrategy(DDGMStrategy):
    aggregate_only_called = False
    modular_sum: np.ndarray

    def aggregate_secure_fit(
        self,
        server_round: int,
        modular_sum: np.ndarray,
        results: list[tuple[ClientProxy, FitRes]],
    ):
        self.aggregate_only_called = True
        self.modular_sum = modular_sum.copy()
        assert modular_sum.dtype == np.uint16
        assert all(parameters_to_ndarrays(result.parameters) == [] for _, result in results)
        return super().aggregate_secure_fit(server_round, modular_sum, results)


def make_server(
    *,
    debug_mode: bool,
    train: bool = False,
    overrides: dict[str, Scalar] | None = None,
    poisson_sampling: bool = False,
) -> tuple[DDGMServer, BoundaryTrackingStrategy, list[InProcessClientProxy]]:
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.5, -0.25]]))
    mechanism_config: dict[str, Scalar] = {
        "enable_dp": False,
        "clipping_bound": 10.0,
        "granularity": 0.25,
        "local_noise_stddev": 0.0,
        "bias": 0.0,
        "model_dim": 2,
        "padded_model_dim": 2,
        "global_lr": 1.0,
        "arithmetic_modulus": 2**16,
        "sign_vector_seed": 42,
        "expected_clients_per_round": 2,
        "debug_mode": debug_mode,
        "poisson_sampling": poisson_sampling,
        "secure_aggregation_num_neighbors": 1,
    }
    if train:
        mechanism_config.update(
            {
                "enable_dp": True,
                "local_noise_stddev": 0.5,
                "bits": 16,
                "population_size": 10,
                "physical_worker_count": 2,
                "virtual_client_sampling": True,
                "sampling_ratio": 0.2,
                "approximate_dp_delta": 0.1,
                "k_stddevs": 3,
            }
        )
    strategy = BoundaryTrackingStrategy(
        server_model=model,
        expected_clients_per_round=2,
        min_available_clients=2,
        initial_parameters=get_all_model_parameters(model),
        on_fit_config_fn=lambda server_round: {
            "batch_size": 1,
            "local_steps": 1,
            "current_server_round": server_round,
        },
        server_momentum=0.0,
        ddgm_config=mechanism_config,
    )
    client_class = TrainingClient if train else ZeroUpdateDDGMClient
    clients = [
        InProcessClientProxy(
            f"client-{index}",
            client_class(
                data_path=Path("/tmp"),
                metrics=[Accuracy("accuracy")] if train else [],
                device=torch.device("cpu"),
                privacy_settings={
                    "clipping_object": "diff_params",
                    "debug_mode": debug_mode,
                    "enable_dp": train,
                    "poisson_sampling": poisson_sampling,
                },
            ),
        )
        for index in range(2)
    ]
    server = DDGMServer(
        client_manager=FixedClientManager(clients),  # type: ignore[arg-type]
        strategy=strategy,
        fl_config={"n_server_rounds": 1, "local_steps": 1},
        privacy_settings={**mechanism_config, **(overrides or {})},
        checkpoint_and_state_module=BaseServerCheckpointAndStateModule(model=model),
    )
    server.parameters = get_all_model_parameters(model)
    return server, strategy, clients


@pytest.mark.parametrize("writers", [[], [8], [0, 1, 4], list(range(10))])
def test_poisson_round_uses_one_noise_share_per_worker_and_fixed_divisor(
    writers: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    server, strategy, clients = make_server(debug_mode=False, train=True, poisson_sampling=True)
    assert server.accountant is not None and server.accountant.poisson_sampling
    assert server.accountant.p == 0.2 and server.accountant.n == 2
    server.max_workers = 1
    monkeypatch.setattr(PoissonPartition, "sample_writers", lambda part: [i for i in part.writers if i in writers])
    monkeypatch.setattr(strategy, "_sample_logical_client_ids", Mock(side_effect=AssertionError("server sampled")))
    share = np.array([3, -2], dtype=np.int64)
    noise = Mock(side_effect=lambda dim, variance: share.copy())
    monkeypatch.setattr(client_module, "generate_discrete_gaussian_vector", noise)
    original = DDGMClient._fit_ddgm_payload
    encoded: dict[int, np.ndarray] = {}

    def capture(client: DDGMClient, parameters: NDArrays, config: Config):
        writer = int(config["logical_client_id"])
        assert writer not in encoded
        assert not client.initialized and client.train_iterator is None
        result = original(client, parameters, config)
        # Identical data should give identical pre-quantization updates, even on
        # the second and later writers assigned to this worker.
        assert isinstance(client.model, nn.Linear)
        assert torch.allclose(client.model.weight.detach(), torch.tensor([[0.65, -0.1]]))
        encoded[writer] = result[0][0].copy()
        return result

    monkeypatch.setattr(DDGMClient, "_fit_ddgm_payload", capture)
    result = server.fit_round(1, None)
    assert result is not None and result[0] is not None and set(encoded) == set(writers)
    assert noise.call_count == 2 and all(call.args == (2, 4.0) for call in noise.call_args_list)
    expected = (sum(encoded.values(), start=2 * share)) % 65536
    assert np.array_equal(strategy.modular_sum, expected)
    signed = torch.from_numpy(np.where(expected > 32768, expected - 65536, expected))
    signs = client_module.generate_random_sign_vector(2, seed=43)
    update = 0.25 * signs * client_module.fwht(signed) / 2
    actual = torch.from_numpy(parameters_to_ndarrays(result[0])[0]).flatten().double()
    assert torch.allclose(actual, torch.tensor([0.5, -0.25]).double() - update, atol=1e-6)
    assert result[1] == {"ddgm_num_contributors": 2, "ddgm_modulus": 65536, "ddgm_secure_aggregation": True}
    for proxy in clients:
        assert [res.num_examples for res in proxy.responses] == [0, 0, 1]
        assert all("logical_client_id" not in config for config in proxy.fit_configs)
        assert all(key.startswith("ddgm_secagg_") for res in proxy.responses for key in res.metrics)
        assert proxy.client.ddgm_returned_vector is None


def test_poisson_worker_dropout_aborts_even_when_every_sample_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    server, strategy, clients = make_server(debug_mode=False, train=True, poisson_sampling=True)
    monkeypatch.setattr(PoissonPartition, "sample_writers", lambda part: [])
    clients[1].fail_stage = "collect"
    with pytest.raises(ValueError, match="collect stage failed closed"):
        server.fit_round(1, None)
    assert not strategy.aggregate_only_called


def test_secure_training_releases_only_protocol_data_and_one_noisy_sum() -> None:
    server, strategy, clients = make_server(debug_mode=False, train=True)
    strategy.fraction_evaluate = 1.0
    strategy.fit_metrics_aggregation_fn = Mock(side_effect=AssertionError("private metrics callback"))
    result = server.fit_round(1, None)
    assert result is not None
    assert server.accountant is not None and server.accountant.p == 0.2
    assert set(result[1]) == {"ddgm_num_contributors", "ddgm_modulus", "ddgm_secure_aggregation"}
    assert all(res.metrics == {} and res.num_examples == 1 for _, res in result[2][0])
    for proxy in clients:
        client = proxy.client
        assert client.num_train_samples == 3
        assert "train - prediction - accuracy" in client.train_metric_manager.compute()
        assert client.ddgm_returned_vector is None
        assert client.get_properties({}) == {}
        raw = client.to_client().get_parameters(GetParametersIns(config={}))
        assert raw.parameters.tensors == []
        assert [r.num_examples for r in proxy.responses] == [0, 0, 1]
        for response in proxy.responses:
            assert all(key.startswith("ddgm_secagg_") or key == "logical_client_id" for key in response.metrics)
    assert strategy.configure_evaluate(1, server.parameters, server._client_manager) == []


@pytest.mark.parametrize("bad_field", ["wrong_writer", "missing_writer", "extra_metric", "real_count"])
def test_invalid_upload_is_rejected_before_unmasking(monkeypatch: pytest.MonkeyPatch, bad_field: str) -> None:
    server, strategy, clients = make_server(debug_mode=False, train=True)
    original_fit = clients[0].fit

    def bad_fit(ins: FitIns, timeout: float | None, group_id: int | None) -> FitRes:
        response = original_fit(ins, timeout, group_id)
        if ins.config[SECAGG_STAGE_KEY] == "collect":
            if bad_field == "wrong_writer":
                response.metrics["logical_client_id"] = -1
            elif bad_field == "missing_writer":
                del response.metrics["logical_client_id"]
            elif bad_field == "extra_metric":
                response.metrics["training_accuracy"] = 0.5
            else:
                response.num_examples = 3
        return response

    monkeypatch.setattr(clients[0], "fit", bad_fit)
    aggregate = Mock(side_effect=AssertionError("unmasked before validation"))
    monkeypatch.setattr(server_module, "aggregate_masked_vectors", aggregate)
    with pytest.raises(ValueError, match="metadata|sample count"):
        server.fit_round(1, None)
    aggregate.assert_not_called()
    assert not strategy.aggregate_only_called
    assert not strategy._fit_logical_assignments
    with pytest.raises(ValueError, match="replayed"):
        server.fit_round(1, None)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("debug_mode", True),
        ("debug_mode", "false"),
        ("enable_dp", False),
        ("population_size", 3400),
        ("sampling_ratio", 0.1),
        ("bias", 0.61),
        ("padded_model_dim", 4),
        ("bits", 12),
        ("n_server_rounds", 2),
        ("approximate_dp_delta", 0.2),
        ("target_epsilon", 0.01),
        ("target_epsilon", float("nan")),
        ("noise_multiplier", 2.0),
        ("poisson_sampling", True),
    ],
)
def test_server_rejects_inconsistent_calibration(key: str, value: Scalar) -> None:
    with pytest.raises(ValueError, match=key):
        make_server(debug_mode=False, train=True, overrides={key: value})


def test_server_rechecks_sampling_and_noise_before_sending_instructions() -> None:
    server, strategy, clients = make_server(debug_mode=False, train=True)
    strategy.logical_sampling_seed = 1
    with pytest.raises(ValueError, match="logical_sampling_seed"):
        server.fit_round(1, None)
    strategy.logical_sampling_seed = None
    strategy.local_noise_stddev /= 2
    with pytest.raises(ValueError, match="local_noise_stddev"):
        server.fit_round(1, None)
    assert all(not proxy.fit_configs for proxy in clients)


def test_server_rejects_over_budget_and_repeated_rounds_before_sampling() -> None:
    server, _, clients = make_server(debug_mode=False, train=True)
    with pytest.raises(ValueError, match="calibrated"):
        server.fit(num_rounds=2, timeout=None)
    with pytest.raises(ValueError, match="out-of-budget"):
        server.fit_round(2, None)
    assert all(not proxy.fit_configs for proxy in clients)
    server.fit_round(1, None)
    with pytest.raises(ValueError, match="replayed"):
        server.fit_round(1, None)
    assert all(len(proxy.fit_configs) == 3 for proxy in clients)


def test_secure_server_exposes_only_one_aggregate_to_strategy() -> None:
    server, strategy, clients = make_server(debug_mode=False)

    result = server.fit_round(server_round=1, timeout=None)

    assert result is not None
    assert strategy.aggregate_only_called
    assert result[1]["ddgm_secure_aggregation"] is True
    assert all(parameters_to_ndarrays(fit_res.parameters) == [] for _, fit_res in result[2][0])
    assert all(len(client.fit_configs) == 3 for client in clients)
    assert [[config[SECAGG_STAGE_KEY] for config in client.fit_configs] for client in clients] == [
        ["setup", "attest", "collect"],
        ["setup", "attest", "collect"],
    ]


def test_debug_server_bypasses_cryptography_explicitly() -> None:
    server, strategy, clients = make_server(debug_mode=True)

    result = server.fit_round(server_round=1, timeout=None)

    assert result is not None
    assert not strategy.aggregate_only_called
    assert result[1]["ddgm_secure_aggregation"] is False
    assert all(len(client.fit_configs) == 1 for client in clients)
    assert all(SECAGG_STAGE_KEY not in client.fit_configs[0] for client in clients)


@pytest.mark.parametrize("failed_stage", ["setup", "attest", "collect"])
def test_secure_server_releases_no_aggregate_after_protocol_dropout(failed_stage: str) -> None:
    server, strategy, clients = make_server(debug_mode=False)
    clients[1].fail_stage = failed_stage

    with pytest.raises(ValueError, match=rf"{failed_stage} stage failed closed"):
        server.fit_round(server_round=1, timeout=None)

    assert not strategy.aggregate_only_called
    if failed_stage != "collect":
        assert all(config.get(SECAGG_STAGE_KEY) != "collect" for client in clients for config in client.fit_configs)
