"""Unweighted Flower strategy for the distributed discrete Gaussian mechanism."""

from __future__ import annotations

import math
import random
import secrets
from collections.abc import Callable, Mapping
from logging import DEBUG, INFO, WARNING
from types import MappingProxyType

import numpy as np
import torch
from flwr.common import (
    EvaluateIns,
    FitIns,
    FitRes,
    MetricsAggregationFn,
    NDArrays,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.common.logger import log
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from torch import nn

from fl4health.privacy_mechanisms.discrete_gaussian_mechanism import fwht, shift_transform_torch
from fl4health.privacy_mechanisms.slow_discrete_gaussian_mechanism import generate_random_sign_vector
from fl4health.security.ddgm_secure_aggregation import config_flag
from fl4health.servers.secure_aggregation_utils import (
    get_model_dimension,
    unvectorize_model,
    vectorize_model,
)
from fl4health.strategies.basic_fedavg import BasicFedAvg


class DDGMStrategy(BasicFedAvg):
    """Decode a fixed-size modular sum and apply a paper-style uniform FedAvgM update."""

    def __init__(
        self,
        *,
        server_model: nn.Module,
        expected_clients_per_round: int,
        fraction_evaluate: float = 0.0,
        min_evaluate_clients: int = 2,
        min_available_clients: int = 2,
        evaluate_fn: Callable[[int, NDArrays, dict[str, Scalar]], tuple[float, dict[str, Scalar]] | None]
        | None = None,
        on_fit_config_fn: Callable[[int], dict[str, Scalar]] | None = None,
        on_evaluate_config_fn: Callable[[int], dict[str, Scalar]] | None = None,
        accept_failures: bool = False,
        initial_parameters: Parameters | None = None,
        fit_metrics_aggregation_fn: MetricsAggregationFn | None = None,
        evaluate_metrics_aggregation_fn: MetricsAggregationFn | None = None,
        weighted_aggregation: bool = False,
        weighted_eval_losses: bool = True,
        server_momentum: float = 0.9,
        ddgm_config: Mapping[str, Scalar] | None = None,
    ) -> None:
        """Validate the mechanism configuration and initialize server optimizer state."""
        if accept_failures:
            raise ValueError("DDGM requires accept_failures=False because missing clients remove noise shares")
        if weighted_aggregation:
            raise ValueError(
                "DDGM implements the paper's uniform client average; sample-count weighting is unsupported"
            )
        if initial_parameters is None:
            raise ValueError("DDGMStrategy requires server-owned initial_parameters")
        if type(expected_clients_per_round) is not int or expected_clients_per_round <= 0:
            raise ValueError("expected_clients_per_round must be a positive integer")
        if not 0 <= server_momentum < 1:
            raise ValueError("server_momentum must be in [0, 1)")
        if ddgm_config is None:
            raise ValueError("ddgm_config is required")

        # Fit sampling is overridden below to request an exact count; fraction_fit is intentionally 1.0 here.
        super().__init__(
            fraction_fit=1.0,
            fraction_evaluate=fraction_evaluate,
            min_fit_clients=expected_clients_per_round,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            evaluate_fn=evaluate_fn,
            on_fit_config_fn=on_fit_config_fn,
            on_evaluate_config_fn=on_evaluate_config_fn,
            accept_failures=False,
            initial_parameters=initial_parameters,
            fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,
            evaluate_metrics_aggregation_fn=evaluate_metrics_aggregation_fn,
            weighted_aggregation=False,
            weighted_eval_losses=weighted_eval_losses,
        )

        self.server_model = server_model
        self.expected_clients_per_round = expected_clients_per_round
        required_config = {
            "enable_dp",
            "clipping_bound",
            "granularity",
            "local_noise_stddev",
            "bias",
            "model_dim",
            "padded_model_dim",
            "global_lr",
            "arithmetic_modulus",
            "sign_vector_seed",
        }
        missing_config = required_config.difference(ddgm_config)
        if missing_config:
            raise ValueError(f"ddgm_config is missing required entries: {sorted(missing_config)}")
        configured_clients = ddgm_config.get("expected_clients_per_round")
        if configured_clients is not None and int(configured_clients) != expected_clients_per_round:
            raise ValueError("ddgm_config expected_clients_per_round disagrees with the strategy")
        self.enable_dp = config_flag(ddgm_config, "enable_dp")
        self.clipping_bound = float(ddgm_config["clipping_bound"])
        self.granularity = float(ddgm_config["granularity"])
        self.local_noise_stddev = float(ddgm_config["local_noise_stddev"])
        self.bias = float(ddgm_config["bias"])
        self.model_dim = int(ddgm_config["model_dim"])
        self.padded_model_dim = int(ddgm_config["padded_model_dim"])
        self.global_lr = float(ddgm_config["global_lr"])
        self.arithmetic_modulus = int(ddgm_config["arithmetic_modulus"])
        self.sign_vector_seed = int(ddgm_config["sign_vector_seed"])
        self.debug_mode = config_flag(ddgm_config, "debug_mode")
        self.population_size = int(ddgm_config.get("population_size", min_available_clients))
        self.physical_worker_count = int(ddgm_config.get("physical_worker_count", self.population_size))
        self.virtual_client_sampling = config_flag(ddgm_config, "virtual_client_sampling")
        self.poisson_sampling = config_flag(ddgm_config, "poisson_sampling")
        # Retain even the implicit defaults for server-side validation on every round.
        self.ddgm_config: Mapping[str, Scalar] = MappingProxyType(
            {
                "expected_clients_per_round": self.expected_clients_per_round,
                "population_size": self.population_size,
                "physical_worker_count": self.physical_worker_count,
                "virtual_client_sampling": self.virtual_client_sampling,
                "poisson_sampling": self.poisson_sampling,
                "debug_mode": self.debug_mode,
                **ddgm_config,
            }
        )
        seed = ddgm_config.get("logical_sampling_seed")
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("logical_sampling_seed must be a non-negative integer")
        if seed is not None and not self.debug_mode:
            raise ValueError("a deterministic logical_sampling_seed requires debug_mode")
        self.logical_sampling_seed = seed
        self.federated_evaluation_interval = int(ddgm_config.get("federated_evaluation_interval", 1))
        self.server_momentum = server_momentum
        self.m_t: torch.Tensor | None = None
        self._fit_logical_assignments: dict[int, dict[str, int]] = {}

        if self.model_dim != get_model_dimension(server_model):
            raise ValueError("ddgm_config model_dim does not match server_model")
        if self.padded_model_dim < self.model_dim or self.padded_model_dim & (self.padded_model_dim - 1):
            raise ValueError("padded_model_dim must be a power of two no smaller than model_dim")
        if not math.isfinite(self.granularity) or self.granularity <= 0:
            raise ValueError("granularity must be positive and finite")
        if not math.isfinite(self.clipping_bound) or self.clipping_bound <= 0:
            raise ValueError("clipping_bound must be positive and finite")
        if self.enable_dp and (not math.isfinite(self.local_noise_stddev) or self.local_noise_stddev <= 0):
            raise ValueError("local_noise_stddev must be positive and finite when DP is enabled")
        if not self.enable_dp and self.local_noise_stddev != 0:
            raise ValueError("local_noise_stddev must be zero when DP is disabled")
        if not math.isfinite(self.bias) or not 0 <= self.bias < 1:
            raise ValueError("bias must be in [0, 1)")
        if not math.isfinite(self.global_lr) or self.global_lr <= 0:
            raise ValueError("global_lr must be positive and finite")
        if self.arithmetic_modulus <= 1 or self.arithmetic_modulus > 2**62:
            raise ValueError("arithmetic_modulus must be in [2, 2**62]")
        if self.arithmetic_modulus & (self.arithmetic_modulus - 1):
            raise ValueError("arithmetic_modulus must be a power of two")
        if self.sign_vector_seed < 0:
            raise ValueError("sign_vector_seed must be non-negative")
        if self.population_size < self.expected_clients_per_round:
            raise ValueError("population_size must be at least expected_clients_per_round")
        if self.physical_worker_count < self.expected_clients_per_round:
            raise ValueError("physical_worker_count must be at least expected_clients_per_round")
        if self.physical_worker_count != self.min_available_clients:
            raise ValueError("physical_worker_count must equal min_available_clients")
        if self.virtual_client_sampling != (self.physical_worker_count < self.population_size):
            raise ValueError(
                "virtual_client_sampling must be true exactly when physical_worker_count is smaller than "
                "population_size"
            )
        if self.federated_evaluation_interval <= 0:
            raise ValueError("federated_evaluation_interval must be positive")
        if self.poisson_sampling:
            if self.debug_mode or not self.enable_dp:
                raise ValueError("Poisson DDGM requires secure aggregation and enable_dp")
            if not self.virtual_client_sampling or self.physical_worker_count != self.expected_clients_per_round:
                raise ValueError(
                    "Poisson DDGM requires one worker per expected writer and a larger logical population"
                )

        if self.virtual_client_sampling:
            log(
                INFO,
                f"Virtual client sampling enabled: {self.physical_worker_count} physical workers represent "
                f"{self.population_size} logical clients",
            )

    def _round_hadamard_seed(self, server_round: int) -> int:
        seed = self.sign_vector_seed + server_round
        if seed >= 2**63:
            raise OverflowError("derived public Hadamard seed exceeds PyTorch's supported range")
        return seed

    def _sample_logical_client_ids(self, server_round: int, phase: str) -> list[int]:
        """Use fresh private sampling, with an optional reproducible schedule for debugging."""
        if phase not in {"fit", "evaluate"}:
            raise ValueError(f"unsupported logical sampling phase {phase!r}")
        generator = (
            secrets.SystemRandom()
            if not self.debug_mode or self.logical_sampling_seed is None
            else random.Random(f"ddgm:{self.logical_sampling_seed}:{server_round}:{phase}")
        )
        return generator.sample(range(self.population_size), self.expected_clients_per_round)

    def _attach_logical_client_ids(
        self,
        clients: list[ClientProxy],
        config: dict[str, Scalar],
        parameters: Parameters,
        server_round: int,
        phase: str,
    ) -> list[tuple[ClientProxy, FitIns | EvaluateIns]]:
        logical_ids = self._sample_logical_client_ids(server_round, phase)
        assignments = dict(zip((client.cid for client in clients), logical_ids))
        if len(assignments) != self.expected_clients_per_round:
            raise RuntimeError("physical client manager returned duplicate worker IDs")
        if len(set(logical_ids)) != self.expected_clients_per_round:
            raise RuntimeError("logical sampler returned duplicate writer IDs")
        if phase == "fit":
            self._fit_logical_assignments[server_round] = assignments

        instructions: list[tuple[ClientProxy, FitIns | EvaluateIns]] = []
        for client in clients:
            client_config = dict(config)
            client_config.update(
                {
                    "logical_client_id": assignments[client.cid],
                    "logical_population_size": self.population_size,
                }
            )
            instruction = (
                FitIns(parameters, client_config) if phase == "fit" else EvaluateIns(parameters, client_config)
            )
            instructions.append((client, instruction))
        return instructions

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: ClientManager,
    ) -> list[tuple[ClientProxy, FitIns]]:
        """Select the noise contributors. Poisson workers sample their own writers privately."""
        config = self.on_fit_config_fn(server_round) if self.on_fit_config_fn is not None else {}
        config = dict(config)
        config.update(
            {
                "current_server_round": server_round,
                "enable_dp": self.enable_dp,
                "clipping_bound": self.clipping_bound,
                "granularity": self.granularity,
                "local_noise_stddev": self.local_noise_stddev,
                "bias": self.bias,
                "arithmetic_modulus": self.arithmetic_modulus,
                "expected_clients_per_round": self.expected_clients_per_round,
                "hadamard_seed": self._round_hadamard_seed(server_round),
                "model_dim": self.model_dim,
                "padded_model_dim": self.padded_model_dim,
                "debug_mode": self.debug_mode,
                "poisson_sampling": self.poisson_sampling,
            }
        )
        # SimpleClientManager uses Python's globally seeded random.sample. For physical
        # populations draw our own private subset from the entire configured population.
        private_sample = not self.debug_mode and not self.virtual_client_sampling and self.enable_dp
        pool_size = self.population_size if private_sample else self.expected_clients_per_round
        clients = client_manager.sample(
            num_clients=pool_size,
            min_num_clients=self.min_available_clients,
        )
        if private_sample:
            if (
                client_manager.num_available() != pool_size
                or len(clients) != pool_size
                or len({client.cid for client in clients}) != pool_size
            ):
                raise RuntimeError("DDGM requires the complete distinct population for private sampling")
            clients = secrets.SystemRandom().sample(clients, self.expected_clients_per_round)
        if len(clients) != self.expected_clients_per_round:
            raise RuntimeError(
                f"DDGM sampled {len(clients)} clients, expected exactly {self.expected_clients_per_round}"
            )
        client_ids = [client.cid for client in clients]
        if len(set(client_ids)) != len(client_ids):
            raise RuntimeError("client manager returned duplicate client IDs")
        if self.poisson_sampling:
            if client_manager.num_available() != self.physical_worker_count:
                raise RuntimeError("Poisson DDGM requires the full configured worker pool")
            config["logical_population_size"] = self.population_size
            return [(client, FitIns(parameters, dict(config))) for client in clients]
        if self.virtual_client_sampling:
            instructions = self._attach_logical_client_ids(clients, config, parameters, server_round, "fit")
            return [(client, instruction) for client, instruction in instructions if isinstance(instruction, FitIns)]
        return [(client, FitIns(parameters, dict(config))) for client in clients]

    def configure_evaluate(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: ClientManager,
    ) -> list[tuple[ClientProxy, EvaluateIns]]:
        """Evaluate virtual workers on a separately sampled logical cohort at the configured interval."""
        if not self.debug_mode or self.fraction_evaluate == 0.0 or server_round % self.federated_evaluation_interval:
            return []
        if not self.virtual_client_sampling:
            instructions = super().configure_evaluate(server_round, parameters, client_manager)
            for _, instruction in instructions:
                instruction.config["debug_mode"] = True
            return instructions

        config = self.on_evaluate_config_fn(server_round) if self.on_evaluate_config_fn is not None else {}
        clients = client_manager.sample(
            num_clients=self.expected_clients_per_round,
            min_num_clients=self.min_available_clients,
        )
        if len(clients) != self.expected_clients_per_round:
            raise RuntimeError(
                f"DDGM sampled {len(clients)} evaluation workers, expected exactly {self.expected_clients_per_round}"
            )
        virtual_instructions = self._attach_logical_client_ids(
            clients,
            {**config, "debug_mode": True},
            parameters,
            server_round,
            "evaluate",
        )
        return [(client, ins) for client, ins in virtual_instructions if isinstance(ins, EvaluateIns)]

    def aggregate_modular_sum(self, vectors: list[torch.Tensor]) -> torch.Tensor:
        """Accumulate in int64 with a modular reduction after every addition."""
        if not vectors:
            raise ValueError("cannot aggregate an empty vector list")
        aggregate = torch.zeros(self.padded_model_dim, dtype=torch.int64)
        for index, vector in enumerate(vectors):
            if vector.dtype != torch.int64:
                raise TypeError(f"client {index} modular vector must have dtype int64, got {vector.dtype}")
            if vector.shape != aggregate.shape:
                raise ValueError(
                    f"client {index} modular vector has shape {tuple(vector.shape)}, expected {tuple(aggregate.shape)}"
                )
            if torch.any(vector < 0) or torch.any(vector >= self.arithmetic_modulus):
                raise ValueError(f"client {index} sent values outside Z_m")
            # m <= 2**62 means two canonical residues can be added without signed-int64 overflow.
            aggregate = torch.remainder(aggregate + vector, self.arithmetic_modulus)
        return aggregate

    def ddgm_server_aggregation(self, modular_sum: torch.Tensor, server_round: int) -> torch.Tensor:
        """Decode one aggregate-only residue vector into the uniformly averaged model delta."""
        if modular_sum.dtype != torch.int64:
            raise TypeError(f"modular aggregate must have dtype int64, got {modular_sum.dtype}")
        if modular_sum.shape != (self.padded_model_dim,):
            raise ValueError(
                f"modular aggregate has shape {tuple(modular_sum.shape)}, expected {(self.padded_model_dim,)}"
            )
        if torch.any(modular_sum < 0) or torch.any(modular_sum >= self.arithmetic_modulus):
            raise ValueError("modular aggregate contains values outside Z_m")
        signed_sum = shift_transform_torch(modular_sum, self.arithmetic_modulus).to(torch.float64)
        sign_vector = generate_random_sign_vector(
            self.padded_model_dim,
            seed=self._round_hadamard_seed(server_round),
        )
        decoded_sum = self.granularity * sign_vector * fwht(signed_sum)
        decoded_mean = decoded_sum[: self.model_dim] / self.expected_clients_per_round
        if not torch.isfinite(decoded_mean).all():
            raise ValueError("decoded DDGM aggregate contains non-finite values")
        return decoded_mean

    def _apply_server_momentum(self, average_delta: torch.Tensor) -> torch.Tensor:
        """Match SGD momentum: m_t = beta*m_(t-1) + delta_t."""
        if self.m_t is None:
            self.m_t = average_delta.clone()
        else:
            self.m_t = self.server_momentum * self.m_t + average_delta
        return self.m_t

    def _decode_payloads(
        self, results: list[tuple[ClientProxy, FitRes]]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if not self.debug_mode:
            raise RuntimeError("individual DDGM payload decoding is available only in plaintext debug mode")
        modular_vectors: list[torch.Tensor] = []
        debug_vectors: list[torch.Tensor] = []
        for client_proxy, fit_res in results:
            arrays = parameters_to_ndarrays(fit_res.parameters)
            expected_arrays = 2
            if len(arrays) != expected_arrays:
                raise ValueError(f"client {client_proxy.cid} sent {len(arrays)} arrays, expected {expected_arrays}")
            modular_array = arrays[0]
            if modular_array.dtype != np.int64:
                raise TypeError(
                    f"client {client_proxy.cid} modular payload must be np.int64, got {modular_array.dtype}"
                )
            modular_vectors.append(torch.from_numpy(modular_array))
            debug_array = arrays[1]
            if debug_array.ndim != 1 or debug_array.size != self.model_dim or not np.isfinite(debug_array).all():
                raise ValueError(f"client {client_proxy.cid} sent a malformed debug vector")
            debug_vectors.append(torch.from_numpy(debug_array).to(torch.float64))
        return modular_vectors, debug_vectors

    def _validate_fit_results(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[tuple[ClientProxy, FitRes] | BaseException],
    ) -> bool:
        """Validate the exact physical and logical contributor set once per round."""
        logical_assignments = self._fit_logical_assignments.pop(server_round, None)
        if failures:
            log(WARNING, "DDGM round contains failures; refusing to aggregate fewer noise shares")
            return False
        if len(results) != self.expected_clients_per_round:
            raise RuntimeError(
                f"DDGM received {len(results)} contributors, expected exactly {self.expected_clients_per_round}"
            )
        result_ids = [client.cid for client, _ in results]
        if len(set(result_ids)) != len(result_ids):
            raise RuntimeError("duplicate client submissions detected in a DDGM round")

        if self.virtual_client_sampling and not self.poisson_sampling:
            if logical_assignments is None:
                raise RuntimeError(f"logical writer assignments are missing for DDGM round {server_round}")
            if not self.debug_mode:
                # The transport verified each writer before unmasking and removed all metadata.
                if set(logical_assignments) != set(result_ids):
                    raise RuntimeError("secure aggregate does not cover the assigned worker set")
                return True
            reported_logical_ids: list[int] = []
            for client, result in results:
                expected_logical_id = logical_assignments.get(client.cid)
                reported_logical_id = result.metrics.get("logical_client_id")
                if expected_logical_id is None:
                    raise RuntimeError(f"unassigned physical worker {client.cid} submitted a DDGM result")
                if isinstance(reported_logical_id, bool) or not isinstance(reported_logical_id, int):
                    raise RuntimeError(f"physical worker {client.cid} did not report an integer logical_client_id")
                if reported_logical_id != expected_logical_id:
                    raise RuntimeError(
                        f"physical worker {client.cid} reported logical writer {reported_logical_id}, "
                        f"expected {expected_logical_id}"
                    )
                reported_logical_ids.append(reported_logical_id)
            if len(set(reported_logical_ids)) != self.expected_clients_per_round:
                raise RuntimeError("duplicate logical writer submissions detected in a DDGM round")
        return True

    def discard_logical_assignments(self, server_round: int) -> None:
        """Forget the sampled writers even when a protocol stage aborted before aggregation."""
        self._fit_logical_assignments.pop(server_round, None)

    def expected_logical_id(self, server_round: int, cid: str) -> int | None:
        """Look up a worker's original assignment during all secure protocol stages."""
        if not self.virtual_client_sampling or self.poisson_sampling:
            return None
        assignment = self._fit_logical_assignments.get(server_round, {}).get(cid)
        if assignment is None:
            raise RuntimeError("missing logical writer assignment for this round")
        return assignment

    def _apply_aggregate(
        self,
        *,
        server_round: int,
        modular_sum: torch.Tensor,
        results: list[tuple[ClientProxy, FitRes]],
        secure_aggregation: bool,
        debug_vectors: list[torch.Tensor] | None = None,
    ) -> tuple[Parameters, dict[str, Scalar]]:
        """Decode one modular sum and apply unchanged momentum/model arithmetic."""
        average_delta = self.ddgm_server_aggregation(modular_sum, server_round)

        if debug_vectors is not None:
            debug_average = torch.stack(debug_vectors).mean(dim=0)
            gap = average_delta - debug_average
            log(
                DEBUG,
                f"DDGM debug gap: L2={torch.linalg.vector_norm(gap).item():.8g}, "
                f"max_abs={torch.max(torch.abs(gap)).item():.8g}",
            )

        effective_delta = self._apply_server_momentum(average_delta)
        current_parameters = vectorize_model(self.server_model)
        model_device = current_parameters.device
        updated_parameters = current_parameters.to(torch.float64) - self.global_lr * effective_delta.to(model_device)

        original_dtypes = [parameter.dtype for parameter in self.server_model.parameters()]
        unvectorize_model(self.server_model, updated_parameters)
        for parameter, original_dtype in zip(self.server_model.parameters(), original_dtypes):
            parameter.data = parameter.data.to(dtype=original_dtype)

        aggregated_parameters = ndarrays_to_parameters(
            [value.detach().cpu().numpy() for value in self.server_model.state_dict().values()]
        )
        metrics_aggregated: dict[str, Scalar] = {
            "ddgm_num_contributors": self.expected_clients_per_round,
            "ddgm_modulus": self.arithmetic_modulus,
            "ddgm_secure_aggregation": secure_aggregation,
        }
        if not secure_aggregation and self.fit_metrics_aggregation_fn:
            fit_metrics = [
                (
                    result.num_examples,
                    {key: value for key, value in result.metrics.items() if key != "logical_client_id"},
                )
                for _, result in results
            ]
            metrics_aggregated.update(self.fit_metrics_aggregation_fn(fit_metrics))
        elif not secure_aggregation and server_round == 1:
            log(WARNING, "No fit_metrics_aggregation_fn provided")
        transport = "secure" if secure_aggregation else "plaintext debug"
        log(INFO, f"Aggregated exact DDGM round {server_round} with {len(results)} contributors via {transport}")
        return aggregated_parameters, metrics_aggregated

    def aggregate_secure_fit(
        self,
        server_round: int,
        modular_sum: np.ndarray,
        results: list[tuple[ClientProxy, FitRes]],
    ) -> tuple[Parameters | None, dict[str, Scalar]]:
        """Accept the sole unmasked output of the cryptographic secure-sum boundary."""
        if self.debug_mode:
            raise RuntimeError("aggregate_secure_fit cannot run while plaintext debug mode is enabled")
        if not self._validate_fit_results(server_round, results, []):
            return None, {}
        if modular_sum.dtype != np.uint16 or modular_sum.shape != (self.padded_model_dim,):
            raise ValueError("secure DDGM aggregate must be one packed uint16 vector of the padded model dimension")
        aggregate_tensor = torch.from_numpy(modular_sum.astype(np.int64))
        return self._apply_aggregate(
            server_round=server_round,
            modular_sum=aggregate_tensor,
            results=results,
            secure_aggregation=True,
        )

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[tuple[ClientProxy, FitRes] | BaseException],
    ) -> tuple[Parameters | None, dict[str, Scalar]]:
        if not self.debug_mode:
            raise RuntimeError(
                "plaintext strategy aggregation is disabled; DDGMServer must provide one secure modular aggregate"
            )
        if not self._validate_fit_results(server_round, results, failures):
            return None, {}

        modular_vectors, debug_vectors = self._decode_payloads(results)
        modular_sum = self.aggregate_modular_sum(modular_vectors)
        return self._apply_aggregate(
            server_round=server_round,
            modular_sum=modular_sum,
            results=results,
            secure_aggregation=False,
            debug_vectors=debug_vectors,
        )
