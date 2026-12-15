"""FL4Health server wrapper for fixed-contributor DDGM training."""

from __future__ import annotations

import datetime
import math
import secrets
from collections.abc import Mapping, Sequence
from logging import INFO, WARNING
from types import MappingProxyType

import numpy as np
from flwr.common import Code, FitIns, FitRes, Parameters, Status, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.common.logger import log
from flwr.common.typing import Config, Scalar
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.server import FitResultsAndFailures, fit_clients
from typing_extensions import override

from fl4health.checkpointing.server_module import BaseServerCheckpointAndStateModule
from fl4health.privacy.distributed_discrete_gaussian_accountant import DDGaussAccountant
from fl4health.reporting.base_reporter import BaseReporter
from fl4health.security.ddgm_secure_aggregation import (
    ASSIGNMENT_SALT_BYTES,
    PUBLIC_KEY_BYTES,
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
    SIGNATURE_BYTES,
    DDGMSecureAggregationError,
    ParticipantPublicKeys,
    PoissonPartition,
    aggregate_masked_vectors,
    compute_cohort_digest,
    parse_assignment,
    parse_attestations,
    serialize_attestations,
    serialize_roster,
    validate_neighbor_count,
    verify_attestations,
)
from fl4health.servers.base_server import FlServer
from fl4health.strategies.ddgm_strategy import DDGMStrategy


_SETUP_KEY_COUNT = 2


class DDGMServer(FlServer):
    """Run aggregate-only cryptographic DDGM transport, with an explicit plaintext debug bypass."""

    def __init__(  # noqa: PLR0917
        self,
        client_manager: ClientManager,
        strategy: DDGMStrategy,
        fl_config: Config,
        privacy_settings: dict[str, Scalar],
        checkpoint_and_state_module: BaseServerCheckpointAndStateModule,
        reporters: Sequence[BaseReporter] | None = None,
        server_name: str | None = None,
    ) -> None:
        """Initialize and independently reconstruct the privacy accountant."""
        if checkpoint_and_state_module.model is None:
            raise ValueError("DDGMServer requires a server model for decoding and checkpointing")
        if strategy.server_model is not checkpoint_and_state_module.model:
            raise ValueError("strategy and checkpoint module must share the same server model instance")
        if checkpoint_and_state_module.state_checkpointer is not None:
            raise ValueError(
                "DDGM state restart is not implemented: a restart must preserve the strategy momentum vector. "
                "Model-only checkpointers remain supported."
            )
        rounds = fl_config["n_server_rounds"]
        if type(rounds) is not int or rounds <= 0:
            raise ValueError("n_server_rounds must be a positive integer")
        self._budget_rounds = rounds
        self._last_round = 0
        self.privacy_settings = MappingProxyType(dict(privacy_settings))
        self._validate_configuration(strategy, fl_config)

        super().__init__(
            client_manager=client_manager,
            fl_config=fl_config,
            strategy=strategy,
            reporters=reporters,
            checkpoint_and_state_module=checkpoint_and_state_module,
            on_init_parameters_config_fn=strategy.on_fit_config_fn,
            server_name=server_name,
            accept_failures=False,
        )
        self.accountant: DDGaussAccountant | None = None
        self.secagg_experiment_id = secrets.token_hex(32)
        configured_neighbors = privacy_settings.get("secure_aggregation_num_neighbors")
        if configured_neighbors is None:
            self.secagg_neighbor_count = min(10, strategy.expected_clients_per_round - 1)
        elif isinstance(configured_neighbors, bool) or not isinstance(configured_neighbors, int):
            raise ValueError("secure_aggregation_num_neighbors must be an integer")
        else:
            self.secagg_neighbor_count = configured_neighbors

        if strategy.debug_mode:
            log(
                WARNING,
                "DDGM debug mode is enabled: cryptographic aggregation is disabled and clients intentionally send "
                "individual residue vectors plus raw updates",
            )
        else:
            if strategy.arithmetic_modulus != 2**16:
                raise ValueError("cryptographic DDGM aggregation currently requires arithmetic_modulus=65536")
            validate_neighbor_count(strategy.expected_clients_per_round, self.secagg_neighbor_count)
            log(
                INFO,
                "DDGM secure aggregation enabled: exact uint16 pairwise masking, "
                f"{self.secagg_neighbor_count} mask peers per client, no dropout recovery",
            )
        if strategy.enable_dp and not strategy.debug_mode:
            self.accountant = DDGaussAccountant(
                l2_norm_clip=strategy.clipping_bound,
                private_vector_dimension=strategy.padded_model_dim,
                granularity=strategy.granularity,
                noise_scale=strategy.local_noise_stddev,
                n_trustworthy_clients=strategy.expected_clients_per_round,
                n_fl_rounds=self._budget_rounds,
                privacy_amplification_sampling_ratio=strategy.expected_clients_per_round / strategy.population_size,
                bias=strategy.bias,
                bits=strategy.arithmetic_modulus.bit_length() - 1,
                k=int(privacy_settings["k_stddevs"]),
                approximate_dp_delta=float(privacy_settings["approximate_dp_delta"]),
                population_size=strategy.population_size,
                poisson_sampling=strategy.poisson_sampling,
            )
            for config in (fl_config, self.privacy_settings, strategy.ddgm_config):
                target = config.get("target_epsilon")
                if target is None:
                    continue
                if (
                    isinstance(target, bool)
                    or not isinstance(target, (float, int))
                    or not math.isfinite(target)
                    or target <= 0
                ):
                    raise ValueError("target_epsilon must be positive and finite")
                if self.accountant.fl_approximate_dp(amplify=True) > target:
                    raise ValueError("configured DDGM noise does not meet the target_epsilon budget")
            log(INFO, f"Configured DDGM mechanism accountant: {self.accountant!r}")
            log(
                INFO,
                "The amplified epsilon is an external-analyst bound and assumes sampled identities are hidden; "
                "the server-observed bound does not use sampling amplification.",
            )
        elif not strategy.enable_dp:
            log(WARNING, "DDGM noise is disabled; this run does not provide differential privacy")

    def _validate_configuration(self, strategy: DDGMStrategy, fl_config: Mapping[str, Scalar]) -> None:
        """Require the mechanism, sampling population and training schedule used for calibration."""
        settings = self.privacy_settings
        expected = {
            "enable_dp": strategy.enable_dp,
            "debug_mode": strategy.debug_mode,
            "clipping_bound": strategy.clipping_bound,
            "granularity": strategy.granularity,
            "local_noise_stddev": strategy.local_noise_stddev,
            "bias": strategy.bias,
            "expected_clients_per_round": strategy.expected_clients_per_round,
            "arithmetic_modulus": strategy.arithmetic_modulus,
            "bits": strategy.arithmetic_modulus.bit_length() - 1,
            "model_dim": strategy.model_dim,
            "padded_model_dim": strategy.padded_model_dim,
            "population_size": strategy.population_size,
            "physical_worker_count": strategy.physical_worker_count,
            "virtual_client_sampling": strategy.virtual_client_sampling,
            "poisson_sampling": strategy.poisson_sampling,
            "sampling_ratio": strategy.expected_clients_per_round / strategy.population_size,
            "n_server_rounds": self._budget_rounds,
        }
        aliases = {
            "clients_per_round": "expected_clients_per_round",
            "n_clients": "population_size",
            "n_worker_clients": "physical_worker_count",
            "privacy_amplification_sampling_ratio": "sampling_ratio",
            "noise_multiplier": "local_noise_stddev",
            "model_integer_range_exponent": "bits",
        }
        for config in (strategy.ddgm_config, settings, fl_config):
            for key, value in config.items():
                name = aliases.get(key, key)
                if name not in expected:
                    continue
                reference = expected[name]
                if isinstance(reference, float):
                    consistent = type(value) in (int, float) and value == reference
                else:
                    consistent = type(value) is type(reference) and value == reference
                if not consistent:
                    raise ValueError(f"configuration {key!r} disagrees with DDGMStrategy or the round budget")
        for key in ("approximate_dp_delta", "k_stddevs", "secure_aggregation_num_neighbors"):
            for config in (strategy.ddgm_config, fl_config):
                if key in config and config[key] != settings.get(key):
                    raise ValueError(f"privacy_settings[{key!r}] disagrees with the configured mechanism")
        if settings.get("debug_mode", False) != strategy.debug_mode:
            raise ValueError("privacy_settings debug_mode disagrees with DDGMStrategy")
        if strategy.min_available_clients != strategy.physical_worker_count:
            raise ValueError("the worker count changed after calibration")
        if not strategy.debug_mode and strategy.logical_sampling_seed is not None:
            raise ValueError("a deterministic logical_sampling_seed requires debug_mode")

    @override
    def update_before_fit(self, num_rounds: int, timeout: float | None) -> None:
        if type(num_rounds) is not int or num_rounds != self._budget_rounds or self._last_round:
            raise ValueError("DDGM fit must run once for the calibrated number of rounds")

    @property
    def ddgm_strategy(self) -> DDGMStrategy:
        """Return the strategy with its concrete DDGM type."""
        if not isinstance(self.strategy, DDGMStrategy):
            raise TypeError("DDGMServer requires DDGMStrategy")
        return self.strategy

    @staticmethod
    def _empty_parameters() -> Parameters:
        return ndarrays_to_parameters([])

    def _stage_config(
        self,
        base_config: Config,
        *,
        stage: str,
        server_round: int,
        session_id: str,
        participant_id: int,
        extra: dict[str, Scalar] | None = None,
    ) -> Config:
        config = dict(base_config)
        config.update(
            {
                "debug_mode": False,
                SECAGG_STAGE_KEY: stage,
                SECAGG_EXPERIMENT_KEY: self.secagg_experiment_id,
                SECAGG_ROUND_KEY: server_round,
                SECAGG_SESSION_KEY: session_id,
                SECAGG_PARTICIPANT_KEY: participant_id,
                SECAGG_COHORT_SIZE_KEY: self.ddgm_strategy.expected_clients_per_round,
            }
        )
        if extra:
            config.update(extra)
        return config

    def _run_stage(
        self,
        instructions: list[tuple[ClientProxy, FitIns]],
        *,
        server_round: int,
        timeout: float | None,
        stage: str,
        expected_clients: set[str],
    ) -> list[tuple[ClientProxy, FitRes]]:
        results, failures = fit_clients(
            client_instructions=instructions,
            max_workers=self.max_workers,
            timeout=timeout,
            group_id=server_round,
        )
        if failures or len(results) != len(expected_clients):
            raise DDGMSecureAggregationError(
                f"secure-aggregation {stage} stage failed closed: received {len(results)}/{len(expected_clients)} "
                f"responses and {len(failures)} failures"
            )
        response_clients = [client.cid for client, _ in results]
        if len(response_clients) != len(set(response_clients)) or set(response_clients) != expected_clients:
            raise DDGMSecureAggregationError(f"secure-aggregation {stage} stage returned the wrong client set")
        for client, result in results:
            if result.status.code != Code.OK:
                raise DDGMSecureAggregationError(f"secure-aggregation {stage} stage failed for client {client.cid}")
        return results

    def _validate_response_context(
        self,
        *,
        client: ClientProxy,
        result: FitRes,
        stage: str,
        server_round: int,
        session_id: str,
        participant_id: int,
        cohort_digest: bytes | None = None,
    ) -> None:
        expected: dict[str, Scalar] = {
            SECAGG_STAGE_KEY: stage,
            SECAGG_EXPERIMENT_KEY: self.secagg_experiment_id,
            SECAGG_ROUND_KEY: server_round,
            SECAGG_SESSION_KEY: session_id,
            SECAGG_PARTICIPANT_KEY: participant_id,
        }
        if cohort_digest is not None:
            expected[SECAGG_COHORT_DIGEST_KEY] = cohort_digest
        assignment = self.ddgm_strategy.expected_logical_id(server_round, client.cid)
        if assignment is not None:
            expected["logical_client_id"] = assignment
        expected_count = 1 if stage == SECAGG_STAGE_COLLECT else 0
        if type(result.num_examples) is not int or result.num_examples != expected_count:
            raise DDGMSecureAggregationError("secure responses must use the fixed protocol sample count")
        if result.metrics.keys() != expected.keys():
            raise DDGMSecureAggregationError(f"unexpected or missing secure-aggregation metadata during {stage}")
        for key, value in expected.items():
            if type(result.metrics.get(key)) is not type(value) or result.metrics.get(key) != value:
                raise DDGMSecureAggregationError(
                    f"client {client.cid} returned mismatched {key!r} metadata during {stage}"
                )

    def _secure_fit_round(  # noqa: PLR0914
        self,
        server_round: int,
        timeout: float | None,
    ) -> tuple[Parameters | None, dict[str, Scalar], FitResultsAndFailures] | None:
        base_instructions = self.ddgm_strategy.configure_fit(
            server_round=server_round,
            parameters=self.parameters,
            client_manager=self._client_manager,
        )
        if not base_instructions:
            return None
        if len(base_instructions) != self.ddgm_strategy.expected_clients_per_round:
            raise DDGMSecureAggregationError("strategy did not configure the exact calibrated DDGM cohort")

        sorted_clients = sorted((client for client, _ in base_instructions), key=lambda client: client.cid)
        participant_by_cid = {client.cid: index + 1 for index, client in enumerate(sorted_clients)}
        expected_clients = set(participant_by_cid)
        base_by_cid = {client.cid: fit_ins for client, fit_ins in base_instructions}
        assignment_digests: dict[str, bytes] = {}
        for client, instruction in base_instructions:
            writer = self.ddgm_strategy.expected_logical_id(server_round, client.cid)
            if writer is not None:
                instruction.config[SECAGG_ASSIGNMENT_SALT_KEY] = secrets.token_bytes(ASSIGNMENT_SALT_BYTES)
            participant_id = participant_by_cid[client.cid]
            assignment = parse_assignment(instruction.config, participant_id)
            if self.ddgm_strategy.poisson_sampling:
                if assignment != PoissonPartition(
                    participant_id, self.ddgm_strategy.physical_worker_count, self.ddgm_strategy.population_size
                ):
                    raise DDGMSecureAggregationError("instruction differs from the calibrated Poisson partition")
            elif isinstance(assignment, PoissonPartition) or (assignment.client_id if assignment else None) != writer:
                raise DDGMSecureAggregationError("instruction differs from the assigned logical writer")
            assignment_digests[client.cid] = assignment.digest() if assignment else bytes(32)
        session_id = secrets.token_hex(32)

        setup_instructions = [
            (
                client,
                FitIns(
                    self._empty_parameters(),
                    self._stage_config(
                        base_by_cid[client.cid].config,
                        stage=SECAGG_STAGE_SETUP,
                        server_round=server_round,
                        session_id=session_id,
                        participant_id=participant_by_cid[client.cid],
                    ),
                ),
            )
            for client in sorted_clients
        ]
        setup_results = self._run_stage(
            setup_instructions,
            server_round=server_round,
            timeout=timeout,
            stage=SECAGG_STAGE_SETUP,
            expected_clients=expected_clients,
        )

        roster_entries = []
        for client, result in setup_results:
            participant_id = participant_by_cid[client.cid]
            self._validate_response_context(
                client=client,
                result=result,
                stage=SECAGG_STAGE_SETUP,
                server_round=server_round,
                session_id=session_id,
                participant_id=participant_id,
            )
            arrays = parameters_to_ndarrays(result.parameters)
            if (
                len(arrays) != _SETUP_KEY_COUNT
                or any(array.dtype != np.uint8 or array.shape != (PUBLIC_KEY_BYTES,) for array in arrays)
                or result.num_examples != 0
            ):
                raise DDGMSecureAggregationError(f"client {client.cid} returned malformed setup key material")
            roster_entries.append(
                ParticipantPublicKeys(
                    participant_id,
                    arrays[0].tobytes(),
                    arrays[1].tobytes(),
                    assignment_digests[client.cid],
                )
            )
        roster_payload = serialize_roster(roster_entries)
        cohort_digest = compute_cohort_digest(
            experiment_id=self.secagg_experiment_id,
            server_round=server_round,
            session_id=session_id,
            neighbor_count=self.secagg_neighbor_count,
            roster_payload=roster_payload,
        )

        attestation_extra: dict[str, Scalar] = {
            SECAGG_ROSTER_KEY: roster_payload,
            SECAGG_COHORT_DIGEST_KEY: cohort_digest,
            SECAGG_NEIGHBOR_COUNT_KEY: self.secagg_neighbor_count,
        }
        attest_instructions = [
            (
                client,
                FitIns(
                    self._empty_parameters(),
                    self._stage_config(
                        base_by_cid[client.cid].config,
                        stage=SECAGG_STAGE_ATTEST,
                        server_round=server_round,
                        session_id=session_id,
                        participant_id=participant_by_cid[client.cid],
                        extra=attestation_extra,
                    ),
                ),
            )
            for client in sorted_clients
        ]
        attest_results = self._run_stage(
            attest_instructions,
            server_round=server_round,
            timeout=timeout,
            stage=SECAGG_STAGE_ATTEST,
            expected_clients=expected_clients,
        )
        attestations: dict[int, bytes] = {}
        for client, result in attest_results:
            participant_id = participant_by_cid[client.cid]
            self._validate_response_context(
                client=client,
                result=result,
                stage=SECAGG_STAGE_ATTEST,
                server_round=server_round,
                session_id=session_id,
                participant_id=participant_id,
                cohort_digest=cohort_digest,
            )
            arrays = parameters_to_ndarrays(result.parameters)
            if len(arrays) != 1 or arrays[0].dtype != np.uint8 or arrays[0].shape != (SIGNATURE_BYTES,):
                raise DDGMSecureAggregationError(f"client {client.cid} returned a malformed cohort attestation")
            attestations[participant_id] = arrays[0].tobytes()
        parsed_roster = tuple(sorted(roster_entries, key=lambda participant: participant.participant_id))
        verify_attestations(parsed_roster, cohort_digest, attestations)
        attestation_payload = serialize_attestations(
            attestations,
            cohort_size=self.ddgm_strategy.expected_clients_per_round,
        )
        # Parse the canonical serialization on the server too; this catches accidental format drift before broadcast.
        parse_attestations(attestation_payload, expected_size=self.ddgm_strategy.expected_clients_per_round)

        collect_extra: dict[str, Scalar] = {
            SECAGG_COHORT_DIGEST_KEY: cohort_digest,
            SECAGG_ATTESTATIONS_KEY: attestation_payload,
        }
        collect_instructions = [
            (
                client,
                FitIns(
                    base_by_cid[client.cid].parameters,
                    self._stage_config(
                        base_by_cid[client.cid].config,
                        stage=SECAGG_STAGE_COLLECT,
                        server_round=server_round,
                        session_id=session_id,
                        participant_id=participant_by_cid[client.cid],
                        extra=collect_extra,
                    ),
                ),
            )
            for client in sorted_clients
        ]
        collect_results = self._run_stage(
            collect_instructions,
            server_round=server_round,
            timeout=timeout,
            stage=SECAGG_STAGE_COLLECT,
            expected_clients=expected_clients,
        )
        masked_vectors: list[np.ndarray] = []
        for client, result in collect_results:
            self._validate_response_context(
                client=client,
                result=result,
                stage=SECAGG_STAGE_COLLECT,
                server_round=server_round,
                session_id=session_id,
                participant_id=participant_by_cid[client.cid],
                cohort_digest=cohort_digest,
            )
            arrays = parameters_to_ndarrays(result.parameters)
            if len(arrays) != 1:
                raise DDGMSecureAggregationError(f"client {client.cid} returned multiple masked payloads")
            masked_vectors.append(arrays[0])

        modular_sum = aggregate_masked_vectors(
            masked_vectors,
            expected_dimension=self.ddgm_strategy.padded_model_dim,
        )
        sanitized_results = [
            (
                client,
                FitRes(
                    status=Status(Code.OK, ""),
                    parameters=self._empty_parameters(),
                    num_examples=1,
                    metrics={},
                ),
            )
            for client, _ in collect_results
        ]
        del masked_vectors, collect_results
        parameters_aggregated, metrics_aggregated = self.ddgm_strategy.aggregate_secure_fit(
            server_round,
            modular_sum,
            sanitized_results,
        )
        return parameters_aggregated, metrics_aggregated, (sanitized_results, [])

    @override
    def fit_round(
        self,
        server_round: int,
        timeout: float | None,
    ) -> tuple[Parameters | None, dict[str, Scalar], FitResultsAndFailures] | None:
        """Run plaintext Flower aggregation only when the explicit debug switch is enabled."""
        if type(server_round) is not int or not self._last_round < server_round <= self._budget_rounds:
            raise ValueError("replayed or out-of-budget DDGM round")
        self._validate_configuration(self.ddgm_strategy, self.fl_config)
        # Reserve the round before submitting any work. A failed request cannot be retried under the same budget.
        self._last_round = server_round
        if self.ddgm_strategy.debug_mode:
            return super().fit_round(server_round, timeout)

        round_start = datetime.datetime.now()
        try:
            result = self._secure_fit_round(server_round, timeout)
        finally:
            self.ddgm_strategy.discard_logical_assignments(server_round)
        round_end = datetime.datetime.now()
        self.reports_manager.report(
            {
                "fit_round_start": str(round_start),
                "fit_round_end": str(round_end),
                "fit_round_time_elapsed": round((round_end - round_start).total_seconds()),
            },
            server_round,
        )
        if result is not None:
            self.reports_manager.report({"fit_round_metrics": result[1]}, server_round)
        return result
