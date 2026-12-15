"""Client implementation of the distributed discrete Gaussian mechanism."""

from __future__ import annotations

import math
import secrets
from collections.abc import Sequence
from logging import DEBUG, INFO, WARNING
from pathlib import Path
from typing import TypeVar, cast

import numpy as np
import torch
from flwr.common.logger import log
from flwr.common.typing import Config, NDArrays, Scalar
from torch.linalg import vector_norm

from fl4health.checkpointing.client_module import ClientCheckpointAndStateModule
from fl4health.clients.basic_client import BasicClient
from fl4health.metrics.base_metrics import Metric
from fl4health.parameter_exchange.full_exchanger import FullParameterExchanger
from fl4health.parameter_exchange.parameter_exchanger_base import ParameterExchanger
from fl4health.privacy_mechanisms.discrete_gaussian_mechanism import fwht, generate_discrete_gaussian_vector
from fl4health.privacy_mechanisms.slow_discrete_gaussian_mechanism import (
    calculate_l2_upper_bound,
    clip_vector,
    generate_random_sign_vector,
    get_exponent,
    pad_zeros,
    randomized_rounding,
)
from fl4health.reporting.base_reporter import BaseReporter
from fl4health.security.ddgm_secure_aggregation import (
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
    ClientRoundState,
    DDGMSecureAggregationError,
    LogicalAssignment,
    PoissonPartition,
    compute_cohort_digest,
    config_flag,
    generate_client_round_state,
    mask_uint16_vector,
    parse_assignment,
    parse_attestations,
    parse_roster,
    sign_cohort,
    verify_attestations,
)
from fl4health.servers.secure_aggregation_utils import get_model_dimension, vectorize_model
from fl4health.utils.config import narrow_dict_type
from fl4health.utils.losses import LossMeterType


INT64_MAX = torch.iinfo(torch.int64).max
INT64_MIN = torch.iinfo(torch.int64).min
MAX_PREMODULUS_ABS = 1 << 62
_ProtocolValue = TypeVar("_ProtocolValue", bytes, int, str)


class DDGMClient(BasicClient):
    """Apply Algorithm 1 of Kairouz et al. to a complete, unweighted model delta."""

    def __init__(  # noqa: PLR0917
        self,
        data_path: Path,
        metrics: Sequence[Metric],
        device: torch.device,
        loss_meter_type: LossMeterType = LossMeterType.AVERAGE,
        checkpoint_and_state_module: ClientCheckpointAndStateModule | None = None,
        reporters: Sequence[BaseReporter] | None = None,
        progress_bar: bool = False,
        client_name: str | None = None,
        client_number: int | None = None,
        privacy_settings: dict[str, Scalar] | None = None,
    ) -> None:
        """Initialize without reusing public seeds for private randomness."""
        super().__init__(
            data_path=data_path,
            metrics=metrics,
            device=device,
            loss_meter_type=loss_meter_type,
            checkpoint_and_state_module=checkpoint_and_state_module,
            reporters=reporters,
            progress_bar=progress_bar,
            client_name=client_name,
        )
        self.client_number = client_number
        self.privacy_settings = dict(privacy_settings or {})
        clipping_object = self.privacy_settings.get("clipping_object", "diff_params")
        if clipping_object != "diff_params":
            raise ValueError(
                "The paper mechanism and this strategy operate on model deltas; clipping_object must be 'diff_params'"
            )

        self.dataset_name = str(self.privacy_settings.get("dataset", ""))
        self.n_clients_per_node = int(self.privacy_settings.get("n_clients_per_node", 1))
        self._debug_mode = config_flag(self.privacy_settings, "debug_mode")
        self._require_dp = config_flag(self.privacy_settings, "enable_dp")
        self.poisson_sampling = config_flag(self.privacy_settings, "poisson_sampling")
        if self.poisson_sampling and (
            self.debug_mode or not self._require_dp or self.privacy_settings.get("logical_sampling_seed") is not None
        ):
            raise ValueError("Poisson DDGM requires secure mode, private sampling and enable_dp")
        if self.poisson_sampling and self.checkpoint_and_state_module.state_checkpointer is not None:
            raise ValueError("Poisson workers cannot restore shared training state across writers")

        self.model_dim: int | None = None
        self.padded_model_dim: int | None = None
        self.server_model_this_round_vectorized: torch.Tensor | None = None
        self.sign_vector: torch.Tensor | None = None
        self.ddgm_returned_vector: np.ndarray | None = None
        self.ground_truth_vector: np.ndarray | None = None
        self._secure_aggregation_state: ClientRoundState | None = None
        self._last_secure_round_by_experiment: dict[str, int] = {}

        log(INFO, f"DDGM client {self.client_name} initialized")

    @property
    def debug_mode(self) -> bool:
        """Plaintext export requires explicit local opt-in."""
        return self._debug_mode

    def get_parameters(self, config: Config) -> NDArrays:
        """DDGM initializes on the server. Never export trained weights through Flower's separate RPC."""
        return []

    def get_properties(self, config: Config) -> dict[str, Scalar]:
        """Uniform aggregation needs no per-user sample counts."""
        return {}

    def evaluate(self, parameters: NDArrays, config: Config) -> tuple[float, int, dict[str, Scalar]]:
        """Federated evaluation would disclose unprotected client losses and counts."""
        if not self.debug_mode or not config_flag(config, "debug_mode"):
            raise DDGMSecureAggregationError("secure DDGM requires centralized evaluation")
        return super().evaluate(parameters, config)

    def get_parameter_exchanger(self, config: Config) -> ParameterExchanger:
        """Exchange the ordinary global model; DDGM encoding is returned only from ``fit``."""
        return FullParameterExchanger()

    def setup_client(self, config: Config) -> None:
        super().setup_client(config)
        assert self.model is not None
        model_dim = get_model_dimension(self.model)
        self.model_dim = model_dim
        self.padded_model_dim = 1 << get_exponent(model_dim)
        configured_model_dim = config.get("model_dim")
        configured_padded_dim = config.get("padded_model_dim")
        if configured_model_dim is not None and int(configured_model_dim) != self.model_dim:
            raise ValueError(
                f"client model dimension {self.model_dim} differs from server dimension {configured_model_dim!r}"
            )
        if configured_padded_dim is not None and int(configured_padded_dim) != self.padded_model_dim:
            raise ValueError(
                f"client padded dimension {self.padded_model_dim} differs from server dimension "
                f"{configured_padded_dim!r}"
            )

    def _get_float_config(self, config: Config, key: str, legacy_key: str | None = None) -> float:
        value = config.get(key)
        if value is None and legacy_key is not None:
            value = config.get(legacy_key)
        if value is None:
            value = self.privacy_settings.get(key)
        if value is None and legacy_key is not None:
            value = self.privacy_settings.get(legacy_key)
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            raise ValueError(f"{key} must be a real-valued configuration entry")
        return float(value)

    def _configure_mechanism(self, config: Config) -> None:
        self.enable_dp = narrow_dict_type(config, "enable_dp", bool)
        self.clipping_bound = self._get_float_config(config, "clipping_bound")
        self.granularity = self._get_float_config(config, "granularity")
        self.local_noise_stddev = self._get_float_config(config, "local_noise_stddev", "noise_multiplier")
        self.bias = self._get_float_config(config, "bias")
        self.arithmetic_modulus = narrow_dict_type(config, "arithmetic_modulus", int)
        self.expected_clients_per_round = narrow_dict_type(config, "expected_clients_per_round", int)
        self.hadamard_seed = narrow_dict_type(config, "hadamard_seed", int)
        if config_flag(config, "debug_mode") != self.debug_mode:
            raise DDGMSecureAggregationError("server and local debug_mode must agree")
        if self._require_dp and not self.enable_dp:
            raise DDGMSecureAggregationError("server disabled locally required DDGM noise")

        if not math.isfinite(self.clipping_bound) or self.clipping_bound <= 0:
            raise ValueError("clipping_bound must be positive and finite")
        if not math.isfinite(self.granularity) or self.granularity <= 0:
            raise ValueError("granularity must be positive and finite")
        if not 0 <= self.bias < 1:
            raise ValueError("bias must be in [0, 1)")
        if self.enable_dp and (not math.isfinite(self.local_noise_stddev) or self.local_noise_stddev <= 0):
            raise ValueError("local_noise_stddev must be positive and finite when DP is enabled")
        if not self.enable_dp and self.local_noise_stddev != 0:
            log(WARNING, "DP is disabled; local_noise_stddev is ignored")
        if self.arithmetic_modulus <= 1 or self.arithmetic_modulus > 2**62:
            raise ValueError("arithmetic_modulus must be in [2, 2**62]")
        if self.arithmetic_modulus & (self.arithmetic_modulus - 1):
            raise ValueError("arithmetic_modulus must be exactly a power of two")
        if self.expected_clients_per_round <= 0:
            raise ValueError("expected_clients_per_round must be positive")

    def set_parameters(self, parameters: NDArrays, config: Config, fitting_round: bool) -> None:
        super().set_parameters(parameters, config, fitting_round)
        # Evaluation only loads the aggregated model and runs validation. It neither constructs nor returns a DDGM
        # payload, so Flower's evaluation config does not need fit-only mechanism fields such as the modulus and
        # Hadamard seed.
        if not fitting_round:
            return
        assert self.model is not None and self.padded_model_dim is not None
        self._configure_mechanism(config)
        self.server_model_this_round_vectorized = vectorize_model(self.model).detach().to(self.device)
        self.sign_vector = generate_random_sign_vector(
            self.padded_model_dim,
            seed=self.hadamard_seed,
        ).to(self.device)
        log(DEBUG, f"Saved global model and generated public transform for round {config['current_server_round']!r}")

    def update_after_train(self, local_steps: int, loss_dict: dict[str, float], config: Config) -> None:
        del local_steps, loss_dict
        assert self.model is not None
        assert self.model_dim is not None and self.padded_model_dim is not None
        assert self.server_model_this_round_vectorized is not None and self.sign_vector is not None

        local_parameters = vectorize_model(self.model).detach().to(self.device)
        if torch.allclose(
            local_parameters.to(torch.float64),
            self.server_model_this_round_vectorized.to(torch.float64),
        ):
            log(WARNING, "Local training did not change the model parameters this round")

        # The update is global minus local. The server subtracts its uniform average, reproducing FedAvg deltas.
        client_update = self.server_model_this_round_vectorized - local_parameters
        if not torch.isfinite(client_update).all():
            raise ValueError("local model update contains non-finite values")
        if self.debug_mode:
            # Explicit audit/debug payload requested by the caller; it is not part of the DP mechanism.
            self.ground_truth_vector = client_update.cpu().numpy()

        padded_update = pad_zeros(client_update)
        clipped_scaled = clip_vector(padded_update, clip=self.clipping_bound, granularity=self.granularity)
        if vector_norm(clipped_scaled).item() > self.clipping_bound / self.granularity * (1 + 1e-12):
            raise RuntimeError("post-clipping L2 invariant was violated")

        transformed = fwht(self.sign_vector * clipped_scaled)

        rounding_bound = calculate_l2_upper_bound(
            self.clipping_bound,
            self.granularity,
            self.padded_model_dim,
            self.bias,
        )
        rounded = randomized_rounding(
            transformed,
            rounding_bound,
            conditional=self.bias > 0,
        )
        if vector_norm(rounded).item() > rounding_bound * (1 + 1e-12):
            raise RuntimeError("post-rounding L2 invariant was violated")
        # Staying within +/-2**62 avoids float64 ambiguity at the int64 boundary and leaves room for checked noise
        # addition before the modular reduction.
        if torch.any(rounded > MAX_PREMODULUS_ABS) or torch.any(rounded < -MAX_PREMODULUS_ABS):
            raise OverflowError("quantized client vector exceeds the supported pre-modulus int64 range")
        encoded = rounded.to(dtype=torch.int64)

        # In Poisson mode each writer is clipped and rounded separately. Only
        # the completed worker sum receives noise, including an empty sum.
        if self.poisson_sampling:
            self.ddgm_returned_vector = torch.remainder(encoded, self.arithmetic_modulus).cpu().numpy()
        else:
            self.ddgm_returned_vector = self._add_noise_and_reduce(encoded)

    def _add_noise_and_reduce(self, encoded: torch.Tensor) -> np.ndarray:
        """Add one independent share for this worker and return canonical integer residues."""
        if self.enable_dp:
            integer_variance = (self.local_noise_stddev / self.granularity) ** 2
            noise = torch.from_numpy(generate_discrete_gaussian_vector(encoded.numel(), integer_variance)).to(
                device=encoded.device, dtype=torch.int64
            )
            encoded_abs_bound = int(torch.max(torch.abs(encoded)).item())
            if torch.any(noise > INT64_MAX - encoded_abs_bound) or torch.any(noise < INT64_MIN + encoded_abs_bound):
                raise OverflowError("adding discrete-Gaussian noise would overflow int64 before modular reduction")
            encoded = encoded + noise

        encoded = torch.remainder(encoded, self.arithmetic_modulus)
        if encoded.dtype != torch.int64 or torch.any(encoded < 0) or torch.any(encoded >= self.arithmetic_modulus):
            raise RuntimeError("modular encoding invariant was violated")
        return encoded.cpu().numpy()

    def _fit_poisson_payload(self, parameters: NDArrays, config: Config, partition: PoissonPartition) -> np.ndarray:
        """Sample local writers privately, train each from the global model and add one noise share."""
        # Even a never-selected worker must initialize the mechanism without accessing any writer data.
        self._configure_mechanism(config)
        dimension = self._secure_config_value(config, "padded_model_dim", int)
        if dimension != 1 << get_exponent(self._secure_config_value(config, "model_dim", int)):
            raise DDGMSecureAggregationError("invalid Poisson worker model dimension")
        subtotal = torch.zeros(dimension, dtype=torch.int64)
        selected = partition.sample_writers()
        if len(set(selected)) != len(selected) or any(writer not in partition.writers for writer in selected):
            raise DDGMSecureAggregationError("invalid local Poisson sample")

        worker_number = self.client_number
        try:
            for writer in selected:
                # BasicClient caches optimizers, loaders and step iterators. Always reset
                # them, even if this was the last writer trained in the previous round.
                self.initialized = False
                self.train_iterator = self.val_iterator = None
                self.client_number = writer
                self.ddgm_returned_vector = None
                writer_config: Config = {**config, "logical_client_id": writer}
                payload, _, _ = self._fit_ddgm_payload(parameters, writer_config)
                if self.client_number != writer or len(payload) != 1:
                    raise DDGMSecureAggregationError("unexpected Poisson writer or update")
                vector = payload[0]
                if vector.dtype != np.int64 or vector.shape != (dimension,):
                    raise DDGMSecureAggregationError("invalid Poisson writer vector")
                subtotal.add_(torch.from_numpy(vector)).remainder_(self.arithmetic_modulus)
        finally:
            self.initialized = False
            self.client_number = worker_number
            self.ddgm_returned_vector = None
        return self._add_noise_and_reduce(subtotal)

    def _fit_ddgm_payload(self, parameters: NDArrays, config: Config) -> tuple[NDArrays, int, dict[str, Scalar]]:
        """Train locally and construct the unmasked DDGM payload inside the client process."""
        _, num_train_samples, metrics = super().fit(parameters, config)
        assert self.ddgm_returned_vector is not None
        payload = [self.ddgm_returned_vector]
        if self.debug_mode:
            assert self.ground_truth_vector is not None
            payload.append(self.ground_truth_vector)
        return payload, num_train_samples, metrics

    @staticmethod
    def _secure_config_value(config: Config, key: str, expected_type: type[_ProtocolValue]) -> _ProtocolValue:
        value = config.get(key)
        if type(value) is not expected_type:
            raise DDGMSecureAggregationError(f"secure-aggregation config {key!r} must be {expected_type.__name__}")
        return cast(_ProtocolValue, value)

    def _secure_context(self, config: Config) -> tuple[str, int, str, int, int]:
        experiment_id = self._secure_config_value(config, SECAGG_EXPERIMENT_KEY, str)
        server_round = self._secure_config_value(config, SECAGG_ROUND_KEY, int)
        session_id = self._secure_config_value(config, SECAGG_SESSION_KEY, str)
        participant_id = self._secure_config_value(config, SECAGG_PARTICIPANT_KEY, int)
        cohort_size = self._secure_config_value(config, SECAGG_COHORT_SIZE_KEY, int)
        if self._secure_config_value(config, "current_server_round", int) != server_round:
            raise DDGMSecureAggregationError("training round differs from secure-aggregation round")
        if self._secure_config_value(config, "expected_clients_per_round", int) != cohort_size:
            raise DDGMSecureAggregationError("training contributor count differs from secure cohort size")
        return experiment_id, server_round, session_id, participant_id, cohort_size

    def _require_matching_secure_state(self, config: Config, expected_stage: str) -> ClientRoundState:
        state = self._secure_aggregation_state
        if state is None or state.stage != expected_stage:
            raise DDGMSecureAggregationError(f"client is not in the expected {expected_stage!r} protocol stage")
        context = self._secure_context(config)
        expected_context = (
            state.experiment_id,
            state.server_round,
            state.session_id,
            state.participant_id,
            state.cohort_size,
        )
        if context != expected_context:
            raise DDGMSecureAggregationError("secure-aggregation message has the wrong round, session, or cohort")
        if parse_assignment(config, state.participant_id) != state.assignment:
            raise DDGMSecureAggregationError("logical writer assignment changed during secure aggregation")
        return state

    @staticmethod
    def _secure_metrics(state: ClientRoundState, stage: str) -> dict[str, Scalar]:
        metrics: dict[str, Scalar] = {
            SECAGG_STAGE_KEY: stage,
            SECAGG_EXPERIMENT_KEY: state.experiment_id,
            SECAGG_ROUND_KEY: state.server_round,
            SECAGG_SESSION_KEY: state.session_id,
            SECAGG_PARTICIPANT_KEY: state.participant_id,
        }
        if state.cohort_digest is not None:
            metrics[SECAGG_COHORT_DIGEST_KEY] = state.cohort_digest
        if isinstance(state.assignment, LogicalAssignment):
            metrics["logical_client_id"] = state.assignment.client_id
        return metrics

    def _secure_setup(self, config: Config) -> tuple[NDArrays, int, dict[str, Scalar]]:
        context = self._secure_context(config)
        experiment_id, server_round, session_id, participant_id, cohort_size = context
        last_round = self._last_secure_round_by_experiment.get(experiment_id, 0)
        if server_round <= last_round:
            raise DDGMSecureAggregationError("replayed or non-increasing secure-aggregation round")
        active_state = self._secure_aggregation_state
        if active_state is not None and active_state.server_round >= server_round:
            raise DDGMSecureAggregationError("duplicate or out-of-order secure-aggregation setup")

        state = generate_client_round_state(
            experiment_id=experiment_id,
            server_round=server_round,
            session_id=session_id,
            participant_id=participant_id,
            cohort_size=cohort_size,
        )
        state.assignment = parse_assignment(config, participant_id)
        if isinstance(state.assignment, PoissonPartition) and (
            self.privacy_settings.get("n_clients", state.assignment.population) != state.assignment.population
            or self.privacy_settings.get("n_worker_clients", cohort_size) != cohort_size
            or self.privacy_settings.get("clients_per_round", cohort_size) != cohort_size
        ):
            raise DDGMSecureAggregationError("server Poisson population differs from local settings")
        self._secure_aggregation_state = state
        payload = [
            np.frombuffer(state.mask_public_key, dtype=np.uint8).copy(),
            np.frombuffer(state.signing_public_key, dtype=np.uint8).copy(),
        ]
        return payload, 0, self._secure_metrics(state, SECAGG_STAGE_SETUP)

    def _secure_attest(self, config: Config) -> tuple[NDArrays, int, dict[str, Scalar]]:
        state = self._require_matching_secure_state(config, SECAGG_STAGE_SETUP)
        roster_payload = self._secure_config_value(config, SECAGG_ROSTER_KEY, bytes)
        supplied_digest = self._secure_config_value(config, SECAGG_COHORT_DIGEST_KEY, bytes)
        neighbor_count = self._secure_config_value(config, SECAGG_NEIGHBOR_COUNT_KEY, int)
        roster = parse_roster(roster_payload, expected_size=state.cohort_size)
        own_entry = roster[state.participant_id - 1]
        assignment_digest = state.assignment.digest() if state.assignment is not None else bytes(32)
        if own_entry.assignment_digest != assignment_digest:
            raise DDGMSecureAggregationError("roster does not match this client's logical assignment")
        if isinstance(state.assignment, PoissonPartition):
            for entry in roster:
                partition = PoissonPartition(entry.participant_id, state.cohort_size, state.assignment.population)
                if entry.assignment_digest != partition.digest():
                    raise DDGMSecureAggregationError("roster contains inconsistent Poisson partitions")
        if (
            own_entry.participant_id != state.participant_id
            or own_entry.mask_public_key != state.mask_public_key
            or own_entry.signing_public_key != state.signing_public_key
        ):
            raise DDGMSecureAggregationError("server changed this client's public keys in the cohort roster")
        computed_digest = compute_cohort_digest(
            experiment_id=state.experiment_id,
            server_round=state.server_round,
            session_id=state.session_id,
            neighbor_count=neighbor_count,
            roster_payload=roster_payload,
        )
        if not secrets.compare_digest(computed_digest, supplied_digest):
            raise DDGMSecureAggregationError("server supplied an inconsistent cohort digest")

        state.roster = roster
        state.cohort_digest = computed_digest
        state.neighbor_count = neighbor_count
        signature = sign_cohort(state, computed_digest)
        state.stage = SECAGG_STAGE_ATTEST
        return (
            [np.frombuffer(signature, dtype=np.uint8).copy()],
            0,
            self._secure_metrics(state, SECAGG_STAGE_ATTEST),
        )

    def _secure_collect(self, parameters: NDArrays, config: Config) -> tuple[NDArrays, int, dict[str, Scalar]]:
        state = self._require_matching_secure_state(config, SECAGG_STAGE_ATTEST)
        if int(config.get("arithmetic_modulus", 0)) != 2**16:
            raise DDGMSecureAggregationError("the cryptographic DDGM transport requires arithmetic_modulus=65536")
        supplied_digest = self._secure_config_value(config, SECAGG_COHORT_DIGEST_KEY, bytes)
        if state.cohort_digest is None or not secrets.compare_digest(state.cohort_digest, supplied_digest):
            raise DDGMSecureAggregationError("masked-vector request has an inconsistent cohort digest")
        attestations_payload = self._secure_config_value(config, SECAGG_ATTESTATIONS_KEY, bytes)
        attestations = parse_attestations(attestations_payload, expected_size=state.cohort_size)
        assert state.roster is not None
        verify_attestations(state.roster, state.cohort_digest, attestations)

        # Consume the transcript before sampling so a failed fit cannot be retried to resample writers.
        self._last_secure_round_by_experiment[state.experiment_id] = state.server_round
        self._secure_aggregation_state = None
        if isinstance(state.assignment, PoissonPartition):
            vector = self._fit_poisson_payload(parameters, config, state.assignment)
        else:
            payload, _, _ = self._fit_ddgm_payload(parameters, config)
            if state.assignment is not None and self.client_number != state.assignment.client_id:
                raise DDGMSecureAggregationError("worker did not train the assigned logical writer")
            if self.debug_mode or len(payload) != 1:
                raise DDGMSecureAggregationError("secure mode cannot emit a raw debug update")
            vector = payload[0]
        masked_vector = mask_uint16_vector(vector, state)
        self.ddgm_returned_vector = None
        metrics = self._secure_metrics(state, SECAGG_STAGE_COLLECT)
        return [masked_vector], 1, metrics

    def fit(self, parameters: NDArrays, config: Config) -> tuple[NDArrays, int, dict[str, Scalar]]:
        """Run a secure protocol stage, or use the explicit plaintext debug transport."""
        stage = config.get(SECAGG_STAGE_KEY)
        debug_mode = config_flag(config, "debug_mode")
        if debug_mode != self.debug_mode:
            raise DDGMSecureAggregationError("server and local debug_mode must agree")
        if config_flag(config, "poisson_sampling") != self.poisson_sampling:
            raise DDGMSecureAggregationError("server and local poisson_sampling must agree")
        if self._require_dp and not config_flag(config, "enable_dp"):
            raise DDGMSecureAggregationError("server disabled locally required DDGM noise")
        if stage is None:
            if not debug_mode:
                raise DDGMSecureAggregationError(
                    "cryptography is required when debug_mode is false; no secure-aggregation stage was supplied"
                )
            return self._fit_ddgm_payload(parameters, config)
        if debug_mode:
            raise DDGMSecureAggregationError("debug_mode cannot be combined with a secure-aggregation stage")
        if stage == SECAGG_STAGE_SETUP:
            return self._secure_setup(config)
        if stage == SECAGG_STAGE_ATTEST:
            return self._secure_attest(config)
        if stage == SECAGG_STAGE_COLLECT:
            return self._secure_collect(parameters, config)
        raise DDGMSecureAggregationError(f"unknown secure-aggregation stage {stage!r}")
