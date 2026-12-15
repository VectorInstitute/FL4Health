"""
Cryptographic integer secure-sum primitives for DDGM.

This module implements the no-dropout variant used by the DDGM Flower transport.
Clients mask canonical ``uint16`` residue vectors with cancelling pairwise masks.
The server can add the masked vectors, but it never receives an unmasked client
vector.  Roster attestations bind every upload to one experiment, round, session,
and cohort.

The protocol assumes authenticated, confidential client/server channels and an
honest-but-curious server.  It deliberately releases no aggregate after a dropout;
there is no Shamir recovery path whose threshold could silently weaken DDGM's
fixed-noise-share accounting.
"""

from __future__ import annotations

import hashlib
import secrets
import struct
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


SECAGG_STAGE_KEY = "ddgm_secagg_stage"
SECAGG_STAGE_SETUP = "setup"
SECAGG_STAGE_ATTEST = "attest"
SECAGG_STAGE_COLLECT = "collect"
SECAGG_EXPERIMENT_KEY = "ddgm_secagg_experiment_id"
SECAGG_SESSION_KEY = "ddgm_secagg_session_id"
SECAGG_ROUND_KEY = "ddgm_secagg_round"
SECAGG_PARTICIPANT_KEY = "ddgm_secagg_participant_id"
SECAGG_COHORT_SIZE_KEY = "ddgm_secagg_cohort_size"
SECAGG_NEIGHBOR_COUNT_KEY = "ddgm_secagg_neighbor_count"
SECAGG_ROSTER_KEY = "ddgm_secagg_roster"
SECAGG_COHORT_DIGEST_KEY = "ddgm_secagg_cohort_digest"
SECAGG_ATTESTATIONS_KEY = "ddgm_secagg_attestations"
SECAGG_ASSIGNMENT_SALT_KEY = "ddgm_secagg_assignment_salt"
ASSIGNMENT_SALT_BYTES = 32
PUBLIC_KEY_BYTES = 32
SIGNATURE_BYTES = 64
MIN_COHORT_SIZE = 2
_SHA256_BYTES = hashlib.sha256().digest_size
_MAX_IDENTIFIER_BYTES = 256

_ROSTER_MAGIC = b"DDGMRS2\0"
_ATTESTATION_MAGIC = b"DDGMAT1\0"
_ROSTER_HEADER = struct.Struct(">8sI")
_ROSTER_ENTRY = struct.Struct(">Q32s32s32s")
_ATTESTATION_HEADER = struct.Struct(">8sI")
_ATTESTATION_ENTRY = struct.Struct(">Q64s")
_UINT16_MODULUS = 1 << 16
_MASK_CHUNK_ELEMENTS = 1 << 18


class DDGMSecureAggregationError(ValueError):
    """Raised when a secure-aggregation message or invariant is invalid."""


def config_flag(config: Mapping[str, object], key: str, default: bool = False) -> bool:
    """Reject ambiguous settings such as the nonempty string 'false'."""
    value = config.get(key, default)
    if not isinstance(value, bool):
        raise DDGMSecureAggregationError(f"{key} must be a boolean")
    return value


@dataclass(frozen=True)
class LogicalAssignment:
    """Bind one private writer assignment to a roster slot without broadcasting the writer ID."""

    client_id: int
    population: int
    salt: bytes

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> LogicalAssignment | None:
        fields = ("logical_client_id", "logical_population_size", SECAGG_ASSIGNMENT_SALT_KEY)
        if not any(key in config for key in fields):
            return None
        client_id = config.get("logical_client_id")
        population = config.get("logical_population_size")
        salt = config.get(SECAGG_ASSIGNMENT_SALT_KEY)
        if type(client_id) is not int or type(population) is not int or not 0 <= client_id < population < 2**63:
            raise DDGMSecureAggregationError("invalid logical writer assignment")
        if not isinstance(salt, bytes) or len(salt) != ASSIGNMENT_SALT_BYTES:
            raise DDGMSecureAggregationError("logical assignment requires a private 32-byte salt")
        return cls(client_id, population, salt)

    def digest(self) -> bytes:
        return hashlib.sha256(
            b"FL4Health-DDGM-writer-v1" + self.salt + struct.pack(">QQ", self.client_id, self.population)
        ).digest()


@dataclass(frozen=True)
class PoissonPartition:
    """Public partition of candidate writers bound to a one-based SecAgg roster slot."""

    participant_id: int
    workers: int
    population: int

    def __post_init__(self) -> None:
        """Check the public roster and population bounds before sampling."""
        if (
            not 1 <= self.participant_id <= self.workers
            or not MIN_COHORT_SIZE <= self.workers < self.population < 2**63
        ):
            raise DDGMSecureAggregationError("invalid Poisson worker partition")

    @property
    def writers(self) -> range:
        """Return a disjoint interval, including the remainder for uneven populations."""
        return range(
            (self.participant_id - 1) * self.population // self.workers,
            self.participant_id * self.population // self.workers,
        )

    def sample_writers(self) -> list[int]:
        """Perform one private Bernoulli trial per writer with exact probability workers/population."""
        return [writer for writer in self.writers if secrets.randbelow(self.population) < self.workers]

    def digest(self) -> bytes:
        """Commit to the public sampling rule. The realized sample never enters the transcript."""
        return hashlib.sha256(
            b"FL4Health-DDGM-Poisson-v1" + struct.pack(">QQQ", self.participant_id, self.workers, self.population)
        ).digest()


def parse_assignment(config: Mapping[str, object], participant_id: int) -> LogicalAssignment | PoissonPartition | None:
    """Decode a fixed assignment or the parameters of a local independent sample."""
    if not config_flag(config, "poisson_sampling"):
        return LogicalAssignment.from_config(config)
    if "logical_client_id" in config or SECAGG_ASSIGNMENT_SALT_KEY in config or "logical_sampling_seed" in config:
        raise DDGMSecureAggregationError("Poisson sampling forbids server-selected writers or sampling seeds")
    population = config.get("logical_population_size")
    workers = config.get("expected_clients_per_round")
    if type(population) is not int or type(workers) is not int:
        raise DDGMSecureAggregationError("invalid Poisson population or worker count")
    return PoissonPartition(participant_id, workers, population)


@dataclass(frozen=True)
class ParticipantPublicKeys:
    """Public key material bound to one protocol participant ID."""

    participant_id: int
    mask_public_key: bytes
    signing_public_key: bytes
    assignment_digest: bytes = bytes(_SHA256_BYTES)


@dataclass
class ClientRoundState:
    """Ephemeral client secrets and transcript state for one DDGM round."""

    experiment_id: str
    server_round: int
    session_id: str
    participant_id: int
    cohort_size: int
    mask_private_key: X25519PrivateKey
    signing_private_key: Ed25519PrivateKey
    mask_public_key: bytes
    signing_public_key: bytes
    stage: str = SECAGG_STAGE_SETUP
    roster: tuple[ParticipantPublicKeys, ...] | None = None
    cohort_digest: bytes | None = None
    neighbor_count: int | None = None
    assignment: LogicalAssignment | PoissonPartition | None = None


def _length_prefixed(value: bytes) -> bytes:
    return len(value).to_bytes(4, "big") + value


def _validate_identifier(name: str, value: str) -> None:
    encoded = value.encode("utf-8")
    if not encoded or len(encoded) > _MAX_IDENTIFIER_BYTES:
        raise DDGMSecureAggregationError(f"{name} must encode to between 1 and 256 bytes")


def generate_client_round_state(
    *,
    experiment_id: str,
    server_round: int,
    session_id: str,
    participant_id: int,
    cohort_size: int,
) -> ClientRoundState:
    """Create fresh X25519 and Ed25519 keys for one bound protocol round."""
    _validate_identifier("experiment_id", experiment_id)
    _validate_identifier("session_id", session_id)
    if server_round <= 0:
        raise DDGMSecureAggregationError("server_round must be positive")
    if cohort_size < MIN_COHORT_SIZE:
        raise DDGMSecureAggregationError("secure aggregation requires at least two clients")
    if not 1 <= participant_id <= cohort_size:
        raise DDGMSecureAggregationError("participant_id is outside the cohort")

    mask_private_key = X25519PrivateKey.generate()
    signing_private_key = Ed25519PrivateKey.generate()
    raw = serialization.Encoding.Raw
    public = serialization.PublicFormat.Raw
    return ClientRoundState(
        experiment_id=experiment_id,
        server_round=server_round,
        session_id=session_id,
        participant_id=participant_id,
        cohort_size=cohort_size,
        mask_private_key=mask_private_key,
        signing_private_key=signing_private_key,
        mask_public_key=mask_private_key.public_key().public_bytes(raw, public),
        signing_public_key=signing_private_key.public_key().public_bytes(raw, public),
    )


def serialize_roster(participants: list[ParticipantPublicKeys] | tuple[ParticipantPublicKeys, ...]) -> bytes:
    """Serialize a sorted public-key roster without executable object formats."""
    ordered = sorted(participants, key=lambda participant: participant.participant_id)
    if len(ordered) < MIN_COHORT_SIZE:
        raise DDGMSecureAggregationError("a secure-aggregation roster requires at least two participants")
    expected_ids = list(range(1, len(ordered) + 1))
    if [participant.participant_id for participant in ordered] != expected_ids:
        raise DDGMSecureAggregationError("roster participant IDs must be unique and contiguous from one")

    entries: list[bytes] = []
    all_public_keys: list[bytes] = []
    for participant in ordered:
        if any(len(key) != PUBLIC_KEY_BYTES for key in (participant.mask_public_key, participant.signing_public_key)):
            raise DDGMSecureAggregationError("roster public keys must be 32 bytes")
        if len(participant.assignment_digest) != _SHA256_BYTES:
            raise DDGMSecureAggregationError("roster assignment digests must be 32 bytes")
        all_public_keys.extend((participant.mask_public_key, participant.signing_public_key))
        entries.append(
            _ROSTER_ENTRY.pack(
                participant.participant_id,
                participant.mask_public_key,
                participant.signing_public_key,
                participant.assignment_digest,
            )
        )
    if len(set(all_public_keys)) != len(all_public_keys):
        raise DDGMSecureAggregationError("every roster public key must be unique")
    return _ROSTER_HEADER.pack(_ROSTER_MAGIC, len(ordered)) + b"".join(entries)


def parse_roster(payload: bytes, *, expected_size: int | None = None) -> tuple[ParticipantPublicKeys, ...]:
    """Parse and validate the fixed-width secure-aggregation roster."""
    if len(payload) < _ROSTER_HEADER.size:
        raise DDGMSecureAggregationError("roster payload is truncated")
    magic, count = _ROSTER_HEADER.unpack_from(payload)
    if magic != _ROSTER_MAGIC:
        raise DDGMSecureAggregationError("roster payload has the wrong protocol version")
    if expected_size is not None and count != expected_size:
        raise DDGMSecureAggregationError(f"roster contains {count} clients, expected {expected_size}")
    expected_length = _ROSTER_HEADER.size + count * _ROSTER_ENTRY.size
    if len(payload) != expected_length:
        raise DDGMSecureAggregationError("roster payload has an invalid length")

    participants = []
    offset = _ROSTER_HEADER.size
    for _ in range(count):
        participants.append(ParticipantPublicKeys(*_ROSTER_ENTRY.unpack_from(payload, offset)))
        offset += _ROSTER_ENTRY.size
    # Re-serialization performs all ordering, ID, key-size, and uniqueness validation.
    if serialize_roster(participants) != payload:
        raise DDGMSecureAggregationError("roster payload is not in canonical order")
    return tuple(participants)


def validate_neighbor_count(cohort_size: int, neighbor_count: int) -> None:
    """Validate the degree of the symmetric circulant masking graph."""
    if cohort_size < MIN_COHORT_SIZE:
        raise DDGMSecureAggregationError("secure aggregation requires at least two clients")
    if not 1 <= neighbor_count < cohort_size:
        raise DDGMSecureAggregationError("neighbor_count must be in [1, cohort_size)")
    if neighbor_count != cohort_size - 1 and neighbor_count % 2:
        raise DDGMSecureAggregationError("a non-complete circulant graph requires an even neighbor_count")


def peer_ids(participant_id: int, cohort_size: int, neighbor_count: int) -> tuple[int, ...]:
    """Return a deterministic symmetric set of pairwise-mask peers."""
    validate_neighbor_count(cohort_size, neighbor_count)
    if not 1 <= participant_id <= cohort_size:
        raise DDGMSecureAggregationError("participant_id is outside the cohort")
    if neighbor_count == cohort_size - 1:
        return tuple(candidate for candidate in range(1, cohort_size + 1) if candidate != participant_id)

    half = neighbor_count // 2
    zero_based = participant_id - 1
    peers = {((zero_based + offset) % cohort_size) + 1 for offset in range(-half, half + 1) if offset != 0}
    if len(peers) != neighbor_count or participant_id in peers:
        raise DDGMSecureAggregationError("failed to construct the configured masking graph")
    return tuple(sorted(peers))


def compute_cohort_digest(
    *,
    experiment_id: str,
    server_round: int,
    session_id: str,
    neighbor_count: int,
    roster_payload: bytes,
) -> bytes:
    """Hash every value that defines a secure-aggregation cohort."""
    _validate_identifier("experiment_id", experiment_id)
    _validate_identifier("session_id", session_id)
    roster = parse_roster(roster_payload)
    validate_neighbor_count(len(roster), neighbor_count)
    if server_round <= 0:
        raise DDGMSecureAggregationError("server_round must be positive")
    transcript = b"".join(
        (
            b"FL4Health-DDGM-SecAgg-v1",
            _length_prefixed(experiment_id.encode("utf-8")),
            server_round.to_bytes(8, "big"),
            _length_prefixed(session_id.encode("utf-8")),
            neighbor_count.to_bytes(4, "big"),
            _length_prefixed(roster_payload),
        )
    )
    return hashlib.sha256(transcript).digest()


def sign_cohort(state: ClientRoundState, digest: bytes) -> bytes:
    """Sign the bound cohort digest with the client's ephemeral signing key."""
    if len(digest) != _SHA256_BYTES:
        raise DDGMSecureAggregationError("cohort digest must be 32 bytes")
    return state.signing_private_key.sign(b"FL4Health-DDGM-cohort-attestation-v1" + digest)


def serialize_attestations(attestations: dict[int, bytes], *, cohort_size: int) -> bytes:
    """Serialize one fixed-size signature for every cohort member."""
    expected_ids = list(range(1, cohort_size + 1))
    if sorted(attestations) != expected_ids:
        raise DDGMSecureAggregationError("attestations must contain every participant exactly once")
    entries = []
    for participant_id in expected_ids:
        signature = attestations[participant_id]
        if len(signature) != SIGNATURE_BYTES:
            raise DDGMSecureAggregationError("Ed25519 attestations must be 64 bytes")
        entries.append(_ATTESTATION_ENTRY.pack(participant_id, signature))
    return _ATTESTATION_HEADER.pack(_ATTESTATION_MAGIC, cohort_size) + b"".join(entries)


def parse_attestations(payload: bytes, *, expected_size: int) -> dict[int, bytes]:
    """Parse the fixed-width cohort attestation bundle."""
    if len(payload) < _ATTESTATION_HEADER.size:
        raise DDGMSecureAggregationError("attestation payload is truncated")
    magic, count = _ATTESTATION_HEADER.unpack_from(payload)
    if magic != _ATTESTATION_MAGIC or count != expected_size:
        raise DDGMSecureAggregationError("attestation payload has the wrong version or cohort size")
    expected_length = _ATTESTATION_HEADER.size + count * _ATTESTATION_ENTRY.size
    if len(payload) != expected_length:
        raise DDGMSecureAggregationError("attestation payload has an invalid length")
    attestations: dict[int, bytes] = {}
    offset = _ATTESTATION_HEADER.size
    for _ in range(count):
        participant_id, signature = _ATTESTATION_ENTRY.unpack_from(payload, offset)
        if participant_id in attestations:
            raise DDGMSecureAggregationError("duplicate participant attestation")
        attestations[participant_id] = signature
        offset += _ATTESTATION_ENTRY.size
    if sorted(attestations) != list(range(1, expected_size + 1)):
        raise DDGMSecureAggregationError("attestation participant IDs are incomplete")
    return attestations


def verify_attestations(
    roster: tuple[ParticipantPublicKeys, ...],
    digest: bytes,
    attestations: dict[int, bytes],
) -> None:
    """Verify that every listed participant signed the identical cohort digest."""
    if sorted(attestations) != [participant.participant_id for participant in roster]:
        raise DDGMSecureAggregationError("attestation set does not match the roster")
    message = b"FL4Health-DDGM-cohort-attestation-v1" + digest
    for participant in roster:
        try:
            Ed25519PublicKey.from_public_bytes(participant.signing_public_key).verify(
                attestations[participant.participant_id],
                message,
            )
        except (InvalidSignature, ValueError) as error:
            raise DDGMSecureAggregationError(
                f"invalid cohort attestation from participant {participant.participant_id}"
            ) from error


def _mask_cipher(
    *,
    state: ClientRoundState,
    peer: ParticipantPublicKeys,
    cohort_digest: bytes,
) -> Cipher:
    low_id, high_id = sorted((state.participant_id, peer.participant_id))
    shared_secret = state.mask_private_key.exchange(X25519PublicKey.from_public_bytes(peer.mask_public_key))
    info = b"".join(
        (
            b"FL4Health-DDGM-pairwise-mask-v1",
            low_id.to_bytes(8, "big"),
            high_id.to_bytes(8, "big"),
        )
    )
    key_and_nonce = HKDF(
        algorithm=hashes.SHA256(),
        length=48,
        salt=cohort_digest,
        info=info,
    ).derive(shared_secret)
    return Cipher(algorithms.ChaCha20(key_and_nonce[:32], key_and_nonce[32:]), mode=None)


def mask_uint16_vector(vector: np.ndarray, state: ClientRoundState) -> np.ndarray:
    """Apply cancelling ChaCha20 pairwise masks to one canonical DDGM vector."""
    if state.stage != SECAGG_STAGE_ATTEST:
        raise DDGMSecureAggregationError("client is not ready to mask a DDGM vector")
    if state.roster is None or state.cohort_digest is None or state.neighbor_count is None:
        raise DDGMSecureAggregationError("client cohort state is incomplete")
    if vector.dtype != np.int64 or vector.ndim != 1:
        raise DDGMSecureAggregationError("DDGM input must be a one-dimensional np.int64 vector")
    if np.any(vector < 0) or np.any(vector >= _UINT16_MODULUS):
        raise DDGMSecureAggregationError("DDGM input contains values outside Z_65536")

    roster_by_id = {participant.participant_id: participant for participant in state.roster}
    masked = vector.astype(np.uint16, copy=True)
    zero_chunk = bytes(_MASK_CHUNK_ELEMENTS * 2)
    for peer_id in peer_ids(state.participant_id, state.cohort_size, state.neighbor_count):
        peer = roster_by_id[peer_id]
        encryptor = _mask_cipher(state=state, peer=peer, cohort_digest=state.cohort_digest).encryptor()
        add_mask = state.participant_id < peer_id
        for start in range(0, masked.size, _MASK_CHUNK_ELEMENTS):
            end = min(masked.size, start + _MASK_CHUNK_ELEMENTS)
            byte_count = (end - start) * 2
            mask = np.frombuffer(encryptor.update(zero_chunk[:byte_count]), dtype="<u2")
            if add_mask:
                np.add(masked[start:end], mask, out=masked[start:end], casting="unsafe")
            else:
                np.subtract(masked[start:end], mask, out=masked[start:end], casting="unsafe")
    state.stage = SECAGG_STAGE_COLLECT
    return masked


def aggregate_masked_vectors(vectors: list[np.ndarray], *, expected_dimension: int) -> np.ndarray:
    """Return the exact modular sum of masked uint16 vectors."""
    if not vectors:
        raise DDGMSecureAggregationError("cannot aggregate an empty masked-vector list")
    aggregate = np.zeros(expected_dimension, dtype=np.uint16)
    for index, vector in enumerate(vectors):
        if vector.dtype != np.uint16:
            raise DDGMSecureAggregationError(f"masked vector {index} must use np.uint16")
        if vector.shape != (expected_dimension,):
            raise DDGMSecureAggregationError(
                f"masked vector {index} has shape {vector.shape}, expected {(expected_dimension,)}"
            )
        np.add(aggregate, vector, out=aggregate, casting="unsafe")
    return aggregate
