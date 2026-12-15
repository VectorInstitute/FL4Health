from dataclasses import replace

import numpy as np
import pytest

from fl4health.security import ddgm_secure_aggregation as secagg
from fl4health.security.ddgm_secure_aggregation import (
    SECAGG_STAGE_ATTEST,
    DDGMSecureAggregationError,
    LogicalAssignment,
    ParticipantPublicKeys,
    PoissonPartition,
    aggregate_masked_vectors,
    compute_cohort_digest,
    generate_client_round_state,
    mask_uint16_vector,
    parse_assignment,
    parse_attestations,
    parse_roster,
    peer_ids,
    serialize_attestations,
    serialize_roster,
    sign_cohort,
    verify_attestations,
)


@pytest.mark.parametrize("population,workers", [(3400, 100), (13, 5)])
def test_poisson_partitions_cover_each_writer_once(population: int, workers: int) -> None:
    shards = [PoissonPartition(slot, workers, population) for slot in range(1, workers + 1)]
    assert [writer for shard in shards for writer in shard.writers] == list(range(population))
    assert len({shard.digest() for shard in shards}) == workers
    assert max(len(shard.writers) for shard in shards) == (population + workers - 1) // workers


def test_poisson_trials_are_independent_integer_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    # Two workers, ten logical writers, q=2/10. Check the exact threshold and
    # that the sampler neither truncates nor refills a realized sample.
    trials = iter([1, 2, 0, 9, 1, 3, 7, 4, 2, 9])

    def draw(bound: int) -> int:
        assert bound == 10
        return next(trials)

    monkeypatch.setattr(secagg.secrets, "randbelow", draw)
    assert PoissonPartition(1, 2, 10).sample_writers() == [0, 2, 4]
    assert PoissonPartition(2, 2, 10).sample_writers() == []
    assert list(trials) == []


def test_poisson_assignments_exclude_server_chosen_samples() -> None:
    config = {"poisson_sampling": True, "logical_population_size": 10, "expected_clients_per_round": 2}
    assert parse_assignment(config, 2) == PoissonPartition(2, 2, 10)
    for key in ("logical_client_id", "logical_sampling_seed", secagg.SECAGG_ASSIGNMENT_SALT_KEY):
        with pytest.raises(DDGMSecureAggregationError, match="forbids"):
            parse_assignment({**config, key: 1}, 1)
    with pytest.raises(DDGMSecureAggregationError, match="partition"):
        parse_assignment(config, 3)


def prepare_cohort(size: int, neighbor_count: int):
    states = [
        generate_client_round_state(
            experiment_id="experiment",
            server_round=7,
            session_id="session",
            participant_id=index + 1,
            cohort_size=size,
        )
        for index in range(size)
    ]
    roster_payload = serialize_roster(
        [
            ParticipantPublicKeys(state.participant_id, state.mask_public_key, state.signing_public_key)
            for state in states
        ]
    )
    roster = parse_roster(roster_payload, expected_size=size)
    digest = compute_cohort_digest(
        experiment_id="experiment",
        server_round=7,
        session_id="session",
        neighbor_count=neighbor_count,
        roster_payload=roster_payload,
    )
    attestations = {state.participant_id: sign_cohort(state, digest) for state in states}
    attestation_payload = serialize_attestations(attestations, cohort_size=size)
    parsed_attestations = parse_attestations(attestation_payload, expected_size=size)
    verify_attestations(roster, digest, parsed_attestations)
    for state in states:
        state.roster = roster
        state.cohort_digest = digest
        state.neighbor_count = neighbor_count
        state.stage = SECAGG_STAGE_ATTEST
    return states, roster_payload, digest, attestation_payload


@pytest.mark.parametrize("size,neighbor_count", [(2, 1), (5, 4), (6, 2)])
def test_cryptographic_sum_matches_plaintext_modular_oracle(size: int, neighbor_count: int) -> None:
    states, _, _, _ = prepare_cohort(size, neighbor_count)
    boundary_values = np.array([0, 1, 32767, 32768, 65534, 65535], dtype=np.int64)
    random_values = np.random.default_rng(42).integers(0, 65536, size=257, dtype=np.int64)
    test_values = np.concatenate((boundary_values, random_values))
    vectors = [np.remainder(test_values + index * 12345, 65536).astype(np.int64) for index in range(size)]

    masked_vectors = [mask_uint16_vector(vector, state) for vector, state in zip(vectors, states)]
    secure_sum = aggregate_masked_vectors(masked_vectors, expected_dimension=test_values.size)
    plaintext_sum = np.remainder(np.stack(vectors).sum(axis=0), 65536).astype(np.uint16)

    assert np.array_equal(secure_sum, plaintext_sum)
    assert all(not np.array_equal(masked, vector.astype(np.uint16)) for masked, vector in zip(masked_vectors, vectors))


def test_sparse_masking_graph_is_symmetric() -> None:
    for participant_id in range(1, 7):
        for peer_id in peer_ids(participant_id, cohort_size=6, neighbor_count=2):
            assert participant_id in peer_ids(peer_id, cohort_size=6, neighbor_count=2)


def test_masks_cancel_across_stream_chunks() -> None:
    states, _, _, _ = prepare_cohort(4, 2)
    size = (1 << 18) + 13
    vectors = [np.arange(size, dtype=np.int64) * i % 65536 for i in range(1, 5)]
    masked = [mask_uint16_vector(vector, state) for vector, state in zip(vectors, states)]
    actual = aggregate_masked_vectors(masked, expected_dimension=size)
    assert np.array_equal(actual, np.sum(vectors, axis=0) % 65536)


def test_signed_roster_commits_to_salted_writer_assignment() -> None:
    _, original, _, attestations = prepare_cohort(2, 1)
    first, second = parse_roster(original)
    writer = LogicalAssignment(13, 3400, bytes(range(32)))
    assert writer.digest() != replace(writer, client_id=23).digest()
    assert writer.digest() != replace(writer, population=3401).digest()
    assert writer.digest() != replace(writer, salt=bytes(32)).digest()
    changed = serialize_roster([replace(first, assignment_digest=writer.digest()), second])
    assert writer.salt not in changed
    roster = parse_roster(changed)
    assert roster[0].assignment_digest == writer.digest()
    digest = compute_cohort_digest(
        experiment_id="experiment", server_round=7, session_id="session", neighbor_count=1, roster_payload=changed
    )
    with pytest.raises(DDGMSecureAggregationError, match="participant"):
        verify_attestations(roster, digest, parse_attestations(attestations, expected_size=2))
    with pytest.raises(DDGMSecureAggregationError):
        parse_roster(b"DDGMRS1\0" + changed[8:])


def test_cohort_digest_binds_round_session_roster_and_graph() -> None:
    _, roster_payload, digest, _ = prepare_cohort(4, 2)
    changed_round = compute_cohort_digest(
        experiment_id="experiment",
        server_round=8,
        session_id="session",
        neighbor_count=2,
        roster_payload=roster_payload,
    )
    changed_session = compute_cohort_digest(
        experiment_id="experiment",
        server_round=7,
        session_id="another-session",
        neighbor_count=2,
        roster_payload=roster_payload,
    )
    changed_graph = compute_cohort_digest(
        experiment_id="experiment",
        server_round=7,
        session_id="session",
        neighbor_count=3,
        roster_payload=roster_payload,
    )

    assert len({digest, changed_round, changed_session, changed_graph}) == 4


def test_tampered_or_incomplete_attestations_are_rejected() -> None:
    states, _, digest, attestation_payload = prepare_cohort(4, 2)
    roster = states[0].roster
    assert roster is not None
    attestations = parse_attestations(attestation_payload, expected_size=4)
    tampered = dict(attestations)
    tampered[2] = bytes([tampered[2][0] ^ 1]) + tampered[2][1:]

    with pytest.raises(DDGMSecureAggregationError, match="participant 2"):
        verify_attestations(roster, digest, tampered)
    with pytest.raises(DDGMSecureAggregationError, match="every participant"):
        serialize_attestations({key: value for key, value in attestations.items() if key != 3}, cohort_size=4)


def test_malformed_vectors_and_rosters_are_rejected() -> None:
    states, roster_payload, _, _ = prepare_cohort(2, 1)
    with pytest.raises(DDGMSecureAggregationError, match="np.int64"):
        mask_uint16_vector(np.zeros(2, dtype=np.uint16), states[0])
    with pytest.raises(DDGMSecureAggregationError, match="outside"):
        mask_uint16_vector(np.array([0, 65536], dtype=np.int64), states[1])
    with pytest.raises(DDGMSecureAggregationError, match="invalid length"):
        parse_roster(roster_payload + b"x")
    with pytest.raises(DDGMSecureAggregationError, match="np.uint16"):
        aggregate_masked_vectors([np.zeros(2, dtype=np.int64)], expected_dimension=2)
