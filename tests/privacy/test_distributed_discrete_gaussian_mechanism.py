import math

import numpy as np
import pytest
import torch

from fl4health.privacy.distributed_discrete_gaussian_accountant import (
    DDGaussAccountant,
    _poisson_subsampled_rdp,
    _subsampled_rdp,
    calibrate_ddgauss,
    get_heuristic_granularity,
    rounded_l2_norm_bound,
)
from fl4health.privacy_mechanisms import discrete_gaussian_mechanism as sampler
from fl4health.privacy_mechanisms.discrete_gaussian_mechanism import (
    fwht,
    generate_discrete_gaussian_vector,
    shift_transform_torch,
)
from fl4health.privacy_mechanisms.slow_discrete_gaussian_mechanism import (
    calculate_l2_upper_bound,
    clip_vector,
    generate_random_sign_vector,
    pad_zeros,
    randomized_rounding,
)
from fl4health.servers.secure_aggregation_utils import (
    get_arithmetic_modulus,
    get_model_dimension,
    tensor_shape_to_parameter_count,
    unvectorize_model,
    vectorize_model,
)


def test_rounding_bound_matches_paper_and_reference() -> None:
    clip, gamma, dim, beta = 3.0, 0.01, 1024, 0.06
    bound_1 = clip / gamma + math.sqrt(dim)
    bound_2 = math.sqrt(
        (clip / gamma) ** 2 + dim / 4 + math.sqrt(2 * math.log(1 / beta)) * (clip / gamma + math.sqrt(dim) / 2)
    )
    expected = min(bound_1, bound_2)
    assert calculate_l2_upper_bound(clip, gamma, dim, beta) == pytest.approx(expected)
    assert rounded_l2_norm_bound(clip / gamma, beta, dim) == pytest.approx(expected)
    assert calculate_l2_upper_bound(clip, gamma, dim, 0) == pytest.approx(bound_1)


def test_global_clipping_enforces_bound_and_preserves_direction() -> None:
    vector = torch.tensor([3.0, 4.0, 0.0], dtype=torch.float32)
    clipped_scaled = clip_vector(vector, clip=2.5, granularity=0.25)
    assert clipped_scaled.dtype == torch.float64
    assert torch.linalg.vector_norm(clipped_scaled).item() <= 10.0 * (1 + 1e-12)
    assert torch.allclose(clipped_scaled, torch.tensor([6.0, 8.0, 0.0], dtype=torch.float64))

    zero = clip_vector(torch.zeros(4), clip=2.5, granularity=0.25)
    assert torch.equal(zero, torch.zeros(4, dtype=torch.float64))


def test_unconditional_randomized_rounding_is_unbiased() -> None:
    vector = torch.tensor([-1.75, -0.2, 0.0, 0.3, 1.9], dtype=torch.float64)
    generator = torch.Generator().manual_seed(20260827)
    trials = 20_000
    samples = torch.stack(
        [randomized_rounding(vector, 100.0, conditional=False, generator=generator) for _ in range(trials)]
    )
    empirical_mean = samples.mean(dim=0)
    standard_error = torch.sqrt((vector - torch.floor(vector)) * (torch.ceil(vector) - vector) / trials)
    # A fixed six-standard-error acceptance threshold makes this deterministic and substantially tighter than 0.02.
    assert torch.all(torch.abs(empirical_mean - vector) <= 6 * standard_error + 1e-12)


def test_conditional_rounding_enforces_norm_without_process_exit() -> None:
    vector = torch.tensor([0.49, 0.49, 0.49, 0.49], dtype=torch.float64)
    generator = torch.Generator().manual_seed(17)
    rounded = randomized_rounding(vector, 1.0, conditional=True, generator=generator, max_retries=100)
    assert torch.linalg.vector_norm(rounded).item() <= 1.0
    with pytest.raises(RuntimeError):
        randomized_rounding(torch.tensor([1.1]), 0.0, conditional=True, generator=generator, max_retries=2)


def test_public_sign_generation_does_not_reset_global_rng() -> None:
    torch.manual_seed(1234)
    expected = torch.rand(8)
    torch.manual_seed(1234)
    signs_round_1 = generate_random_sign_vector(64, seed=43)
    observed = torch.rand(8)
    signs_round_2 = generate_random_sign_vector(64, seed=44)
    assert torch.equal(observed, expected)
    assert not torch.equal(signs_round_1, signs_round_2)
    assert set(torch.unique(signs_round_1).tolist()) == {-1.0, 1.0}


def test_padding_and_hadamard_are_exactly_paired() -> None:
    vector = torch.arange(1, 7, dtype=torch.float64)
    padded = pad_zeros(vector)
    assert padded.shape == (8,)
    assert padded.dtype == vector.dtype
    assert torch.allclose(fwht(fwht(padded)), padded, atol=1e-12, rtol=1e-12)
    assert torch.linalg.vector_norm(fwht(padded)).item() == pytest.approx(torch.linalg.vector_norm(padded).item())
    with pytest.raises(ValueError):
        fwht(vector)
    with pytest.raises(ValueError):
        pad_zeros(torch.tensor([]))


@pytest.mark.parametrize("shape", [(), (0, 3), (2, 3, 4)])
def test_parameter_count_is_an_integer_for_all_tensor_ranks(shape: tuple[int, ...]) -> None:
    count = tensor_shape_to_parameter_count(torch.Size(shape))
    assert isinstance(count, int)
    assert count == math.prod(shape)


def test_model_vector_schema_excludes_buffers_and_round_trips_parameters() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.BatchNorm1d(2))
    original_buffer = model[1].running_mean.clone()
    vector = vectorize_model(model)
    assert get_model_dimension(model) == sum(parameter.numel() for parameter in model.parameters())
    assert get_model_dimension(model) < sum(value.numel() for value in model.state_dict().values())
    replacement = torch.arange(vector.numel(), dtype=vector.dtype)
    unvectorize_model(model, replacement)
    assert torch.equal(vectorize_model(model), replacement)
    assert torch.equal(model[1].running_mean, original_buffer)
    with pytest.raises(ValueError):
        unvectorize_model(model, replacement[:-1])


def test_discrete_gaussian_sampler_is_reproducible_for_tests_and_integer_valued() -> None:
    first = generate_discrete_gaussian_vector(20_000, variance=4.0, seed=12345)
    second = generate_discrete_gaussian_vector(20_000, variance=4.0, seed=12345)
    third = generate_discrete_gaussian_vector(20_000, variance=4.0, seed=12346)
    assert first.dtype == np.int64
    assert np.array_equal(first, second)
    assert not np.array_equal(first, third)
    assert abs(float(first.mean())) < 0.06
    assert float(first.var()) == pytest.approx(4.0, abs=0.18)


def test_independent_client_noise_shares_have_the_calibrated_aggregate_moments() -> None:
    clients, trials, variance = 3, 20_000, 4.0
    shares = generate_discrete_gaussian_vector(clients * trials, variance=variance, seed=8675309).reshape(
        clients, trials
    )
    aggregate = shares.sum(axis=0)
    assert abs(float(aggregate.mean())) < 0.12
    assert float(aggregate.var()) == pytest.approx(clients * variance, abs=0.55)


def test_private_noise_uses_full_keys_and_keeps_partial_proposals(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = iter([1, 1 + 2**128])

    def get_key(size: int) -> bytes:
        assert size == 32
        return next(keys).to_bytes(size, "little")

    monkeypatch.setattr(sampler.secrets, "token_bytes", get_key)
    first = generate_discrete_gaussian_vector(1000, 5.5)
    second = generate_discrete_gaussian_vector(1000, 5.5)
    assert not np.array_equal(first, second)
    # Splitting a draw at arbitrary block boundaries must not bias the rejection sampler.
    monkeypatch.setattr(sampler, "_RANDOM_BLOCK_BYTES", 104)
    assert np.array_equal(first, generate_discrete_gaussian_vector(1000, 5.5, seed=1))
    assert np.array_equal(second, generate_discrete_gaussian_vector(1000, 5.5, seed=1 + 2**128))


def test_private_rounding_is_independent_of_public_torch_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    vector = torch.full((10,), 0.5, dtype=torch.float64)
    monkeypatch.setattr(sampler.secrets, "token_bytes", bytes)
    torch.manual_seed(42)
    assert torch.all(randomized_rounding(vector, 4.0) == 1)
    monkeypatch.setattr(sampler.secrets, "token_bytes", lambda size: bytes([255]) * size)
    torch.manual_seed(42)
    assert torch.all(randomized_rounding(vector, 4.0) == 0)


def test_gaussian_sampler_rejects_invalid_parameters() -> None:
    assert sampler.bernoulli_exp(0) == 1
    with pytest.raises(ValueError, match="negative_gamma"):
        sampler.bernoulli_exp(0.5)
    for seed in (-1, 2**256, True):
        with pytest.raises(ValueError, match="seed"):
            generate_discrete_gaussian_vector(1, 2.0, seed=seed)
    with pytest.raises(ValueError, match="convolution"):
        DDGaussAccountant(1.0, 2, 1.0, 0.4, 2, 1, strict_theorem_conditions=False)


@pytest.mark.parametrize("eps2", [0.1, 1.0])
def test_fixed_size_theorem_9_coefficients(eps2: float) -> None:
    q = 0.05
    second = min(4 * math.expm1(eps2), 2 * math.exp(eps2))
    third = 2 * math.exp(3 * eps2)
    assert _subsampled_rdp(3, q, lambda j: j * eps2 / 2) == pytest.approx(
        math.log1p(3 * q**2 * second + q**3 * third) / 2
    )
    assert math.isfinite(_subsampled_rdp(128, q, lambda j: 1e4 * j))


def test_poisson_theorem_5_coefficients_and_log_space() -> None:
    q, eps2 = 1 / 34, 0.6

    def eps(j: int) -> float:
        return j * eps2 / 2

    assert _poisson_subsampled_rdp(2, q, eps) == pytest.approx(math.log1p(q**2 * math.expm1(eps2)))
    expected = (1 - q) ** 2 * (1 + 2 * q) + 3 * q**2 * (1 - q) * math.exp(eps2) + 3 * q**3 * math.exp(2 * eps(3))
    assert _poisson_subsampled_rdp(3, q, eps) == pytest.approx(math.log(expected) / 2)
    assert _poisson_subsampled_rdp(4, 1.0, eps) == eps(4)
    assert math.isfinite(_poisson_subsampled_rdp(128, q, lambda j: 1e4 * j))
    assert _poisson_subsampled_rdp(2, 1e-10, eps) > 0


def test_same_noise_shares_have_different_fixed_and_poisson_accounting() -> None:
    def accountant(poisson_sampling: bool) -> DDGaussAccountant:
        return DDGaussAccountant(
            0.03,
            2**20,
            2.467721888623904e-6,
            0.002679441136925532,
            100,
            1500,
            1 / 34,
            population_size=3400,
            poisson_sampling=poisson_sampling,
        )

    fixed, independent = accountant(False), accountant(True)
    assert fixed.fl_approximate_dp(amplify=False) == independent.fl_approximate_dp(amplify=False)
    assert independent.fl_approximate_dp(amplify=True) == pytest.approx(9.9999931165)
    assert fixed.fl_approximate_dp(amplify=True) > 10


def test_paper_sampling_covers_the_zeroed_writer_counterexample() -> None:
    # Original calibration. One writer contributes +u vs 0, all others -u, with
    # u = 11 * sqrt(d) * gamma * e_1. The transformed coordinates are already integers.
    gamma, sigma = 2.467721888623904e-6, 0.002679441136925532
    n, d, q = 100, 2**20, 100 / 3400
    acct = DDGaussAccountant(0.03, d, gamma, sigma, n, 1, q, population_size=3400)
    assert 11 * math.sqrt(d) * gamma < 0.03
    # Exact cyclic convolution up to negligible (>30 sigma) truncation of each noise share.
    x = np.arange(65536)
    signed = np.where(x <= 32768, x, x - 65536)
    noise = np.exp(-0.5 * (signed * gamma / sigma) ** 2)
    pmf = np.fft.ifft(np.fft.fft(noise / noise.sum()) ** n).real
    center = np.dot(np.roll(pmf, -11 * n), signed)
    t = 1.7 * gamma / (sigma * math.sqrt(n * d))

    def moment(shift: int, power: int) -> float:
        single = np.dot(np.roll(pmf, -11 * n + shift), np.expm1(power * t * (signed - center)))
        return math.exp(d * math.log1p(single))

    # E_P f and E_Q f for f = exp(t * centered sum of decoded coordinates).
    ep = (1 - q) * moment(0, 1) + q * moment(22, 1)
    eq = (1 - q) * moment(0, 1) + q * moment(11, 1)
    var_q = (1 - q) * moment(0, 2) + q * moment(11, 2) - eq**2
    lower_bound = math.log1p((ep - eq) ** 2 / var_q)
    assert lower_bound == pytest.approx(0.014858, abs=1e-6)
    assert acct.fl_rdp(2, amplify=True) >= lower_bound
    # Replacement sensitivity is twice the zero-out bound. For these scales tau vanishes.
    eps2 = 4 * acct.single_fl_round_renyi_dp(2)
    assert acct.fl_rdp(2, amplify=True) == pytest.approx(math.log1p(q**2 * 2 * math.exp(eps2)))
    assert acct.fl_rdp(2, amplify=False) == acct.single_fl_round_renyi_dp(2)


def test_signed_modular_boundaries_and_exact_modulus() -> None:
    modulus = get_arithmetic_modulus(16)
    assert modulus == 65_536
    values = torch.tensor([0, modulus // 2 - 1, modulus // 2, modulus // 2 + 1, modulus - 1])
    decoded = shift_transform_torch(values, modulus)
    expected = torch.tensor([0, modulus // 2 - 1, modulus // 2, 1 - modulus // 2, -1])
    assert torch.equal(decoded, expected)
    with pytest.raises(ValueError):
        get_arithmetic_modulus(63)


def test_granularity_matches_reference_formula_without_extra_factor() -> None:
    sigma, clip, bits, clients, dim, k = 1.0, 3.0, 16, 50, 2**20, 4
    expected = math.sqrt(
        4 * k**2 * (clip**2 * clients**2 / dim + sigma**2 * clients) / (2 ** (2 * bits) - k**2 * clients)
    )
    assert get_heuristic_granularity(sigma, clip, bits, clients, dim, k) == pytest.approx(expected)


def test_calibration_and_accounting_use_exact_per_round_contributor_count() -> None:
    calibration = calibrate_ddgauss(
        target_epsilon=10.0,
        target_delta=0.002,
        l2_norm_clip=0.03,
        bits=16,
        num_clients=50,
        private_vector_dimension=2**20,
        n_fl_rounds=500,
        sampling_ratio=0.1,
        beta=math.exp(-0.5),
        k=4,
        population_size=500,
    )
    assert calibration.epsilon <= 10.0
    assert calibration.epsilon == pytest.approx(10.0, abs=2e-5)
    assert calibration.local_noise_stddev**2 >= calibration.granularity / 2

    accountant = DDGaussAccountant(
        l2_norm_clip=0.03,
        private_vector_dimension=2**20,
        granularity=calibration.granularity,
        noise_scale=calibration.local_noise_stddev,
        n_trustworthy_clients=50,
        n_fl_rounds=500,
        privacy_amplification_sampling_ratio=0.1,
        bias=math.exp(-0.5),
        approximate_dp_delta=0.002,
        population_size=500,
    )
    expected_tau = 10 * sum(
        math.exp(-2 * (math.pi * calibration.local_noise_stddev / calibration.granularity) ** 2 * index / (index + 1))
        for index in range(1, 50)
    )
    assert accountant._tau() == pytest.approx(expected_tau)
    assert accountant.fl_approximate_dp(amplify=True) <= accountant.fl_approximate_dp(amplify=False)

    with pytest.raises(ValueError, match="sampling_ratio"):
        DDGaussAccountant(
            l2_norm_clip=0.03,
            private_vector_dimension=2**20,
            granularity=calibration.granularity,
            noise_scale=calibration.local_noise_stddev,
            n_trustworthy_clients=50,
            n_fl_rounds=500,
            privacy_amplification_sampling_ratio=0.2,
            bias=math.exp(-0.5),
            approximate_dp_delta=0.002,
            population_size=500,
        )
