"""Torch utilities used by the distributed discrete Gaussian mechanism."""

import math
import secrets
from logging import DEBUG
from typing import List

import numpy as np
import torch
from flwr.common.logger import log
from torch.linalg import vector_norm


def bernoulli_exp(gamma: float) -> int:
    """Draw Bernoulli(exp(-gamma)) with independent OS randomness."""
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be non-negative and finite")
    if gamma <= 1:
        count = 1
        while secrets.randbits(53) / 2**53 < gamma / count:
            count += 1
        return count % 2

    integer_part = math.floor(gamma)
    for _ in range(integer_part):
        if bernoulli_exp(1) == 0:
            return 0
    return bernoulli_exp(gamma - integer_part)


def discrete_gaussian_sampler(variance: float) -> int:
    """Target a centered discrete Gaussian with scale-squared ``variance`` by rejection sampling."""
    if not math.isfinite(variance) or variance <= 0:
        raise ValueError("variance must be positive and finite")
    proposal_scale = math.floor(math.sqrt(variance)) + 1
    while True:
        uniform_part = secrets.randbelow(proposal_scale)
        if bernoulli_exp(uniform_part / proposal_scale) == 0:
            continue
        geometric_part = 0
        while bernoulli_exp(1):
            geometric_part += 1
        sign_bit = secrets.randbits(1)
        if sign_bit == 1 and uniform_part == 0 and geometric_part == 0:
            continue
        sample = (1 - 2 * sign_bit) * (uniform_part + proposal_scale * geometric_part)
        rejection_gamma = (abs(sample) - variance / proposal_scale) ** 2 / (2 * variance)
        if bernoulli_exp(rejection_gamma) == 1:
            return sample


def discrete_gaussian_mechanism(query_vector: List[int], variance: float) -> List[int]:
    """Add independent discrete-Gaussian samples to a non-empty integer vector."""
    if not query_vector:
        raise ValueError("query_vector must be non-empty")
    return [query_element + discrete_gaussian_sampler(variance) for query_element in query_vector]


def discrete_gaussian_noise_vector(d: int, variance: float) -> torch.Tensor:
    """Return a length-``d`` signed-int64 discrete-Gaussian noise vector."""
    if not isinstance(d, int) or d <= 0:
        raise ValueError("d must be a positive integer")
    return torch.tensor([discrete_gaussian_sampler(variance) for _ in range(d)], dtype=torch.int64)


def random_sign_vector(
    dim: int,
    sampling_probability: float = 0.5,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return independent plus/minus-one values without touching the process-wide RNG seed."""
    if not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"dim must be a positive integer, got {dim!r}")
    if not 0 <= sampling_probability <= 1:
        raise ValueError(f"sampling_probability must be in [0, 1], got {sampling_probability!r}")
    uniforms = torch.rand(dim, generator=generator, dtype=torch.float64)
    return torch.where(uniforms < sampling_probability, 1.0, -1.0)


def generate_sign_diagonal_matrix(dim: int, sampling_probability: float = 0.5, seed: int = 42) -> torch.Tensor:
    """Generate the public random diagonal sign matrix using an isolated generator."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.diag(random_sign_vector(dim, sampling_probability, generator))


def generate_random_sign_vector(dim: int, sampling_probability: float = 0.5, seed: int = 42) -> torch.Tensor:
    """Generate public Rademacher signs using an isolated deterministic generator."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return random_sign_vector(dim, sampling_probability, generator)


def get_exponent(n: int) -> int:
    """Return the exponent of the least power of two greater than or equal to ``n``."""
    if not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    return math.ceil(math.log2(n))


def pad_zeros(vector: torch.Tensor) -> torch.Tensor:
    """Pad a non-empty vector to the next power of two while preserving dtype and device."""
    if vector.dim() != 1:
        raise ValueError(f"vector must be one-dimensional, got shape {tuple(vector.shape)}")
    if vector.numel() == 0:
        raise ValueError("cannot pad an empty vector")
    padded_dimension = 1 << get_exponent(vector.numel())
    padding = torch.zeros(padded_dimension - vector.numel(), dtype=vector.dtype, device=vector.device)
    return torch.cat((vector, padding))


def generate_walsh_hadamard_matrix(exponent: int) -> torch.Tensor:
    """Generate a normalized Walsh-Hadamard matrix of dimension ``2**exponent``."""
    if not isinstance(exponent, int) or exponent < 0:
        raise ValueError("exponent must be a non-negative integer")

    def sylvester(current_exponent: int) -> np.ndarray:
        if current_exponent == 0:
            return np.ones((1, 1), dtype=np.float64)
        block = sylvester(current_exponent - 1)
        return np.block([[block, block], [block, -block]])

    dimension = 1 << exponent
    return torch.from_numpy(sylvester(exponent) / math.sqrt(dimension))


def randomized_rounding(
    vector: torch.Tensor,
    l2_upper_bound: float,
    *,
    conditional: bool = True,
    generator: torch.Generator | None = None,
    max_retries: int | None = None,
) -> torch.Tensor:
    """
    Stochastically round coordinates, optionally conditioning on the paper's L2 bound.

    Every conditional retry independently rounds the original vector. An explicit retry limit raises an exception
    instead of terminating the Python process.
    """
    if vector.dim() != 1 or vector.numel() == 0:
        raise ValueError("vector must be a non-empty one-dimensional tensor")
    if not torch.isfinite(vector).all():
        raise ValueError("vector contains non-finite values")
    if not math.isfinite(l2_upper_bound) or l2_upper_bound < 0:
        raise ValueError(f"l2_upper_bound must be finite and non-negative, got {l2_upper_bound!r}")
    if max_retries is not None and max_retries < 0:
        raise ValueError("max_retries must be non-negative or None")

    floored = torch.floor(vector)
    round_up_probabilities = vector - floored
    attempts = 0
    while True:
        if generator is None:
            # Private rounding must be independent of the public Hadamard and training seeds.
            words = np.frombuffer(secrets.token_bytes(8 * vector.numel()), dtype=np.uint64)
            draws = (words >> 11).astype(np.float64) * (1.0 / 2**53)
            uniforms = torch.from_numpy(draws).to(vector.device)
        else:
            uniforms = torch.rand(vector.shape, dtype=vector.dtype, device=vector.device, generator=generator)
        rounded_vector = floored + (uniforms < round_up_probabilities).to(vector.dtype)
        if not conditional or vector_norm(rounded_vector).item() <= l2_upper_bound:
            log(DEBUG, f"Randomized rounding accepted after {attempts + 1} draw(s)")
            return rounded_vector
        attempts += 1
        if max_retries is not None and attempts > max_retries:
            raise RuntimeError(
                f"Conditional randomized rounding did not satisfy L2 bound {l2_upper_bound} after {attempts} retries"
            )


def randomized_rounding_old(vector: torch.Tensor, delta_squared: float, granularity: float) -> torch.Tensor:
    """Compatibility wrapper using the old original-unit squared sensitivity argument."""
    return randomized_rounding(vector, math.sqrt(delta_squared) / granularity)


def calculate_l2_upper_bound(clip: float, granularity: float, padded_model_dim: int, bias: float) -> float:
    """Compute the post-rounding L2 bound in Algorithm 1 of Kairouz et al."""
    if not math.isfinite(clip) or clip <= 0:
        raise ValueError(f"clip must be positive and finite, got {clip!r}")
    if not math.isfinite(granularity) or granularity <= 0:
        raise ValueError(f"granularity must be positive and finite, got {granularity!r}")
    if not isinstance(padded_model_dim, int) or padded_model_dim <= 0:
        raise ValueError(f"padded_model_dim must be a positive integer, got {padded_model_dim!r}")
    if not math.isfinite(bias) or not 0 <= bias < 1:
        raise ValueError(f"bias must be in [0, 1), got {bias!r}")

    sqrt_dimension = math.sqrt(padded_model_dim)
    scaled_clip = clip / granularity
    bound_1 = scaled_clip + sqrt_dimension
    if bias == 0:
        return bound_1
    squared_bound_2 = (
        scaled_clip**2 + padded_model_dim / 4 + math.sqrt(2 * math.log(1 / bias)) * (scaled_clip + sqrt_dimension / 2)
    )
    return min(bound_1, math.sqrt(squared_bound_2))


def calculate_delta_squared(clip: float, granularity: float, padded_model_dim: int, bias: float) -> float:
    """Return the paper's squared post-rounding sensitivity in original (unscaled) units."""
    return (granularity * calculate_l2_upper_bound(clip, granularity, padded_model_dim, bias)) ** 2


def calculate_delta_squared_old(
    clip: float,
    granularity: float,
    padded_model_dim: int,
    bias: float,
    mini_client_size: int = 1,
) -> float:
    """Compatibility helper for the retired mini-client clipping experiment."""
    if not isinstance(mini_client_size, int) or mini_client_size <= 0:
        raise ValueError("mini_client_size must be a positive integer")
    return calculate_delta_squared(clip / mini_client_size, granularity, padded_model_dim, bias)


def calculate_tau(granularity: float, sigma: float, n: int) -> float:
    """Compute the discrete-Gaussian convolution divergence term in the paper's privacy theorem."""
    if granularity <= 0 or sigma <= 0 or not isinstance(n, int) or n <= 0:
        raise ValueError("granularity, sigma, and n must be positive")
    common = -2 * (math.pi * sigma / granularity) ** 2
    return 10 * sum(math.exp(common * index / (index + 1)) for index in range(1, n))


def single_fl_round_concentrated_dp(
    delta_squared: float,
    unpadded_model_dim: int,
    sigma: float,
    tau: float,
    n: int,
) -> float:
    """Return epsilon-tilde such that one round is epsilon-tilde-squared/2 concentrated DP."""
    if delta_squared <= 0 or unpadded_model_dim <= 0 or sigma <= 0 or n <= 0:
        raise ValueError("all mechanism parameters must be positive")
    padded_dimension = 1 << get_exponent(unpadded_model_dim)
    common = delta_squared / (n * sigma**2)
    return min(
        math.sqrt(common + 2 * tau * padded_dimension),
        math.sqrt(common) + tau * math.sqrt(padded_dimension),
    )


def clip_vector(vector: torch.Tensor, granularity: float, clip: float) -> torch.Tensor:
    """Globally L2 clip a vector to ``clip`` and scale it to the ``granularity`` lattice."""
    if vector.dim() != 1 or vector.numel() == 0:
        raise ValueError("vector must be a non-empty one-dimensional tensor")
    if not math.isfinite(clip) or clip <= 0:
        raise ValueError(f"clip must be positive and finite, got {clip!r}")
    if not math.isfinite(granularity) or granularity <= 0:
        raise ValueError(f"granularity must be positive and finite, got {granularity!r}")
    vector = vector.to(dtype=torch.float64)
    if not torch.isfinite(vector).all():
        raise ValueError("vector contains non-finite values")
    norm = vector_norm(vector)
    clipping_scale = 1.0 if norm.item() <= clip else clip / norm.item()
    clipped_and_scaled = vector * (clipping_scale / granularity)
    if vector_norm(clipped_and_scaled).item() > clip / granularity * (1 + 1e-12):
        raise RuntimeError("floating-point clipping failed to enforce the configured L2 bound")
    return clipped_and_scaled
