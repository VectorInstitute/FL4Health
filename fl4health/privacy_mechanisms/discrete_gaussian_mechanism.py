"""Fast discrete-Gaussian rejection sampling and modular transform utilities."""

import math
import secrets

import numpy as np
import torch
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from numba import jit, prange


_RANDOM_BLOCK_BYTES = 1 << 20


@jit(nopython=True)
def _bernoulli_exp(gamma: float, words: np.ndarray, offset: int) -> tuple[bool, int]:
    """Sample Bernoulli(exp(-gamma)). A negative offset requests more random bytes."""
    while True:
        probability = min(gamma, 1.0)
        count = 1
        while True:
            if offset == words.size:
                return False, -1
            uniform = (words[offset] >> np.uint64(11)) * (1.0 / 2**53)
            offset += 1
            if uniform >= probability / count:
                break
            count += 1
        if count % 2 == 0:
            return False, offset
        if gamma <= 1:
            return True, offset
        gamma -= 1


def bernoulli_exp(negative_gamma: float) -> int:
    """Draw a Bernoulli sample with probability exp(negative_gamma)."""
    if not math.isfinite(negative_gamma) or negative_gamma > 0:
        raise ValueError("negative_gamma must be finite and nonpositive")
    block = b""
    while True:
        block += secrets.token_bytes(128)
        accepted, offset = _bernoulli_exp(-negative_gamma, np.frombuffer(block, dtype="<u8"), 0)
        if offset >= 0:
            return int(accepted)


@jit(nopython=True)
def _fill_samples(samples: np.ndarray, variance: float, words: np.ndarray) -> tuple[int, int]:
    """
    Run discrete Laplace rejection sampling using only caller-supplied random words.

    Return the number of samples and words consumed at the last complete proposal.
    An unfinished proposal is replayed with its original prefix on the next block.
    """
    scale = 1 + int(math.sqrt(variance))
    # Use 62 bits for an unbiased integer proposal and a separate bit for its sign.
    limit = (1 << 62) - (1 << 62) % scale
    index = offset = 0
    while index < samples.size and offset < words.size:
        start = offset
        word = words[offset]
        offset += 1
        candidate = np.int64(word >> np.uint64(2))
        if candidate >= limit:
            continue
        uniform_part = candidate % scale
        accepted, offset = _bernoulli_exp(uniform_part / scale, words, offset)
        if offset < 0:
            return index, start
        if not accepted:
            continue

        geometric_part = 0
        while True:
            accepted, offset = _bernoulli_exp(1.0, words, offset)
            if offset < 0:
                return index, start
            if not accepted:
                break
            geometric_part += 1
        if geometric_part > (9223372036854775807 - uniform_part) // scale:
            raise OverflowError("discrete Gaussian proposal exceeds int64")
        magnitude = uniform_part + scale * geometric_part
        negative = word & np.uint64(1)
        if negative and not magnitude:
            continue
        gamma = (magnitude - variance / scale) ** 2 / (2 * variance)
        accepted, offset = _bernoulli_exp(gamma, words, offset)
        if offset < 0:
            return index, start
        if accepted:
            samples[index] = -magnitude if negative else magnitude
            index += 1
    return index, offset


def generate_discrete_gaussian_vector(
    dim: int,
    variance: float,
    *,
    seed: int | None = None,
) -> np.ndarray:
    """
    Generate discrete Gaussian noise using a fresh private ChaCha20 stream per vector.

    Explicit seeds are for reproducible tests only. The runtime path uses a new OS-generated
    256-bit key for each stream, independent of SecAgg keys and public transform seeds.
    Bernoulli probability calculations use finite-precision floating point.
    """
    if type(dim) is not int or dim <= 0:
        raise ValueError(f"dim must be a positive integer, got {dim!r}")
    if not math.isfinite(variance) or variance <= 0 or math.sqrt(variance) >= 2**62:
        raise ValueError(f"variance must be positive, finite and within the supported range, got {variance!r}")
    if seed is None:
        key = secrets.token_bytes(32)
    elif type(seed) is int and 0 <= seed < 2**256:
        key = seed.to_bytes(32, "little")
    else:
        raise ValueError("seed must be an integer in [0, 2**256)")
    stream = Cipher(algorithms.ChaCha20(key, bytes(16)), mode=None).encryptor()
    samples = np.empty(dim, dtype=np.int64)
    offset = 0
    remaining = b""
    while offset < dim:
        block_size = min(_RANDOM_BLOCK_BYTES, max(256, (dim - offset) * 64))
        block = remaining + stream.update(bytes(block_size))
        count, used = _fill_samples(samples[offset:], variance, np.frombuffer(block, dtype="<u8"))
        offset += count
        remaining = block[used * 8 :]
    stream.finalize()
    return samples


def discrete_gaussian_sampler(variance: float) -> int:
    """Draw one scalar using the same random source as vector sampling."""
    return int(generate_discrete_gaussian_vector(1, variance)[0])


@jit(nopython=True)
def wiki_fwht(array: np.ndarray) -> np.ndarray:
    """Apply an in-place normalized Walsh-Hadamard transform to a NumPy vector."""
    block_size = 1
    while block_size < len(array):
        for block_start in prange(0, len(array), block_size * 2):
            for index in prange(block_start, block_start + block_size):
                left = array[index]
                right = array[index + block_size]
                array[index] = left + right
                array[index + block_size] = left - right
        array /= math.sqrt(2)
        block_size *= 2
    return array


def fwht(vector: torch.Tensor) -> torch.Tensor:
    """Apply the normalized, self-inverse Walsh-Hadamard transform to a Torch vector."""
    if vector.dim() != 1 or vector.numel() == 0:
        raise ValueError("vector must be a non-empty one-dimensional tensor")
    dimension = vector.numel()
    if dimension & (dimension - 1):
        raise ValueError(f"Walsh-Hadamard dimension must be a power of two, got {dimension}")

    transformed = vector.to(dtype=torch.float64).clone()
    block_size = 1
    while block_size < dimension:
        blocks = transformed.reshape(-1, block_size * 2)
        left = blocks[:, :block_size].clone()
        right = blocks[:, block_size:].clone()
        blocks[:, :block_size] = left + right
        blocks[:, block_size:] = left - right
        block_size *= 2
    return transformed / math.sqrt(dimension)


@jit(nopython=True)
def shift_transform(vector: np.ndarray, modulus: int) -> np.ndarray:
    """Decode canonical modular residues to the paper's signed interval in place."""
    assert modulus > 0 and modulus % 2 == 0
    half_modulus = modulus // 2
    for index in prange(vector.size):
        component = vector[index] % modulus
        vector[index] = component if component <= half_modulus else component - modulus
    return vector


def shift_transform_torch(vector: torch.Tensor, modulus: int) -> torch.Tensor:
    """Decode canonical modular residues to ``[-m/2+1, m/2]``."""
    if not isinstance(modulus, int) or modulus <= 0 or modulus % 2 != 0:
        raise ValueError(f"modulus must be a positive even integer, got {modulus!r}")
    half_modulus = modulus // 2
    residues = vector % modulus
    return torch.where(residues <= half_modulus, residues, residues - modulus)


@jit(nopython=True)
def modular_clipping(vector: np.ndarray, lower: int, upper: int) -> np.ndarray:
    """Map values to the half-open modular interval ``[lower, upper)``."""
    return vector - (upper - lower) * np.floor((vector - lower) / (upper - lower))
