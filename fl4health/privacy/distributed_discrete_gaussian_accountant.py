"""
Accounting and calibration for the distributed discrete Gaussian mechanism.

The per-client scale is Kairouz et al.'s real-unit sigma (arXiv:2102.06387v4).
Fixed-size sampling uses Wang, Balle and Kasiviswanathan (AISTATS 2019, Theorem 9).
Independent writer sampling uses Zhu and Wang (ICML 2019, Theorem 5).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache


DEFAULT_RDP_ORDERS = tuple(range(2, 129)) + (256,)
MAX_INT64_MODULUS_BITS = 62
MIN_CONVOLUTION_SCALE = 0.5
_SECOND_ORDER = 2


def _require_positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")


def _require_positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def rounded_l2_norm_bound(l2_norm_bound: float, beta: float, dim: int) -> float:
    """Return the post-rounding L2 sensitivity bound from Theorem 1 / Proposition 22."""
    _require_positive_finite("l2_norm_bound", l2_norm_bound)
    _require_positive_int("dim", dim)
    if not math.isfinite(beta) or not 0 <= beta < 1:
        raise ValueError(f"beta must be in [0, 1), got {beta!r}")

    bound_1 = l2_norm_bound + math.sqrt(dim)
    if beta == 0:
        return bound_1
    squared_bound_2 = (
        l2_norm_bound**2 + 0.25 * dim + math.sqrt(2 * math.log(1 / beta)) * (l2_norm_bound + 0.5 * math.sqrt(dim))
    )
    return min(bound_1, math.sqrt(squared_bound_2))


def rounded_l1_norm_bound(rounded_l2_bound: float, dim: int) -> float:
    """Bound L1 on the integer lattice by min(sqrt(d)*L2, L2^2)."""
    _require_positive_finite("rounded_l2_bound", rounded_l2_bound)
    _require_positive_int("dim", dim)
    return rounded_l2_bound * min(math.sqrt(dim), rounded_l2_bound)


def get_heuristic_granularity(  # noqa: PLR0917
    noise_scale: float,
    l2_norm_clip: float,
    bits: int,
    num_clients: int,
    private_vector_dimension: int,
    k: int = 4,
    rho: float = 1.0,
) -> float:
    """
    Select ``gamma`` using the paper/reference sub-Gaussian modular-range heuristic.

    This solves

    ``2**bits = 2*k/gamma * sqrt(rho*c**2*n**2/d + (gamma**2/4 + sigma**2)*n)``.
    """
    _require_positive_finite("noise_scale", noise_scale)
    _require_positive_finite("l2_norm_clip", l2_norm_clip)
    _require_positive_finite("rho", rho)
    _require_positive_int("bits", bits)
    _require_positive_int("num_clients", num_clients)
    _require_positive_int("private_vector_dimension", private_vector_dimension)
    _require_positive_int("k", k)
    if bits > MAX_INT64_MODULUS_BITS:
        raise ValueError("bits must be at most 62 for the signed int64 transport used by FL4Health")

    field_size_squared = float(2 ** (2 * bits))
    denominator = field_size_squared - k**2 * num_clients
    if denominator <= 0:
        raise ValueError(
            f"bits={bits} is too small for num_clients={num_clients} and k={k}; "
            "2**(2*bits) must exceed k**2*num_clients"
        )
    numerator = (
        4 * k**2 * (rho * l2_norm_clip**2 * num_clients**2 / private_vector_dimension + noise_scale**2 * num_clients)
    )
    return math.sqrt(numerator / denominator)


@lru_cache(maxsize=16384)
def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _logsumexp(values: list[float]) -> float:
    maximum = max(values)
    if maximum == math.inf:
        return math.inf
    if maximum == -math.inf:
        return -math.inf
    if maximum == 0 and values[0] == 0:
        return math.log1p(math.fsum(math.exp(value) for value in values[1:]))
    return maximum + math.log(math.fsum(math.exp(value - maximum) for value in values))


def _subsampled_rdp(order: int, sampling_ratio: float, replacement_rdp: Callable[[int], float]) -> float:
    """
    Uniform fixed-size sampling without replacement, with no pure DP assumption.

    Theorem 9, https://proceedings.mlr.press/v89/wang19b/wang19b.pdf .
    The base mechanism must cover replacing one sampled user by any other user.
    """
    if order <= 1:
        raise ValueError("order must exceed 1")
    if sampling_ratio == 1:
        return replacement_rdp(order)

    log_q = math.log(sampling_ratio)
    eps2 = replacement_rdp(2)
    # log(min(4 * (exp(eps2) - 1), 2 * exp(eps2))), avoiding overflow and cancellation.
    log_terms = [0.0]
    if eps2 > 0:
        log_factor = math.log(4 * math.expm1(eps2)) if eps2 < math.log(2) else math.log(2) + eps2
        log_terms.append(_log_comb(order, 2) + 2 * log_q + log_factor)

    for degree in range(3, order + 1):
        log_terms.append(
            math.log(2) + (degree - 1) * replacement_rdp(degree) + _log_comb(order, degree) + degree * log_q
        )
    return _logsumexp(log_terms) / (order - 1)


def _poisson_subsampled_rdp(order: int, sampling_ratio: float, base_rdp: Callable[[int], float]) -> float:
    """
    Apply Zhu and Wang's Theorem 5 to independent inclusion and add/remove adjacency.

    The base mechanism sums per-writer updates and always adds the same number of
    independent noise shares. See https://proceedings.mlr.press/v97/zhu19c/zhu19c.pdf.
    """
    if order <= 1 or not 0 < sampling_ratio <= 1:
        raise ValueError("Poisson RDP requires order >= 2 and a probability in (0, 1]")
    if sampling_ratio == 1:
        return base_rdp(order)

    log_q, log_one_minus_q = math.log(sampling_ratio), math.log1p(-sampling_ratio)
    # The binomial masses sum to one. Accumulate only their excess over one
    # to preserve precision at tiny sampling rates. The coefficient is 3 for j >= 3.
    log_terms = [0.0]
    for j in range(2, order + 1):
        exponent = (j - 1) * base_rdp(j) + (0.0 if j == _SECOND_ORDER else math.log(3))
        if exponent > 0:
            log_weight = _log_comb(order, j) + j * log_q + (order - j) * log_one_minus_q
            log_terms.append(log_weight + exponent + math.log(-math.expm1(-exponent)))
    return _logsumexp(log_terms) / (order - 1)


class DDGaussAccountant:
    """
    RDP accountant for distributed discrete-Gaussian rounds with a fixed number of noise shares.

    Neighbors differ by zeroing one user's update in a fixed population. In Poisson
    mode n is both the number of noise shares and the expected number of writers.
    A worker adds its share even if it sampled no writers.
    Use amplify=False for an observer who knows the sampled identities.
    """

    def __init__(  # noqa: PLR0917
        self,
        l2_norm_clip: float,
        private_vector_dimension: int,
        granularity: float,
        noise_scale: float,
        n_trustworthy_clients: int,
        n_fl_rounds: int,
        privacy_amplification_sampling_ratio: float = 1.0,
        bias: float = math.exp(-0.5),
        bits: int | None = None,
        k: int = 4,
        approximate_dp_delta: float | None = None,
        population_size: int | None = None,
        strict_theorem_conditions: bool = True,
        poisson_sampling: bool = False,
    ) -> None:
        """Validate and store one fixed-participation DDGM accounting problem."""
        _require_positive_finite("l2_norm_clip", l2_norm_clip)
        _require_positive_finite("granularity", granularity)
        _require_positive_finite("noise_scale", noise_scale)
        _require_positive_int("private_vector_dimension", private_vector_dimension)
        _require_positive_int("n_trustworthy_clients", n_trustworthy_clients)
        _require_positive_int("n_fl_rounds", n_fl_rounds)
        _require_positive_int("k", k)
        if not isinstance(poisson_sampling, bool):
            raise TypeError("poisson_sampling must be a boolean")
        if n_trustworthy_clients > 1 and noise_scale / granularity < MIN_CONVOLUTION_SCALE:
            raise ValueError("the discrete Gaussian convolution bound requires sigma/gamma >= 0.5")
        if not math.isfinite(privacy_amplification_sampling_ratio) or not (
            0 < privacy_amplification_sampling_ratio <= 1
        ):
            raise ValueError("privacy_amplification_sampling_ratio must be in (0, 1]")
        if not math.isfinite(bias) or not 0 <= bias < 1:
            raise ValueError("bias must be in [0, 1)")
        if bits is not None:
            _require_positive_int("bits", bits)
            if bits > MAX_INT64_MODULUS_BITS:
                raise ValueError("bits must be at most 62")
        if population_size is not None:
            _require_positive_int("population_size", population_size)
            if population_size < n_trustworthy_clients:
                raise ValueError("population_size cannot be smaller than the number of per-round contributors")
            expected_sampling_ratio = n_trustworthy_clients / population_size
            if not math.isclose(
                privacy_amplification_sampling_ratio,
                expected_sampling_ratio,
                rel_tol=0,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    "privacy_amplification_sampling_ratio must equal "
                    "n_trustworthy_clients / population_size for this sampling configuration"
                )
            # Use the exact ratio implemented by the integer inclusion trial.
            privacy_amplification_sampling_ratio = expected_sampling_ratio

        if approximate_dp_delta is None:
            inferred_population = population_size or round(
                n_trustworthy_clients / privacy_amplification_sampling_ratio
            )
            approximate_dp_delta = 1 / inferred_population
        if not isinstance(approximate_dp_delta, float) or not math.isfinite(approximate_dp_delta):
            raise TypeError("approximate_dp_delta must be a float")
        if not 0 < approximate_dp_delta < 1:
            raise ValueError("approximate_dp_delta must be in (0, 1)")

        # Proposition 23's utility statement assumes sigma**2 >= gamma/2. The introductory privacy theorem is
        # meaningful outside this range, but a paper-claiming configuration should enforce all used preconditions.
        if strict_theorem_conditions and noise_scale**2 < granularity / 2:
            raise ValueError("paper utility precondition violated: noise_scale**2 must be at least granularity/2")

        self.beta = bias
        self.c = l2_norm_clip
        self.d = private_vector_dimension
        self.gamma = granularity
        self.n = n_trustworthy_clients
        self.rounds = n_fl_rounds
        self.p = privacy_amplification_sampling_ratio
        self.poisson_sampling = poisson_sampling
        self.sigma = noise_scale
        self.delta = approximate_dp_delta
        self.bits = bits
        self.k = k
        self.population_size = population_size
        self._convolution_error = self._tau()

    def _delta_squared(self) -> float:
        """Squared L2 sensitivity after conditional rounding, in the original units."""
        return (self.gamma * rounded_l2_norm_bound(self.c / self.gamma, self.beta, self.d)) ** 2

    def _tau(self) -> float:
        common = -2 * (math.pi * self.sigma / self.gamma) ** 2
        return 10 * sum(math.exp(common * index / (index + 1)) for index in range(1, self.n))

    def _epsilon(self) -> float:
        """The epsilon-tilde parameter in the paper's concentrated-DP theorem."""
        delta_2 = math.sqrt(self._delta_squared())
        tau = self._convolution_error
        first = math.sqrt(delta_2**2 / (self.n * self.sigma**2) + 2 * tau * self.d)
        second = delta_2 / (math.sqrt(self.n) * self.sigma) + tau * math.sqrt(self.d)
        return min(first, second)

    def single_fl_round_concentrated_dp(self) -> float:
        """Return rho such that one fixed-contributor round is rho-zCDP."""
        return self._epsilon() ** 2 / 2

    def cdp_to_dp(self, cdp_rho: float) -> float:
        _require_positive_finite("cdp_rho", cdp_rho)
        return cdp_rho + 2 * math.sqrt(cdp_rho * math.log(1 / self.delta))

    def _single_round_rdp(self, order: int, *, replace_one: bool = False) -> float:
        if not isinstance(order, int) or order <= 1:
            raise ValueError("the discrete-Gaussian RDP bound requires an integer order greater than one")
        scaled_l2 = rounded_l2_norm_bound(self.c / self.gamma, self.beta, self.d)
        scaled_l1 = rounded_l1_norm_bound(scaled_l2, self.d)
        if replace_one:
            # Two independently rounded, clipped vectors can point in opposite directions.
            scaled_l2 *= 2
            scaled_l1 *= 2
        denominator = math.sqrt(self.n) * (self.sigma / self.gamma)
        l2_scale = scaled_l2 / denominator
        l1_scale = scaled_l1 / denominator
        tau = self._convolution_error
        term_1 = order / 2 * l2_scale**2 + tau * self.d
        term_2 = order / 2 * (l2_scale**2 + 2 * l1_scale * tau + tau**2 * self.d)
        term_3 = order / 2 * (l2_scale + math.sqrt(self.d) * tau) ** 2
        return min(term_1, term_2, term_3)

    def single_fl_round_renyi_dp(self, rdp_order: int) -> float:
        return self._single_round_rdp(rdp_order)

    def fl_rdp(self, rdp_order: int, amplify: bool = False) -> float:
        unamplified = self._single_round_rdp(rdp_order)
        if amplify and self.p < 1 and self.poisson_sampling:
            per_round = min(unamplified, _poisson_subsampled_rdp(rdp_order, self.p, self.single_fl_round_renyi_dp))
        elif amplify and self.p < 1:
            amplified = _subsampled_rdp(
                rdp_order, self.p, lambda order: self._single_round_rdp(order, replace_one=True)
            )
            # Both the replace-one bound and revealing the sample then zeroing one user
            # give upper bounds for the fixed-population zeroing relation.
            per_round = min(unamplified, amplified)
        else:
            per_round = unamplified
        return self.rounds * per_round

    def fl_approximate_dp(
        self,
        amplify: bool = False,
        verbose: bool = False,
        orders: tuple[int, ...] = DEFAULT_RDP_ORDERS,
    ) -> float:
        """Compose all rounds and convert their RDP guarantees to epsilon at ``self.delta``."""
        best_epsilon = math.inf
        best_order = 0
        for order in orders:
            rdp = self.fl_rdp(order, amplify=amplify)
            candidate = rdp + math.log(1 / (order * self.delta)) / (order - 1) + math.log1p(-1 / order)
            if candidate < best_epsilon:
                best_epsilon = candidate
                best_order = order
        if verbose:
            print(f"optimal RDP order={best_order}, epsilon={best_epsilon}, delta={self.delta}")
        return max(0.0, best_epsilon)

    def __repr__(self) -> str:
        """Summarize externally amplified and server-observed privacy bounds."""
        external_epsilon = self.fl_approximate_dp(amplify=self.p < 1)
        server_epsilon = self.fl_approximate_dp(amplify=False)
        return (
            "DDGaussAccountant("
            f"poisson_sampling={self.poisson_sampling}, noise_shares={self.n}, rounds={self.rounds}, "
            f"gamma={self.gamma:.8g}, "
            f"local_sigma={self.sigma:.8g}, delta={self.delta:.8g}, "
            f"epsilon_external={external_epsilon:.6g}, epsilon_server={server_epsilon:.6g})"
        )


@dataclass(frozen=True)
class DDGaussCalibration:
    """Jointly calibrated paper parameters and their independently recomputed privacy bound."""

    granularity: float
    local_noise_stddev: float
    epsilon: float
    delta: float


def calibrate_ddgauss(
    *,
    target_epsilon: float,
    target_delta: float,
    l2_norm_clip: float,
    bits: int,
    num_clients: int,
    private_vector_dimension: int,
    n_fl_rounds: int,
    sampling_ratio: float,
    beta: float = math.exp(-0.5),
    k: int = 4,
    population_size: int | None = None,
    poisson_sampling: bool = False,
    tolerance: float = 1e-5,
    max_iterations: int = 100,
) -> DDGaussCalibration:
    """
    Calibrate per-client ``sigma`` and ``gamma`` to a target external-analyst privacy budget.

    The granularity is tied to each candidate sigma by the Section 5 modular-range heuristic. A log-space bisection
    then finds the smallest local sigma whose generic amplified-RDP bound is no larger than ``target_epsilon``.
    """
    _require_positive_finite("target_epsilon", target_epsilon)
    if not isinstance(target_delta, float) or not 0 < target_delta < 1:
        raise ValueError("target_delta must be a float in (0, 1)")
    _require_positive_finite("tolerance", tolerance)
    _require_positive_int("max_iterations", max_iterations)

    def evaluate(local_sigma: float) -> tuple[float, float]:
        gamma = get_heuristic_granularity(
            local_sigma,
            l2_norm_clip,
            bits,
            num_clients,
            private_vector_dimension,
            k,
        )
        if num_clients > 1 and local_sigma / gamma < MIN_CONVOLUTION_SCALE:
            return math.inf, gamma
        accountant = DDGaussAccountant(
            l2_norm_clip=l2_norm_clip,
            private_vector_dimension=private_vector_dimension,
            granularity=gamma,
            noise_scale=local_sigma,
            n_trustworthy_clients=num_clients,
            n_fl_rounds=n_fl_rounds,
            privacy_amplification_sampling_ratio=sampling_ratio,
            bias=beta,
            bits=bits,
            k=k,
            approximate_dp_delta=target_delta,
            population_size=population_size,
            poisson_sampling=poisson_sampling,
            strict_theorem_conditions=False,
        )
        return accountant.fl_approximate_dp(amplify=sampling_ratio < 1), gamma

    lower_sigma = max(l2_norm_clip * 1e-8, 1e-12)
    upper_sigma = max(l2_norm_clip, 1e-3)
    lower_epsilon, _ = evaluate(lower_sigma)
    upper_epsilon, _ = evaluate(upper_sigma)

    for _ in range(80):
        if lower_epsilon > target_epsilon:
            break
        lower_sigma /= 2
        lower_epsilon, _ = evaluate(lower_sigma)
    for _ in range(80):
        if upper_epsilon <= target_epsilon:
            break
        upper_sigma *= 2
        upper_epsilon, _ = evaluate(upper_sigma)
    else:
        raise ValueError(
            "the requested epsilon cannot be reached with this bit width, dimension, and modular-range heuristic"
        )

    if lower_epsilon <= target_epsilon:
        raise ValueError("failed to bracket the target epsilon at a positive local noise scale")

    for _ in range(max_iterations):
        candidate_sigma = math.sqrt(lower_sigma * upper_sigma)
        candidate_epsilon, _ = evaluate(candidate_sigma)
        if candidate_epsilon > target_epsilon:
            lower_sigma = candidate_sigma
        else:
            upper_sigma = candidate_sigma
        if 0 <= target_epsilon - candidate_epsilon <= tolerance:
            break

    epsilon, gamma = evaluate(upper_sigma)
    # Enforce the utility theorem's explicit sigma^2 >= gamma/2 precondition in the returned paper profile.
    if upper_sigma**2 < gamma / 2:
        raise ValueError(
            "calibrated privacy parameters violate the paper utility condition sigma**2 >= gamma/2; "
            "increase the bit width or relax the target"
        )
    return DDGaussCalibration(gamma, upper_sigma, epsilon, target_delta)
