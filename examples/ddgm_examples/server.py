"""Run DDGM with fixed noise shares and independent or fixed-size writer sampling."""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable
from functools import partial
from logging import INFO
from pathlib import Path
from typing import Any

import flwr as fl
import torch
from flwr.common.logger import log
from flwr.common.typing import Config, NDArrays
from flwr.server import ServerConfig
from flwr.server.client_manager import SimpleClientManager
from torch import nn

from examples.ddgm_examples.tff_femnist import TFFFEMNISTCentralEvaluator
from examples.models.cnn_model import FEMnistNet, MnistNet
from fl4health.checkpointing.checkpointer import BestLossTorchModuleCheckpointer, LatestTorchModuleCheckpointer
from fl4health.checkpointing.server_module import BaseServerCheckpointAndStateModule
from fl4health.metrics.metric_aggregation import evaluate_metrics_aggregation_fn, fit_metrics_aggregation_fn
from fl4health.parameter_exchange.full_exchanger import FullParameterExchanger
from fl4health.privacy.distributed_discrete_gaussian_accountant import (
    calibrate_ddgauss,
    get_heuristic_granularity,
)
from fl4health.security.ddgm_secure_aggregation import config_flag
from fl4health.servers.ddgm_server import DDGMServer
from fl4health.servers.secure_aggregation_utils import get_arithmetic_modulus, get_model_dimension
from fl4health.strategies.ddgm_strategy import DDGMStrategy
from fl4health.utils.config import load_config, make_dict_with_epochs_or_steps
from fl4health.utils.parameter_extraction import get_all_model_parameters
from fl4health.utils.random import set_all_random_seeds


def fit_config(
    batch_size: int,
    mechanism_config: dict[str, Any],
    current_server_round: int,
    local_epochs: int | None = None,
    local_steps: int | None = None,
) -> Config:
    return {
        **make_dict_with_epochs_or_steps(local_epochs, local_steps),
        "batch_size": batch_size,
        "current_server_round": current_server_round,
        "enable_dp": mechanism_config["enable_dp"],
        "clipping_bound": mechanism_config["clipping_bound"],
        "granularity": mechanism_config["granularity"],
        "local_noise_stddev": mechanism_config["local_noise_stddev"],
        "bias": mechanism_config["bias"],
        "client_learning_rate": mechanism_config["client_learning_rate"],
    }


def build_model(
    dataset: str,
    *,
    reference_initialization: bool = False,
    initialization_seed: int = 0,
) -> nn.Module:
    if dataset == "mnist":
        return MnistNet()
    if dataset == "femnist":
        return FEMnistNet(
            reference_initialization=reference_initialization,
            initialization_seed=initialization_seed,
        )
    raise ValueError(f"unsupported DDGM dataset {dataset!r}")


def validate_paper_femnist_config(config: dict[str, Any]) -> None:
    """Reject silent deviations from the selected B=16, k=3, epsilon=10 paper condition."""
    if not config_flag(config, "paper_reproduction"):
        return
    exact_integer_settings = {
        "n_server_rounds": 1_500,
        "n_clients": 3_400,
        "clients_per_round": 100,
        "n_worker_clients": 100,
        "batch_size": 20,
        "local_epochs": 1,
        "k_stddevs": 3,
        "model_integer_range_exponent": 16,
        "central_evaluation_batch_size": 64,
        "central_evaluation_final_average_rounds": 100,
    }
    for key, expected_int in exact_integer_settings.items():
        if type(config.get(key)) is not int or config[key] != expected_int:
            raise ValueError(f"paper reproduction requires {key}={expected_int}")
    exact_float_settings = {
        "privacy_amplification_sampling_ratio": 100 / 3_400,
        "client_learning_rate": 0.032,
        "global_lr": 1.0,
        "momentum": 0.9,
        "target_epsilon": 10.0,
        "approximate_dp_delta": 1 / 3_400,
        "clipping_bound": 0.03,
        "bias": math.exp(-0.5),
    }
    for key, expected_value in exact_float_settings.items():
        if not math.isclose(float(config.get(key, math.nan)), expected_value, rel_tol=0, abs_tol=1e-15):
            raise ValueError(f"paper reproduction requires {key}={expected_value!r}")
    if config.get("dataset") != "femnist" or config.get("femnist_data_source") != "tff":
        raise ValueError("paper reproduction requires dataset='femnist' and femnist_data_source='tff'")
    if not config_flag(config, "central_evaluation"):
        raise ValueError("paper reproduction requires centralized evaluation on every round")
    if not config_flag(config, "reference_model_initialization"):
        raise ValueError("paper reproduction requires the reference model initialization")
    if not config_flag(config, "enable_dp"):
        raise ValueError("paper reproduction requires DDGM noise to be enabled")
    if config_flag(config, "debug_mode"):
        raise ValueError("paper reproduction disables the raw-update debug payload; use a separate preflight config")
    if "local_steps" in config:
        raise ValueError("paper reproduction trains for one local epoch, not a fixed number of steps")


def derive_mechanism_config(config: dict[str, Any], model: nn.Module) -> dict[str, Any]:
    population_size = int(config["n_clients"])
    if population_size <= 0:
        raise ValueError("n_clients must be positive")
    if "clients_per_round" in config:
        clients_per_round = int(config["clients_per_round"])
        sampling_ratio = clients_per_round / population_size
        configured_ratio = config.get("privacy_amplification_sampling_ratio")
        if configured_ratio is not None and not math.isclose(float(configured_ratio), sampling_ratio, abs_tol=1e-12):
            raise ValueError("clients_per_round and privacy_amplification_sampling_ratio disagree")
    else:
        sampling_ratio = float(config["privacy_amplification_sampling_ratio"])
        clients_per_round = round(population_size * sampling_ratio)
        if not math.isclose(sampling_ratio, clients_per_round / population_size, rel_tol=0, abs_tol=1e-12):
            raise ValueError("the sampling ratio must correspond to a whole number of clients")
        sampling_ratio = clients_per_round / population_size
    if not 0 < sampling_ratio <= 1 or not 0 < clients_per_round <= population_size:
        raise ValueError("invalid DDGM client sampling configuration")
    physical_worker_count = int(config.get("n_worker_clients", population_size))
    if not clients_per_round <= physical_worker_count <= population_size:
        raise ValueError("n_worker_clients must be between clients_per_round and n_clients")
    virtual_client_sampling = physical_worker_count < population_size

    model_dim = get_model_dimension(model)
    padded_model_dim = 1 << math.ceil(math.log2(model_dim))
    bits = int(config["model_integer_range_exponent"])
    modulus = get_arithmetic_modulus(bits)
    clipping_bound = float(config["clipping_bound"])
    beta = float(config["bias"])
    k_stddevs = int(config.get("k_stddevs", 4))
    delta = float(config.get("approximate_dp_delta", 1 / population_size))
    if "enable_dp" not in config:
        raise ValueError("enable_dp must be specified")
    enable_dp = config_flag(config, "enable_dp")
    debug_mode = config_flag(config, "debug_mode")
    poisson_sampling = config_flag(config, "poisson_sampling")
    if poisson_sampling:
        if not enable_dp or debug_mode:
            raise ValueError("Poisson DDGM requires secure aggregation and enable_dp")
        if not virtual_client_sampling or physical_worker_count != clients_per_round:
            raise ValueError("Poisson DDGM requires n_worker_clients == clients_per_round < n_clients")
        if config["dataset"] != "femnist":
            raise ValueError("Poisson DDGM requires a dataset partitioned by writer")
    configured_sampling_seed = config.get("logical_sampling_seed")
    if configured_sampling_seed is not None and not debug_mode:
        raise ValueError("a deterministic logical_sampling_seed requires debug_mode")
    configured_secagg_neighbors = config.get("secure_aggregation_num_neighbors")
    if configured_secagg_neighbors is None:
        secure_aggregation_num_neighbors = min(10, clients_per_round - 1)
    elif isinstance(configured_secagg_neighbors, bool) or not isinstance(configured_secagg_neighbors, int):
        raise ValueError("secure_aggregation_num_neighbors must be an integer")
    else:
        secure_aggregation_num_neighbors = configured_secagg_neighbors

    if not enable_dp:
        if "granularity" not in config:
            raise ValueError("a non-private debug run must explicitly configure granularity")
        local_noise_stddev = 0.0
        granularity = float(config["granularity"])
        epsilon = None
    elif "target_epsilon" in config:
        calibration = calibrate_ddgauss(
            target_epsilon=float(config["target_epsilon"]),
            target_delta=delta,
            l2_norm_clip=clipping_bound,
            bits=bits,
            num_clients=clients_per_round,
            private_vector_dimension=padded_model_dim,
            n_fl_rounds=int(config["n_server_rounds"]),
            sampling_ratio=sampling_ratio,
            beta=beta,
            k=k_stddevs,
            population_size=population_size,
            poisson_sampling=poisson_sampling,
        )
        local_noise_stddev = calibration.local_noise_stddev
        granularity = calibration.granularity
        epsilon = calibration.epsilon
    else:
        local_noise_stddev = float(config.get("local_noise_stddev", config.get("noise_multiplier")))
        granularity = float(
            config.get(
                "granularity",
                get_heuristic_granularity(
                    local_noise_stddev,
                    clipping_bound,
                    bits,
                    clients_per_round,
                    padded_model_dim,
                    k_stddevs,
                ),
            )
        )
        epsilon = None

    mechanism_config = {
        "enable_dp": enable_dp,
        "clipping_bound": clipping_bound,
        "granularity": granularity,
        "local_noise_stddev": local_noise_stddev,
        "bias": beta,
        "bits": bits,
        "arithmetic_modulus": modulus,
        "population_size": population_size,
        "n_server_rounds": config["n_server_rounds"],
        "physical_worker_count": physical_worker_count,
        "virtual_client_sampling": virtual_client_sampling,
        "expected_clients_per_round": clients_per_round,
        "sampling_ratio": sampling_ratio,
        "padded_model_dim": padded_model_dim,
        "model_dim": model_dim,
        "k_stddevs": k_stddevs,
        "approximate_dp_delta": delta,
        "sign_vector_seed": int(config["sign_vector_seed"]),
        "federated_evaluation_interval": int(config.get("federated_evaluation_interval", 1)),
        "global_lr": float(config["global_lr"]),
        "client_learning_rate": float(config.get("client_learning_rate", 0.032)),
        "debug_mode": debug_mode,
        "poisson_sampling": poisson_sampling,
        "secure_aggregation_num_neighbors": secure_aggregation_num_neighbors,
        "calibrated_epsilon": epsilon,
    }
    log(INFO, f"Derived DDGM mechanism config: {mechanism_config}")
    if configured_sampling_seed is not None:
        mechanism_config["logical_sampling_seed"] = configured_sampling_seed
    return mechanism_config


def main(config: dict[str, Any], server_address: str) -> None:
    validate_paper_femnist_config(config)
    set_all_random_seeds(int(config.get("experiment_seed", 42)))
    torch.set_num_threads(int(config.get("server_torch_threads", 1)))
    model = build_model(
        str(config["dataset"]),
        reference_initialization=bool(config.get("reference_model_initialization", False)),
        initialization_seed=int(config.get("model_initialization_seed", 0)),
    )
    mechanism_config = derive_mechanism_config(config, model)

    fit_config_fn = partial(
        fit_config,
        int(config["batch_size"]),
        mechanism_config,
        local_epochs=config.get("local_epochs"),
        local_steps=config.get("local_steps"),
    )
    parameter_exchanger = FullParameterExchanger()
    latest = LatestTorchModuleCheckpointer(config["checkpoint_path"], "latest_model.pkl")
    checkpointers = [
        BestLossTorchModuleCheckpointer(config["checkpoint_path"], "best_model.pkl"),
        latest,
    ]
    checkpoint_and_state_module = BaseServerCheckpointAndStateModule(
        model=model,
        parameter_exchanger=parameter_exchanger,
        model_checkpointers=checkpointers,
    )

    central_evaluator: Callable[[int, NDArrays, Config], tuple[float, Config] | None] | None = None
    if config_flag(config, "central_evaluation"):
        if str(config.get("femnist_data_source", "flower")) != "tff":
            raise ValueError("The DDGM centralized FEMNIST evaluator requires femnist_data_source='tff'")
        central_evaluator = TFFFEMNISTCentralEvaluator(
            model=model,
            data_path=Path(str(config["dataset_path"])),
            checkpoint_and_state_module=checkpoint_and_state_module,
            total_rounds=int(config["n_server_rounds"]),
            batch_size=int(config.get("central_evaluation_batch_size", 64)),
            final_average_rounds=int(config.get("central_evaluation_final_average_rounds", 100)),
            num_workers=int(config.get("central_evaluation_num_workers", 0)),
            device=torch.device("cpu"),
        )
    elif not mechanism_config["debug_mode"]:
        # No private validation metrics are collected in secure mode. Preserve the
        # latest aggregate checkpoint without inventing a validation score.
        def save_latest(server_round: int, parameters: NDArrays, config: Config) -> None:
            if server_round:
                latest.maybe_checkpoint(model, math.nan, {})

        central_evaluator = save_latest

    strategy = DDGMStrategy(
        server_model=model,
        expected_clients_per_round=mechanism_config["expected_clients_per_round"],
        fraction_evaluate=0.0 if central_evaluator is not None else mechanism_config["sampling_ratio"],
        min_evaluate_clients=mechanism_config["expected_clients_per_round"],
        min_available_clients=mechanism_config["physical_worker_count"],
        evaluate_fn=central_evaluator,
        on_fit_config_fn=fit_config_fn,
        on_evaluate_config_fn=fit_config_fn,
        fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,
        evaluate_metrics_aggregation_fn=evaluate_metrics_aggregation_fn,
        initial_parameters=get_all_model_parameters(model),
        server_momentum=float(config["momentum"]),
        ddgm_config=mechanism_config,
    )
    server = DDGMServer(
        client_manager=SimpleClientManager(),
        fl_config=config,
        strategy=strategy,
        checkpoint_and_state_module=checkpoint_and_state_module,
        privacy_settings=mechanism_config,
        server_name="ddgm_examples",
    )
    fl.server.start_server(
        server=server,
        server_address=server_address,
        config=ServerConfig(num_rounds=int(config["n_server_rounds"])),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DDGM server")
    parser.add_argument("--config_path", default="examples/ddgm_examples/config.yaml")
    parser.add_argument("--server_address", default="0.0.0.0:8081")
    parser.add_argument("--checkpoint_path", help="Override checkpoint_path from the YAML configuration")
    arguments = parser.parse_args()
    loaded_config = load_config(arguments.config_path)
    if arguments.checkpoint_path is not None:
        loaded_config["checkpoint_path"] = arguments.checkpoint_path
    main(loaded_config, arguments.server_address)
