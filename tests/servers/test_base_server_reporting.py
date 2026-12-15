from flwr.server.history import History

from fl4health.client_managers.base_sampling_manager import SimpleClientManager
from fl4health.reporting import JsonReporter
from fl4health.servers.base_server import FlServer


def test_centralized_reporter_preserves_flower_rounds_and_sparse_metrics() -> None:
    history = History()
    history.losses_centralized = [(0, 4.0), (1, 3.0), (2, 2.0)]
    history.metrics_centralized = {
        "accuracy": [(0, 0.1), (1, 0.2), (2, 0.3)],
        "final_summary": [(2, 0.25)],
    }
    reporter = JsonReporter()
    server = FlServer(client_manager=SimpleClientManager(), fl_config={}, reporters=[reporter])

    server.report_centralized_eval(history, num_rounds=2)

    assert reporter.metrics["rounds"] == {
        0: {
            "val - loss - centralized": 4.0,
            "eval_round_metrics_centralized": {"accuracy": 0.1},
        },
        1: {
            "val - loss - centralized": 3.0,
            "eval_round_metrics_centralized": {"accuracy": 0.2},
        },
        2: {
            "val - loss - centralized": 2.0,
            "eval_round_metrics_centralized": {"accuracy": 0.3, "final_summary": 0.25},
        },
    }
