"""Choose an opt-in attention path from calibration latency and quality."""

from statistics import median


def choose_calibrated(records, *, maximum_kl=0.01, maximum_nll_increase=0.05, minimum_speedup=1.01):
    """Require every calibration case to pass quality and speed gates."""
    eligible = []
    for name, cases in records.items():
        if name == "dense":
            continue
        if all(
            row["continuation_kl"] <= maximum_kl
            and row["nll_increase"] <= maximum_nll_increase
            and row["paired_speedup"] >= minimum_speedup
            for row in cases
        ):
            eligible.append((median(row["paired_speedup"] for row in cases), name))
    return max(eligible, default=(1.0, "dense"))[1]
