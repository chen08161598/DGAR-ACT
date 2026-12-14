"""Recompute completion counts and forward-pass totals from the 25-run CSV."""
from collections import defaultdict
import csv
from decimal import Decimal
from pathlib import Path


def summarize(path):
    totals = defaultdict(lambda: [0, 0, 0, Decimal(0)])
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            entry = totals[row["method"]]
            entry[0] += int(row["success"])
            entry[1] += 1
            entry[2] += int(row["post_handoff_act_calls"])
            entry[3] += Decimal(row["post_handoff_forward_time_s"])
    return totals


if __name__ == "__main__":
    data = Path(__file__).parent / "benchmark_runs.csv"
    print("method | completed | ACT calls | total forward-pass seconds")
    for method, (successes, trials, calls, seconds) in summarize(data).items():
        print(f"{method} | {successes}/{trials} | {calls} | {seconds:.3f}")
