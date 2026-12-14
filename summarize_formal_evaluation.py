"""Build the formal evaluation tables and vector figure from accepted batch metrics."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "reproduced"
FIGURES = DATA
METHODS = ("Fixed-1", "Fixed-2", "Fixed-5", "Fixed-10", "DGAR")


def write_text(path, data):
    path.write_text(data, encoding="utf-8", newline="\n")


def describe(rows):
    n = len(rows)
    successes = sum(row["success"] for row in rows)
    calls = sum(row["calls"] for row in rows)
    seconds = sum(row["inference_s"] for row in rows)
    steps = sum(row["total_steps"] - 200 for row in rows)
    success_steps = [row["total_steps"] for row in rows if row["success"]]
    return {
        "trials": n,
        "successes": successes,
        "success_percent": 100.0 * successes / n,
        "calls": calls,
        "inference_s": seconds,
        "mean_calls": calls / n,
        "mean_inference_s": seconds / n,
        "calls_per_100_steps": 100.0 * calls / steps,
        "mean_total_steps_all_trials": mean(row["total_steps"] for row in rows),
        "median_total_steps_successes": median(success_steps),
    }


def pair_effect(rows, reference):
    lookup = {(r["episode"], r["repeat"], r["method"]): r["success"] for r in rows}
    per_episode = defaultdict(list)
    observed = Counter()
    for episode, repeat in sorted({(r["episode"], r["repeat"]) for r in rows}):
        dgar = lookup[episode, repeat, "DGAR"]
        baseline = lookup[episode, repeat, reference]
        observed[dgar, baseline] += 1
        per_episode[episode].append(int(dgar) - int(baseline))
    blocked = [mean(deltas) for deltas in per_episode.values()]
    # Keep all three paired repetitions together when resampling configurations.
    rng = random.Random(20261208)
    samples = sorted(100.0 * mean(rng.choices(blocked, k=len(blocked))) for _ in range(10000))
    return {
        "both_success": observed[True, True],
        "dgar_only": observed[True, False],
        "reference_only": observed[False, True],
        "both_failure": observed[False, False],
        "delta_percentage_points": 100.0 * mean(blocked),
        "bootstrap_95_percentile_interval_pp": [samples[250], samples[9749]],
        "bootstrap_resamples": len(samples),
        "bootstrap_unit": "configuration with its three paired repetitions",
    }


def draw_tradeoff(summaries):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "svg.fonttype": "none",
        "pdf.fonttype": 42, "axes.labelcolor": "#223043", "axes.edgecolor": "#506174",
        "xtick.color": "#334155", "ytick.color": "#334155",
    })
    fig, ax = plt.subplots(figsize=(3.47, 2.53), layout="constrained")
    ax.set(xlim=(0, 53), ylim=(38, 63), xlabel="Mean cumulative ACT inference time (s)",
           ylabel="Observed completion (%)")
    ax.set_xticks(range(0, 51, 10))
    ax.set_yticks((40, 45, 50, 55, 60))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=0.5, color="#d6dde6")
    ax.set_axisbelow(True)
    label_offsets = {"Fixed-1": (-5, -12), "Fixed-2": (0, 8),
                     "Fixed-5": (6, -11), "Fixed-10": (6, 1), "DGAR": (4, 9)}
    for method in METHODS:
        entry = summaries[method]
        xy = (entry["mean_inference_s"], entry["success_percent"])
        color = "#00746a" if method == "DGAR" else "#263e58"
        ax.scatter(*xy, s=35 if method == "DGAR" else 26,
                   marker="D" if method == "DGAR" else "o",
                   c=[color], edgecolors="white", linewidths=0.6, zorder=3)
        ax.annotate(method, xy, xytext=label_offsets[method], textcoords="offset points",
                    color=color, weight="bold" if method == "DGAR" else "normal",
                    ha="right" if method == "Fixed-1" else "left", va="center")
    for ext in ("pdf", "svg"):
        fig.savefig(FIGURES / f"formal_evaluation_tradeoff.{ext}")
    plt.close(fig)


def main():
    DATA.mkdir(exist_ok=True)
    evidence = json.loads((ROOT / "accepted_metrics.json").read_text(encoding="utf-8"))
    rows = evidence["plan_order_results"]
    assert len(rows) == 870 and len({r["trial"] for r in rows}) == 870
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["phase"]][row["method"]].append(row)
    assert len(grouped["calibration"]) == 14 and len(grouped["evaluation"]) == 5
    assert all(len(a) == 30 for a in grouped["calibration"].values())
    assert all(len(a) == 90 for a in grouped["evaluation"].values())
    cal = {k: describe(v) for k, v in grouped["calibration"].items()}
    ev = {k: describe(v) for k, v in grouped["evaluation"].items()}
    assert [ev[k]["successes"] for k in METHODS] == [43, 48, 46, 38, 47]
    assert [ev[k]["calls"] for k in METHODS] == [45320, 22269, 8954, 4594, 8597]
    eval_rows = [r for r in rows if r["phase"] == "evaluation"]
    pairing = {method: pair_effect(eval_rows, method) for method in ("Fixed-2", "Fixed-5")}
    budget = evidence["budget"]
    assert pairing["Fixed-5"]["dgar_only"] == budget["paired_outcomes"]["dgar_only"]
    assert pairing["Fixed-5"]["reference_only"] == budget["paired_outcomes"]["fixed_only"]
    reduction = {
        metric: 100 * (1 - ev["DGAR"][metric] / ev["Fixed-2"][metric])
        for metric in ("calls", "inference_s")
    }
    write_text(DATA / "paper_summary.json", json.dumps({
        "calibration": dict(sorted(cal.items())),
        "evaluation": ev,
        "paired_evaluation": pairing,
        "fixed2_reduction_percent": reduction,
        "relative_call_rate_gap_percent": budget["relative_call_rate_gap"] * 100,
    }, indent=2) + "\n")
    with (DATA / "formal_rollouts.csv").open("w", encoding="utf-8", newline="") as file:
        fields = ("phase", "trial", "episode", "repeat", "sim_seed", "method", "fixed", "low", "high",
                  "intervals", "success", "calls", "inference_s", "total_steps",
                  "receipt_sha256", "completion_sha256")
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, intervals="-".join(str(n) for n in (row["intervals"] or [])),
                                 success=int(row["success"])))
    ev_table = []
    for method in METHODS:
        m = ev[method]
        label = r"\textbf{DGAR}" if method == "DGAR" else method
        ev_table.append(f"{label} & {m['successes']}/90 & {m['mean_calls']:.1f} & "
                        f"{m['mean_inference_s']:.2f} & {m['calls_per_100_steps']:.2f} " + r"\\")
    write_text(DATA / "formal_results_rows.tex", r"\newcommand{\FormalResultRows}{" + "\n" + "\n".join(ev_table) + "\n}\n")
    variants = []
    for method, rolls in grouped["calibration"].items():
        if method.startswith("DGAR"):
            r = rolls[0]
            m = cal[method]
            variants.append((method, r["low"], r["high"], r["intervals"], m))
    variants.sort(key=lambda a: (a[0] != "DGAR", a[0].startswith("DGAR-I"), a[1], a[2], a[3]))
    cal_table = []
    for method, lo, hi, intervals, m in variants:
        label = f"{lo:.2f}, {hi:.2f}"
        if method == "DGAR":
            label = r"\textbf{" + label + "}"
        sizes = ",".join(str(k) for k in intervals)
        cal_table.append(f"{label} & {sizes} & {m['successes']}/30 & {m['mean_calls']:.1f} " + r"\\")
    write_text(DATA / "calibration_results_rows.tex", r"\newcommand{\CalibrationResultRows}{" + "\n" + "\n".join(cal_table) + "\n}\n")
    draw_tradeoff(ev)
    print("Formal evidence: 420 calibration trials, 450 evaluation trials.")
    print("Fixed-2 reductions (%):", reduction)
    print("Paired completion results:", pairing)


if __name__ == "__main__":
    main()
