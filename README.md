# DGAR-ACT

Supplementary material for DGAR-ACT, including a video of a physical robot picking up and placing a cube.

[Watch or download the physical pick-and-place demonstration](./physical-pick-place.mp4). The four frames in Fig. 6 come from this recording. The scheduler comparisons in the paper use simulation rollouts.

## Inference scheduling

[The reference scheduler](./scheduler.py) accepts a history of normalized ACT predictions, ordered from oldest to newest. Each chunk contains 100 steps and 14 channels. For execution step t, the scheduler indexes each valid chunk at t minus its origin and measures the RMS difference between the oldest and newest predictions for the six right-arm joint channels (zero-based indices 7 through 12). Disagreement below 0.10 selects a 10-step interval, values from 0.10 up to but excluding 0.13 select five steps, and values at or above 0.13 select two steps. After the 200-step expert prefix, a new prediction updates the next scheduled call. The controller continues temporal aggregation at each control step.

This standalone Python implementation follows the scheduling branch of the archived controller. Its numerical tests cover temporal alignment, channel selection, threshold equality and handoff. Bitwise agreement with the Torch runtime has not been tested.

## Reproduce the reported summaries

Run the commands from the repository root with Python 3.10 or newer.

    python -m unittest -v test_scheduler_and_data
    python summarize.py

These commands use the standard library. The second command summarizes the 25 historical development rollouts in [benchmark_runs.csv](./benchmark_runs.csv).

To reproduce the supplementary calibration and formal evaluation tables and the completion-versus-cost plot, run the following in a Python environment with Matplotlib installed.

    python summarize_formal_evaluation.py

[Accepted metrics](./accepted_metrics.json) contains the recorded outcomes for 420 calibration and 450 evaluation rollouts in plan order, along with the paired comparison counts used by the analysis. The script writes tables, a CSV, a JSON summary, and PDF/SVG figures under 'reproduced/'. In the formal evaluation, Fixed-2 completed 48/90, DGAR 47/90 and Fixed-5 46/90. The comparison of DGAR with Fixed-2 uses all 90 rollouts per scheduler for the reported reductions in ACT calls and cumulative inference time.

This release covers scheduling and offline result analysis. Executing new robot or simulation rollouts requires the original ACT checkpoint and decoder, normalization statistics, scene and camera assets, expert trajectories, and the Isaac runtime integration.
