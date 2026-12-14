"""Time alignment and inference interval selection from the DGAR-ACT paper."""

from math import sqrt

HORIZON = 100
EXPERT_PREFIX_STEPS = 200
RIGHT_ARM_JOINTS = slice(7, 13)


def aligned_disagreement(history, step):
    """Compare normalized 14D chunks, ordered from oldest to newest origin."""
    right_arm = []
    for origin, chunk in history:
        offset = step - origin
        if 0 <= offset < HORIZON:
            if len(chunk) != HORIZON or len(chunk[offset]) != 14:
                raise ValueError("An active chunk must have shape 100 x 14")
            right_arm.append(chunk[offset][RIGHT_ARM_JOINTS])
    if not right_arm:
        raise ValueError("No valid prediction at this execution step")
    oldest, newest = right_arm[0], right_arm[-1]
    return sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(oldest, newest)) / 6)


def select_interval(disagreement):
    """Select 2, 5, or 10 control steps with the reported thresholds."""
    if disagreement >= 0.13:
        return 2
    if disagreement >= 0.10:
        return 5
    return 10


def update_next_call(history, step, next_call, new_prediction, stop_step):
    """Update only after inserting a new post-handoff chunk."""
    if not new_prediction or step < EXPERT_PREFIX_STEPS:
        return next_call
    return min(step + select_interval(aligned_disagreement(history, step)), stop_step)
