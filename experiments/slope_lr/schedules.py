"""Five base-LR schedules for the paired 0.1B experiment.

Read schedule.lr before the update. Pass globally token-averaged training loss
to observe() once afterwards. A decision at step t first affects step t+1.
"""

from math import fsum, isfinite


STEPS = 3815
WARMUP = 382
PEAK = 0.01
FLOOR = 0.00003
COOLDOWN = 382
ANCHOR = STEPS - COOLDOWN
SHORT, LONG = 200, 800
INTERVAL, PATIENCE = 100, 2
C_LOW, C_HIGH = 0.010, 0.020
D_LOW, D_HIGH, D_EPS = 0.5, 0.9, 1e-6
DROP_PER_100, MAX_DROP = 0.05, 0.25
FIXED_START, FIXED_END = 1500, 2500

CONFIG = {
    "steps": STEPS,
    "warmup": WARMUP,
    "peak_lr": PEAK,
    "min_lr": FLOOR,
    "cooldown_steps": COOLDOWN,
    "cooldown_anchor_step": ANCHOR,
    "cooldown_rule": "linear from actual step-3433 LR to 3e-5 at step 3815",
    "A": "linear decay immediately after warmup",
    "B": "constant after warmup until terminal cooldown",
    "C": "absolute descent speed",
    "D": "short / long descent speed",
    "E": "fixed ramp ending at C's measured pre-cooldown LR",
    "measurement": "negative OLS slope of global train loss, nats/token per 100 updates",
    "short_window": SHORT,
    "long_window": LONG,
    "check_interval": INTERVAL,
    "slow_patience": PATIENCE,
    "C_low": C_LOW,
    "C_high": C_HIGH,
    "D_low": D_LOW,
    "D_high": D_HIGH,
    "D_epsilon": D_EPS,
    "D_fallback": "when v800 <= epsilon use fast if v200 > 0 and slow otherwise",
    "drop_per_100": DROP_PER_100,
    "max_drop_per_ramp": MAX_DROP,
    "E_first_reduced_step": FIXED_START + 1,
    "E_last_ramp_step": FIXED_END,
}


def _speed(losses, window):
    """Positive for falling loss. The first eligible window excludes warmup."""
    xy = fsum((i - (window - 1) / 2) * y for i, y in enumerate(losses[-window:]))
    v = -100 * xy / (window * (window * window - 1) / 12)
    if not isfinite(v):
        raise FloatingPointError("Nonfinite loss slope")
    return v


class Schedule:
    def __init__(self, arm, target=None):
        if arm not in ("A", "B", "C", "D", "E"):
            raise ValueError("Unknown arm")
        if arm == "E":
            if target is None or not FLOOR <= target <= PEAK:
                raise ValueError("E requires C's step-3433 LR in [min_lr, peak_lr]")
            target = float(target)
        elif target is not None:
            raise ValueError("Only E accepts a target")
        self.arm = arm
        self.target = target
        self.step = 0
        self.history = []
        self.slow = 0
        self.anchor = PEAK
        self.start = None
        self.cooldown_lr = None

    @property
    def lr(self):
        t = self.step + 1
        if t > STEPS:
            raise ValueError("Schedule exhausted")
        if t < WARMUP:
            return PEAK * (t / WARMUP)
        if self.arm == "A":
            # Keep the operation order of get_lr_linear_decay, including the tail.
            return PEAK - ((t - WARMUP) / (STEPS - WARMUP)) * (PEAK - FLOOR)
        if t > ANCHOR:
            if t == STEPS:
                return FLOOR
            return self.cooldown_lr - ((t - ANCHOR) / COOLDOWN) * (self.cooldown_lr - FLOOR)
        if self.arm == "E":
            if t >= FIXED_END:
                return self.target
            f = max(0, t - FIXED_START) / (FIXED_END - FIXED_START)
            return PEAK - f * (PEAK - self.target)
        if self.start is None:
            return self.anchor
        drop = min(MAX_DROP, DROP_PER_100 * (t - self.start) / 100)
        return max(FLOOR, self.anchor * (1 - drop))

    def observe(self, loss):
        """Return sparse measurement metrics. A, B and E ignore loss entirely."""
        feedback = self.arm in ("C", "D")
        if feedback:
            loss = float(loss)
            if not isfinite(loss):
                raise FloatingPointError("Nonfinite global train loss")
        used_lr = self.lr
        self.step += 1
        t = self.step
        if t == ANCHOR:
            # This also handles an unfinished adaptive ramp entering the cooldown.
            self.cooldown_lr = used_lr
            return {"schedule/pre_cooldown_lr": used_lr}
        if not feedback or t <= WARMUP or t > ANCHOR:
            return {}
        window = SHORT if self.arm == "C" else LONG
        self.history.append(loss)
        if len(self.history) > window:
            self.history.pop(0)
        if len(self.history) < window or t % INTERVAL:
            return {}

        v = _speed(self.history, SHORT)
        metrics = {"schedule/v200": v}
        if self.arm == "C":
            slow, fast = v < C_LOW, v > C_HIGH
        else:
            baseline = _speed(self.history, LONG)
            metrics["schedule/v800"] = baseline
            metrics["schedule/fallback"] = int(baseline <= D_EPS)
            if baseline <= D_EPS:
                slow, fast = v <= 0, v > 0
            else:
                ratio = v / baseline
                if not isfinite(ratio):
                    raise FloatingPointError("Nonfinite relative loss slope")
                metrics["schedule/ratio"] = ratio
                slow, fast = ratio < D_LOW, ratio > D_HIGH

        # Ramps and the 500-step limit fall on the same 100-step grid.
        trigger = recovery = limit = False
        drop = 1 - used_lr / self.anchor
        if self.start is not None:
            capped = (t - self.start) * DROP_PER_100 >= 100 * MAX_DROP
            if fast or capped or used_lr <= FLOOR:
                recovery, limit = fast, not fast
                self.anchor, self.start = used_lr, None
                self.slow = 0
        elif self.anchor > FLOOR:
            self.slow = self.slow + 1 if slow else 0
            if self.slow >= PATIENCE:
                self.start, self.slow = t, 0
                trigger = True

        metrics.update({
            "schedule/slow_streak": self.slow,
            "schedule/trigger": int(trigger),
            "schedule/recovery": int(recovery),
            "schedule/limit": int(limit),
            "schedule/decaying": int(self.start is not None),
            "schedule/drop_from_peak": 1 - used_lr / PEAK,
            "schedule/drop_from_anchor": drop,
        })
        return metrics
