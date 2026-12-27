"""
Adaptive threshold manager for the MTTD Extended framework.

Variants (select with config THRESHOLD_VARIANT, or ThresholdManager(variant=...)):

  "paper"    Original MTTD Eq. 5 / Eq. 6 (relative to the previous score).
             Kept unchanged as the baseline. Needs no history.

  "rolling"  T = rolling_mean + k * max(rolling_std, floor * rolling_mean)

  "mad"      T = rolling_median + k * max(1.4826 * MAD, floor * rolling_median)
             MAD = median(|x - median|). The 1.4826 factor only rescales MAD so
             it is comparable to a standard deviation for normal data; it is a
             fixed constant, not a tuning parameter.

There is NO paper-threshold fallback for "rolling" and "mad". The score history
is seeded from the model's held-out TEST-WINDOW daily scores, so the threshold is
defined from the first deployment day. The same seeding is repeated after every
retraining (reset). Window grows from the seed size (e.g. 7) up to window_n.

Order of operations in evaluate():
  1. threshold is computed from PREVIOUS scores only
  2. the new score is compared against it
  3. only then is the new score added to the history

Interface used by the existing pipeline (new argument is optional):

    mgr = ThresholdManager()
    mgr.init_from_test_score(test_score, daily_scores=test_daily_scores)
    status, threshold = mgr.evaluate(new_score)    # "ok" | "breach" | "retrain_trigger"
    mgr.reset(new_score, daily_scores=new_model_test_daily_scores)
"""

from collections import deque
from statistics import mean, median, stdev
from types import SimpleNamespace

try:
    import config as cfg
except ImportError:  # lets the self-test at the bottom run standalone
    cfg = SimpleNamespace()


VALID_VARIANTS = ("paper", "rolling", "mad")
MAD_SCALE = 1.4826


class ThresholdManager:

    def __init__(self, variant=None, **overrides):
        """
        variant   : "paper" | "rolling" | "mad". Default: cfg.THRESHOLD_VARIANT.
        overrides : any key of cfg.ROLLING_THRESHOLD_PARAMS (window_n, k,
                    min_periods, breach_limit, min_rel_spread, exclude_breaches).
                    Handy for running several variants in one process.
        """
        params = dict(getattr(cfg, "ROLLING_THRESHOLD_PARAMS", {}))
        params.update(overrides)

        chosen = variant or getattr(cfg, "THRESHOLD_VARIANT", "paper")
        self.variant = str(chosen).strip().lower()
        if self.variant not in VALID_VARIANTS:
            raise ValueError(
                f"Unknown threshold variant {chosen!r}; expected one of {VALID_VARIANTS}."
            )
        self.threshold_variant = self.variant  # name used by older logging code

        self.window_n = int(params.get("window_n", 20))
        self.k = float(params.get("k", 2.0))
        # Minimum number of seed scores required (statistics need >= 2 points).
        self.min_periods = max(2, int(params.get("min_periods", 5)))
        self.breach_limit = int(params.get("breach_limit", 2))
        # Spread is never allowed below this fraction of the baseline.
        self.min_rel_spread = float(params.get("min_rel_spread", 0.05))
        # If True, a breaching score is NOT added to the history (ablation).
        self.exclude_breaches = bool(params.get("exclude_breaches", False))

        # Original paper parameters.
        self.l1 = float(getattr(cfg, "L1", 0.75))
        self.l2 = float(getattr(cfg, "L2", 0.50))

        # State.
        self.prev_score = None
        self.initial_score = None
        self.score_history = deque(maxlen=self.window_n)
        self.breach_count = 0
        self.cycle_count = 0
        self.n_seeded = 0
        self.last_threshold = None
        self.last_baseline = None
        self.last_spread = None
        self.last_n_hist = None

    # ------------------------------------------------------------------
    # Initialisation / reset (seeding from test-window daily scores)
    # ------------------------------------------------------------------

    def init_from_test_score(self, test_score=None, daily_scores=None):
        """
        test_score   : overall test score of the active model (used by "paper",
                       and kept as a reference value for the others).
        daily_scores : per-day scores of the active model on its held-out test
                       window (same score formula as deployment days).
                       REQUIRED for "rolling" and "mad".
        """
        if test_score is None and daily_scores is None:
            raise ValueError("Provide test_score and/or daily_scores.")
        if test_score is None:
            test_score = mean(float(s) for s in daily_scores)
        test_score = float(test_score)

        self.initial_score = test_score
        self.prev_score = test_score
        self.breach_count = 0
        self.cycle_count = 0
        self.last_threshold = None
        self.score_history.clear()

        if self.variant == "paper":
            self.score_history.append(test_score)  # not used by the paper rule
            self.n_seeded = 1
            return

        if daily_scores is None:
            raise ValueError(
                f"Variant {self.variant!r} has no paper fallback: pass the "
                f"test-window daily scores via daily_scores=[...]."
            )
        scores = [float(s) for s in daily_scores]
        if len(scores) < self.min_periods:
            raise ValueError(
                f"Need at least {self.min_periods} seed scores, got {len(scores)}."
            )
        self.score_history.extend(scores[-self.window_n:])
        self.n_seeded = len(self.score_history)

    def reset(self, new_score=None, daily_scores=None):
        """Re-seed after retraining, using the NEW model's test-window scores."""
        self.init_from_test_score(new_score, daily_scores)

    # ------------------------------------------------------------------
    # Threshold rules
    # ------------------------------------------------------------------

    def paper_threshold(self):
        """Original rule: previous_score * (1 + L1) before a breach, (1 + L2) after."""
        if self.prev_score is None:
            return None
        factor = self.l1 if self.breach_count == 0 else self.l2
        return self.prev_score * (1.0 + factor)

    def baseline_and_spread(self):
        """Return (baseline, spread) from previous scores, or (None, None) for 'paper'."""
        if self.variant == "paper":
            return None, None

        values = list(self.score_history)
        if len(values) < self.min_periods:
            raise RuntimeError(
                "Threshold history is not seeded. Call init_from_test_score(..., "
                "daily_scores=[...]) or reset(..., daily_scores=[...]) first."
            )

        if self.variant == "rolling":
            baseline = mean(values)
            spread = stdev(values)
        else:  # "mad"
            baseline = median(values)
            mad = median(abs(v - baseline) for v in values)
            spread = MAD_SCALE * mad

        spread = max(spread, self.min_rel_spread * baseline)
        return baseline, spread

    def _compute(self):
        """Return (threshold, baseline, spread) without changing any state."""
        if self.variant == "paper":
            return self.paper_threshold(), self.prev_score, None
        baseline, spread = self.baseline_and_spread()
        return baseline + self.k * spread, baseline, spread

    def current_threshold(self):
        return self._compute()[0]

    # ------------------------------------------------------------------
    # Evaluate one deployment-cycle (one day) score
    # ------------------------------------------------------------------

    def evaluate(self, new_score):
        """
        Returns (status, threshold); status in {"ok", "breach", "retrain_trigger"}.
        The threshold is computed BEFORE new_score enters the history.
        """
        new_score = float(new_score)
        threshold, baseline, spread = self._compute()
        self.last_threshold = threshold
        self.last_baseline = baseline
        self.last_spread = spread
        self.last_n_hist = len(self.score_history)

        is_breach = new_score > threshold
        if is_breach:
            self.breach_count += 1
            status = (
                "retrain_trigger" if self.breach_count >= self.breach_limit else "breach"
            )
        else:
            self.breach_count = 0
            status = "ok"

        # Update history AFTER the decision.
        if self.variant != "paper":
            if not (is_breach and self.exclude_breaches):
                self.score_history.append(new_score)
        self.prev_score = new_score  # used by the paper rule
        self.cycle_count += 1

        return status, threshold

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def last_log_fields(self):
        """Diagnostics for the threshold used in the MOST RECENT evaluate() call.
        implied_margin = threshold/baseline - 1 (strictness, comparable across
        variants). Call right after evaluate() and before reset()."""
        t, b = self.last_threshold, self.last_baseline
        margin = (t / b - 1.0) if (t is not None and b) else None
        return {
            "baseline": b,
            "spread": self.last_spread,
            "implied_margin": margin,
            "n_hist": self.last_n_hist,
        }

    def get_statistics(self):
        """Diagnostics for the threshold that WOULD apply to the next cycle."""
        threshold, baseline, spread = self._compute()
        margin = None
        if threshold is not None and baseline:
            margin = threshold / baseline - 1.0
        return {
            "threshold_variant": self.variant,
            "window_n": self.window_n,
            "k": self.k,
            "min_rel_spread": self.min_rel_spread,
            "exclude_breaches": self.exclude_breaches,
            "breach_limit": self.breach_limit,
            "n_seeded": self.n_seeded,
            "history_size": len(self.score_history),
            "baseline": baseline,
            "spread": spread,
            "current_threshold": threshold,
            "implied_margin": margin,
            "previous_score": self.prev_score,
            "breach_count": self.breach_count,
            "cycle_count": self.cycle_count,
        }

    def __repr__(self):
        return (
            f"ThresholdManager(variant={self.variant!r}, window_n={self.window_n}, "
            f"k={self.k}, min_periods={self.min_periods}, "
            f"breach_limit={self.breach_limit}, min_rel_spread={self.min_rel_spread}, "
            f"exclude_breaches={self.exclude_breaches})"
        )


# ----------------------------------------------------------------------
# Self-test: run all variants side by side on a synthetic score stream.
#   python threshold_manager.py
# (synthetic data for checking the logic only, not results)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import random

    random.seed(0)
    seed = [0.10 + random.gauss(0, 0.005) for _ in range(7)]  # test-window scores
    normal = [0.10 + random.gauss(0, 0.005) for _ in range(8)]
    stream = normal + [0.30, 0.10, 0.16, 0.17, 0.18]  # one spike, then slow rise

    configs = [
        ("paper", {}),
        ("rolling", {}),
        ("rolling", {"exclude_breaches": True}),
        ("mad", {}),
    ]
    for variant, ov in configs:
        mgr = ThresholdManager(variant=variant, **ov)
        mgr.init_from_test_score(mean(seed), daily_scores=seed)
        label = variant + (" +exclude" if ov.get("exclude_breaches") else "")
        print(f"\n== {label} ==")
        for day, s in enumerate(stream, 1):
            st, thr = mgr.evaluate(s)
            print(f"day {day:2d} score={s:.3f} thr={thr:.3f} -> {st}")
            if st == "retrain_trigger":
                print("   retrain -> reseed and continue")
                mgr.reset(s, daily_scores=seed)