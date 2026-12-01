"""Statistical helpers for the EmpathyRAG evaluation.

The module centralises the choices that the thesis protocol requires:
two-sided tests, effect sizes, 95% confidence intervals, Holm correction for
multiple comparisons, mixed-effects models, and power/MDE calculations.

``statsmodels`` is optional at runtime.  If it is not installed, the functions
that need it return an explicit ``{"available": False, ...}`` result instead of
crashing the evaluation.  It is listed in ``requirements.txt``.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def _as_arrays(a: Sequence[float], b: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays must have the same length: {a.shape} != {b.shape}")
    mask = np.isfinite(a) & np.isfinite(b)
    return a[mask], b[mask]


def bootstrap_ci(
    values: Sequence[float],
    statistic=None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for a statistic of one sample."""
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(values) < 2:
        return float("nan"), float("nan")
    statistic = statistic or np.mean
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True)
    stats_boot = np.apply_along_axis(statistic, 1, samples)
    low, high = np.percentile(stats_boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def cohens_d_paired(a: Sequence[float], b: Sequence[float]) -> float:
    """Cohen's d for paired data (mean difference divided by SD of differences)."""
    a, b = _as_arrays(a, b)
    if len(a) < 2:
        return float("nan")
    diff = a - b
    sd = float(np.std(diff, ddof=1))
    if sd == 0:
        return 0.0 if np.mean(diff) == 0 else float("inf") * np.sign(np.mean(diff))
    return float(np.mean(diff) / sd)


def cohens_d_independent(a: Sequence[float], b: Sequence[float]) -> float:
    """Cohen's d using the pooled standard deviation."""
    a = np.asarray([v for v in a if np.isfinite(v)], dtype=float)
    b = np.asarray([v for v in b if np.isfinite(v)], dtype=float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled_var = ((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (
        len(a) + len(b) - 2
    )
    if pooled_var <= 0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / math.sqrt(pooled_var))


def paired_tests(a: Sequence[float], b: Sequence[float], seed: int = 42) -> dict:
    """Two-sided paired t-test and Wilcoxon test plus effect size and bootstrap CI.

    The one-sided Wilcoxon test is intentionally not exposed: a directional
    hypothesis must be pre-registered before data collection, not chosen after
    looking at the results.
    """
    a, b = _as_arrays(a, b)
    n = len(a)
    if n < 2:
        return {
            "n": int(n),
            "mean_a": float(np.mean(a)) if n else float("nan"),
            "mean_b": float(np.mean(b)) if n else float("nan"),
            "mean_diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "t": float("nan"),
            "p_ttest": float("nan"),
            "wilcoxon_stat": float("nan"),
            "p_wilcoxon": float("nan"),
            "cohens_d": float("nan"),
        }

    diff = a - b
    t_stat, p_t = stats.ttest_rel(a, b)
    try:
        w_stat, p_w = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    except ValueError:
        # All differences are zero; the test is undefined but the effect is zero.
        w_stat, p_w = 0.0, 1.0
    ci_low, ci_high = bootstrap_ci(diff, seed=seed)
    return {
        "n": int(n),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": float(np.mean(diff)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "t": float(t_stat),
        "p_ttest": float(p_t),
        "wilcoxon_stat": float(w_stat),
        "p_wilcoxon": float(p_w),
        "cohens_d": cohens_d_paired(a, b),
    }


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, returned in the original order."""
    values = np.asarray(pvalues, dtype=float)
    m = len(values)
    adjusted = np.full(m, np.nan)
    finite = np.isfinite(values)
    if not finite.any():
        return adjusted.tolist()
    idx = np.where(finite)[0]
    order = idx[np.argsort(values[idx])]
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (m - rank) * values[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def summarize_conditions(
    df: pd.DataFrame,
    metric: str,
    condition_col: str = "condition",
    seed: int = 42,
) -> pd.DataFrame:
    """Mean, SD, SEM, and 95% bootstrap CI per condition."""
    rows = []
    for condition, group in df.groupby(condition_col):
        values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy()
        if len(values) == 0:
            continue
        low, high = bootstrap_ci(values, seed=seed)
        rows.append(
            {
                "condition": condition,
                "n": int(len(values)),
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
                "sem": float(stats.sem(values)) if len(values) > 1 else float("nan"),
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(rows)


def mixed_effects(
    df: pd.DataFrame,
    outcome: str,
    condition_col: str = "condition",
    group_col: str = "scenario_id",
    reference: str | None = None,
) -> dict:
    """Fit ``outcome ~ C(condition) + (1 | group_col)`` with statsmodels.

    A random intercept for scenario accounts for the repeated-measures design
    when the same scenario is generated under several conditions.  The result
    is a compact dict suitable for JSON output; the full summary is included as
    text so it can be appended to the thesis appendix.
    """
    try:
        import statsmodels.formula.api as smf
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"available": False, "reason": f"statsmodels unavailable: {exc}"}

    data = df[[outcome, condition_col, group_col]].copy()
    data[outcome] = pd.to_numeric(data[outcome], errors="coerce")
    data = data.dropna(subset=[outcome, condition_col, group_col])
    if data[group_col].nunique() < 2 or data[condition_col].nunique() < 2:
        return {"available": False, "reason": "not enough groups or conditions"}

    formula = f"{outcome} ~ C({condition_col})"
    if reference is not None:
        formula = f"{outcome} ~ C({condition_col}, Treatment(reference={reference!r}))"

    try:
        model = smf.mixedlm(formula, data, groups=data[group_col])
        fit = None
        optimizer_used = None
        last_error = None
        # L-BFGS is the usual default but can fail on boundary/singular
        # covariance problems that are common with bounded lexical metrics.
        # Fall back to derivative-free optimizers instead of dropping the model.
        for optimizer in ("lbfgs", "bfgs", "powell"):
            try:
                fit = model.fit(reml=True, method=optimizer)
                optimizer_used = optimizer
                break
            except Exception as exc:  # try the next optimizer
                last_error = exc
        if fit is None:
            raise last_error or RuntimeError("all mixed-model optimizers failed")
    except Exception as exc:
        return {"available": False, "reason": f"mixed model failed: {exc}"}

    params = {str(k): float(v) for k, v in fit.params.items()}
    pvalues = {str(k): float(v) for k, v in fit.pvalues.items()}
    conf = fit.conf_int()
    ci = {
        str(index): [float(conf.loc[index, 0]), float(conf.loc[index, 1])]
        for index in conf.index
    }
    return {
        "available": True,
        "formula": formula,
        "optimizer": optimizer_used,
        "n_obs": int(fit.nobs),
        "groups": int(data[group_col].nunique()),
        "params": params,
        "pvalues": pvalues,
        "conf_int": ci,
        "summary": str(fit.summary()),
    }


def power_analysis_paired(
    effect_size: float,
    alpha: float = 0.05,
    power: float = 0.8,
    nobs: int | None = None,
) -> dict:
    """Required n for a paired t-test, or achieved power for a given n."""
    try:
        from statsmodels.stats.power import TTestPower
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"available": False, "reason": f"statsmodels unavailable: {exc}"}

    if not np.isfinite(effect_size) or effect_size == 0:
        return {"available": False, "reason": "effect size is zero or undefined"}

    analysis = TTestPower()
    try:
        if nobs is None:
            required = analysis.solve_power(
                effect_size=abs(effect_size), alpha=alpha, power=power, alternative="two-sided"
            )
            return {
                "available": True,
                "effect_size": float(effect_size),
                "alpha": alpha,
                "target_power": power,
                "required_n": int(math.ceil(required)),
            }
        achieved = analysis.power(
            effect_size=abs(effect_size), nobs=nobs, alpha=alpha, alternative="two-sided"
        )
        # statsmodels returns NaN for very large effects because the noncentral
        # t computation underflows; power is effectively 1.0 in that region.
        if not np.isfinite(achieved) and abs(effect_size) >= 1.5:
            achieved = 1.0
        return {
            "available": True,
            "effect_size": float(effect_size),
            "alpha": alpha,
            "nobs": int(nobs),
            "achieved_power": float(achieved),
        }
    except Exception as exc:
        return {"available": False, "reason": f"power analysis failed: {exc}"}


def format_p(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def metric_report(
    wide_df: pd.DataFrame,
    metric_a: str,
    metric_b: str,
    label_a: str = "rag",
    label_b: str = "baseline",
    seed: int = 42,
) -> dict:
    """Paired report for one metric, using two-sided tests."""
    result = paired_tests(wide_df[metric_a], wide_df[metric_b], seed=seed)
    result["condition_a"] = label_a
    result["condition_b"] = label_b
    return result


def add_holm_to_reports(reports: dict[str, dict], p_key: str = "p_ttest") -> dict[str, dict]:
    """Add Holm-adjusted p-values to a mapping of metric -> report."""
    keys = list(reports)
    adjusted = holm_adjust([reports[k].get(p_key, float("nan")) for k in keys])
    for key, value in zip(keys, adjusted):
        reports[key]["p_holm"] = float(value)
    return reports


def long_format(wide_df: pd.DataFrame, metric_pairs: Iterable[tuple[str, str]]) -> pd.DataFrame:
    """Convert paired wide columns to long format for mixed-effects models."""
    rows = []
    for _, row in wide_df.iterrows():
        for metric, (col_a, col_b) in metric_pairs:
            base = {
                "scenario_id": row.get("scenario_id", row.name),
                "seed": row.get("seed", ""),
                "item_type": row.get("item_type", ""),
                "metric": metric,
            }
            for condition, column in (( "rag", col_a), ("baseline", col_b)):
                value = row.get(column, np.nan)
                rows.append({**base, "condition": condition, "value": value})
    return pd.DataFrame(rows)
