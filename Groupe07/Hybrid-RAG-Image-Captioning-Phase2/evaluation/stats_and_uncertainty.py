"""Uncertainty calibration (ECE) and statistical hypothesis tests (PDF Sec. 10.5, 10.7, 11.4, 11.6)."""

import math
import numpy as np
from scipy import stats


def _paired_ttest_power(effect_size: float, n: int, alpha: float) -> float:
    """Analytical post-hoc power for a two-sided paired t-test using non-central t."""
    if effect_size <= 0 or n < 3:
        return 0.0
    df = n - 1
    nc = abs(effect_size) * math.sqrt(n)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    p_upper = float(stats.nct.sf(t_crit, df, nc))
    p_lower = float(stats.nct.cdf(-t_crit, df, nc))
    power = p_upper + p_lower
    if not math.isfinite(power):
        # Normal approximation fallback for extreme non-centrality
        z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
        power = float(stats.norm.sf(z_crit - nc) + stats.norm.cdf(-z_crit - nc))
    return round(min(1.0, max(0.0, power)), 4)


def compute_ece(confidences: list[float], correctness: list[float], n_bins: int = 10) -> dict:
    """Compute Expected Calibration Error (ECE) over n_bins."""
    confs = np.asarray(confidences, dtype=float)
    corr = np.asarray(correctness, dtype=float)
    if len(confs) == 0:
        return {"ECE": 0.0, "bins": []}

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_details = []
    n = len(confs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        avg_conf = float(confs[mask].mean())
        avg_acc = float(corr[mask].mean())
        ece += (cnt / n) * abs(avg_acc - avg_conf)
        bin_details.append({
            "bin": f"[{lo:.1f}, {hi:.1f}]",
            "count": cnt,
            "avg_confidence": round(avg_conf, 4),
            "avg_quality": round(avg_acc, 4),
        })
    return {"ECE": round(float(ece), 4), "bins": bin_details}


def confidence_quality_correlation(confidences: list[float], scores: list[float]) -> dict:
    if len(confidences) < 3 or np.std(confidences) == 0 or np.std(scores) == 0:
        return {"pearson_r": 0.0, "pearson_p": 1.0, "spearman_rho": 0.0, "spearman_p": 1.0}
    pr, pp = stats.pearsonr(confidences, scores)
    sr, sp = stats.spearmanr(confidences, scores)
    return {
        "pearson_r": round(float(pr), 4),
        "pearson_p": round(float(pp), 6),
        "spearman_rho": round(float(sr), 4),
        "spearman_p": round(float(sp), 6),
    }


def paired_statistical_comparison(
    scores_a: list[float],
    scores_b: list[float],
    name_a: str,
    name_b: str,
    num_comparisons: int = 1,
    alpha: float = 0.05,
) -> dict:
    """Run Shapiro-Wilk -> paired t-test or Wilcoxon, Bonferroni, effect size, 95% CI, power."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    diff = b - a
    n = len(diff)
    corrected_alpha = alpha / max(1, num_comparisons)

    if n < 3 or np.allclose(diff, 0.0):
        return {
            "comparison": f"{name_b} vs {name_a}",
            "n": n,
            "mean_a": round(float(a.mean()), 4) if n else 0.0,
            "mean_b": round(float(b.mean()), 4) if n else 0.0,
            "mean_diff": 0.0,
            "test_used": "none (identical)",
            "p_value": 1.0,
            "corrected_alpha": round(corrected_alpha, 6),
            "significant": False,
            "effect_size": 0.0,
            "effect_size_name": "none",
            "ci_95": [0.0, 0.0],
            "post_hoc_power": 0.0,
        }

    # Shapiro-Wilk on paired differences (max 5000 samples)
    sw_sample = diff[:5000]
    sw_stat, sw_p = stats.shapiro(sw_sample)
    is_normal = sw_p >= 0.05

    mean_diff = float(diff.mean())
    std_diff = float(diff.std(ddof=1))
    se_diff = std_diff / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_95 = [round(mean_diff - t_crit * se_diff, 4), round(mean_diff + t_crit * se_diff, 4)]

    if is_normal:
        stat, p_val = stats.ttest_rel(b, a)
        test_used = "Paired Student's t-test"
        cohens_d = mean_diff / std_diff if std_diff > 0 else 0.0
        # Hedges' g small-sample correction factor J = 1 - 3 / (4*df - 1)
        j_corr = 1.0 - (3.0 / max(1.0, 4.0 * (n - 1) - 1.0))
        hedges_g = cohens_d * j_corr
        effect_val = round(float(cohens_d), 4)
        effect_name = "Cohen's d"
        extra_effect = {"hedges_g": round(float(hedges_g), 4)}
    else:
        stat, p_val = stats.wilcoxon(b, a, zero_method="wilcox")
        test_used = "Wilcoxon signed-rank test"
        # Approximate z from p-value for Rosenthal's r = |z| / sqrt(n)
        z_abs = float(stats.norm.isf(max(p_val, 1e-16) / 2.0))
        rosenthal_r = z_abs / math.sqrt(n)
        # Matched-pairs rank-biserial correlation: r_rb = 1 - (2 * W) / (n_nonzero * (n_nonzero + 1) / 2)
        nz = int(np.sum(diff != 0))
        total_rank_sum = nz * (nz + 1) / 2.0
        rank_biserial = (1.0 - (2.0 * float(stat)) / total_rank_sum) if total_rank_sum > 0 else 0.0
        effect_val = round(float(rosenthal_r), 4)
        effect_name = "Rosenthal's r"
        extra_effect = {"rank_biserial_r": round(float(rank_biserial), 4)}

    # Post-hoc statistical power using observed Cohen's d
    obs_d = abs(mean_diff / std_diff) if std_diff > 0 else 0.0
    power = _paired_ttest_power(obs_d, n, corrected_alpha)

    return {
        "comparison": f"{name_b} vs {name_a}",
        "n": n,
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "mean_diff": round(mean_diff, 4),
        "shapiro_wilk_p": round(float(sw_p), 6),
        "normal_distribution": bool(is_normal),
        "test_used": test_used,
        "statistic": round(float(stat), 4),
        "p_value": round(float(p_val), 6),
        "corrected_alpha": round(corrected_alpha, 6),
        "significant": bool(p_val < corrected_alpha),
        "effect_size_name": effect_name,
        "effect_size": effect_val,
        **extra_effect,
        "ci_95": ci_95,
        "post_hoc_power": round(min(1.0, max(0.0, power)), 4),
    }
