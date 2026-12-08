"""
Statistical diagnostics used by the Normality, Non-Response Bias,
Multicollinearity and Common Method Bias pages.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from utils.pls_core import run_pls


# ============================================================
# NORMALITY
# ============================================================

def normality_table(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in data.columns:
        x = pd.to_numeric(data[column], errors="coerce").dropna().to_numpy(dtype=float)
        n = len(x)
        row = {"Name": column, "N": n}
        if n < 8 or np.std(x) == 0:
            rows.append(row)
            continue
        skew = stats.skew(x, bias=False)
        kurt = stats.kurtosis(x, bias=False)
        se_skew = np.sqrt(6 * n * (n - 1) / ((n - 2) * (n + 1) * (n + 3)))
        se_kurt = 2 * se_skew * np.sqrt((n * n - 1) / ((n - 3) * (n + 5)))
        row.update(
            {
                "Skewness": skew,
                "SE Skewness": se_skew,
                "z Skewness": skew / se_skew,
                "Kurtosis (excess)": kurt,
                "SE Kurtosis": se_kurt,
                "z Kurtosis": kurt / se_kurt,
            }
        )
        if 3 <= n <= 5000:
            w, p = stats.shapiro(x)
            row.update({"Shapiro-Wilk W": w, "Shapiro-Wilk p": p})
        if n >= 20:
            k2, p = stats.normaltest(x)
            row.update({"D'Agostino K²": k2, "D'Agostino p": p})
        rows.append(row)
    return pd.DataFrame(rows)


def mardia(data: pd.DataFrame) -> dict:
    """Mardia's (1970) multivariate skewness and kurtosis."""
    X = data.apply(pd.to_numeric, errors="coerce").dropna().to_numpy(dtype=float)
    n, p = X.shape
    if n <= p + 1 or p < 2:
        return {}
    Xc = X - X.mean(axis=0)
    S = Xc.T @ Xc / n
    try:
        S_inv = np.linalg.pinv(S)
    except np.linalg.LinAlgError:
        return {}
    D = Xc @ S_inv @ Xc.T
    b1 = (D ** 3).sum() / n ** 2
    b2 = (np.diag(D) ** 2).mean()
    skew_stat = n * b1 / 6
    skew_df = p * (p + 1) * (p + 2) / 6
    kurt_z = (b2 - p * (p + 2)) / np.sqrt(8 * p * (p + 2) / n)
    return {
        "n": n,
        "p": p,
        "Mardia skewness (b1p)": b1,
        "Skewness χ²": skew_stat,
        "Skewness df": skew_df,
        "Skewness p": stats.chi2.sf(skew_stat, skew_df),
        "Mardia kurtosis (b2p)": b2,
        "Expected kurtosis p(p+2)": p * (p + 2),
        "Kurtosis z": kurt_z,
        "Kurtosis p": 2 * stats.norm.sf(abs(kurt_z)),
    }


# ============================================================
# GROUP COMPARISON (NON-RESPONSE BIAS)
# ============================================================

def compare_groups(data: pd.DataFrame, group_a: pd.Series, group_b: pd.Series,
                   label_a="Early", label_b="Late") -> pd.DataFrame:
    """Welch t-test, Levene, Mann-Whitney U and Cohen's d for each column."""
    rows = []
    for column in data.columns:
        values = pd.to_numeric(data[column], errors="coerce")
        a = values[group_a].dropna().to_numpy(dtype=float)
        b = values[group_b].dropna().to_numpy(dtype=float)
        row = {"Name": column, f"N {label_a}": len(a), f"N {label_b}": len(b)}
        if len(a) < 3 or len(b) < 3:
            rows.append(row)
            continue
        pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        t, p_t = stats.ttest_ind(a, b, equal_var=False)
        lev, p_lev = stats.levene(a, b, center="median")
        u, p_u = stats.mannwhitneyu(a, b, alternative="two-sided")
        row.update(
            {
                f"Mean {label_a}": a.mean(),
                f"SD {label_a}": a.std(ddof=1),
                f"Mean {label_b}": b.mean(),
                f"SD {label_b}": b.std(ddof=1),
                "Mean Difference": a.mean() - b.mean(),
                "Welch t": t,
                "t-test p": p_t,
                "Levene p": p_lev,
                "Mann-Whitney U": u,
                "Mann-Whitney p": p_u,
                "Cohen's d": (a.mean() - b.mean()) / pooled if pooled > 0 else np.nan,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def chi_square_groups(series: pd.Series, group_a: pd.Series, group_b: pd.Series) -> dict:
    mask = (group_a | group_b) & series.notna()
    groups = np.where(group_a[mask], "Early", "Late")
    table = pd.crosstab(series[mask].astype(str), groups)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return {"χ²": np.nan, "df": np.nan, "p": np.nan, "Test": "Not enough categories"}
    if table.shape == (2, 2) and (table.to_numpy() < 5).any():
        _, p = stats.fisher_exact(table.to_numpy())
        return {"χ²": np.nan, "df": 1, "p": p, "Test": "Fisher's exact"}
    chi2, p, dof, expected = stats.chi2_contingency(table)
    note = "Pearson χ²"
    if (expected < 5).mean() > 0.2:
        note += " (>20% expected counts < 5)"
    return {"χ²": chi2, "df": dof, "p": p, "Test": note}


# ============================================================
# COLLINEARITY
# ============================================================

def vif_table(data: pd.DataFrame) -> pd.DataFrame:
    """VIF and tolerance of every column regressed on all others (complete cases)."""
    X = data.apply(pd.to_numeric, errors="coerce").dropna()
    rows = []
    if X.shape[1] < 2:
        return pd.DataFrame([{"Name": c, "VIF": 1.0, "Tolerance": 1.0} for c in X.columns])
    R = np.corrcoef(X.to_numpy(dtype=float), rowvar=False)
    try:
        R_inv = np.linalg.inv(R)
        diag = np.diag(R_inv)
    except np.linalg.LinAlgError:
        diag = np.full(X.shape[1], np.inf)
    for column, vif in zip(X.columns, diag):
        vif = float(vif) if np.isfinite(vif) and vif > 0 else np.inf
        rows.append({"Name": column, "VIF": vif, "Tolerance": 1 / vif if np.isfinite(vif) else 0.0})
    return pd.DataFrame(rows)


def vif_label(vif, ideal=3.0, critical=5.0) -> str:
    if pd.isna(vif):
        return "Not available"
    if vif < ideal:
        return "🟢 No collinearity issue"
    if vif < critical:
        return "🟡 Possible collinearity"
    return "🔴 Critical collinearity"


def pls_variable_scores(df: pd.DataFrame, variables: dict) -> pd.DataFrame:
    """
    Construct scores from the PLS algorithm (each variable estimated as
    one block of all its items, Mode A or B), used for collinearity and
    full-collinearity CMB tests.
    """
    blocks = {name: list(info["items"]) for name, info in variables.items() if info["items"]}
    modes = {name: variables[name].get("type", "Reflective") for name in blocks}
    result = run_pls(df, blocks, [], modes)
    return result.scores


# ============================================================
# COMMON METHOD BIAS
# ============================================================

def harman_single_factor(data: pd.DataFrame) -> dict:
    """
    Harman's single-factor test on all measurement items.

    Reports the variance explained by the first unrotated principal
    component and by a single common factor (principal axis factoring).
    """
    X = data.apply(pd.to_numeric, errors="coerce").dropna()
    X = X.loc[:, X.std(ddof=1) > 0]
    k = X.shape[1]
    if k < 3 or len(X) <= k:
        return {}
    R = np.corrcoef(X.to_numpy(dtype=float), rowvar=False)
    eigenvalues = np.sort(np.linalg.eigvalsh(R))[::-1]
    pca_share = eigenvalues[0] / k

    # single-factor principal axis factoring
    try:
        communalities = 1 - 1 / np.diag(np.linalg.inv(R))
    except np.linalg.LinAlgError:
        communalities = np.full(k, 0.5)
    for _ in range(500):
        reduced = R.copy()
        np.fill_diagonal(reduced, communalities)
        values, vectors = np.linalg.eigh(reduced)
        loading = vectors[:, -1] * np.sqrt(max(values[-1], 0))
        new = np.clip(loading ** 2, 0.001, 0.999)
        if np.max(np.abs(new - communalities)) < 1e-6:
            communalities = new
            break
        communalities = new
    paf_share = (loading ** 2).sum() / k

    return {
        "items": k,
        "n": len(X),
        "eigenvalues": eigenvalues,
        "PCA first component (%)": 100 * pca_share,
        "Single factor PAF (%)": 100 * paf_share,
        "Factors with eigenvalue > 1": int((eigenvalues > 1).sum()),
        "loadings": pd.Series(np.abs(loading), index=X.columns),
    }


def full_collinearity_vif(scores: pd.DataFrame) -> pd.DataFrame:
    """Kock (2015): each construct regressed on all other constructs."""
    return vif_table(scores)


def marker_adjusted(correlations: pd.Series, r_marker: float, n: int) -> pd.DataFrame:
    """Lindell & Whitney (2001) CMV-adjusted correlations."""
    rows = []
    for name, r in correlations.items():
        r_adj = (r - r_marker) / (1 - r_marker) if r_marker < 1 else np.nan
        if np.isfinite(r_adj) and abs(r_adj) < 1 and n > 3:
            t = r_adj / np.sqrt((1 - r_adj ** 2) / (n - 3))
            p = 2 * stats.t.sf(abs(t), df=n - 3)
        else:
            t = p = np.nan
        rows.append({"Pair": name, "Original r": r, "Adjusted r": r_adj, "t": t, "p (adjusted)": p})
    return pd.DataFrame(rows)
