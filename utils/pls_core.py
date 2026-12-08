"""
Shared PLS-SEM engine used by the analysis pages.

Implements the standard PLS-SEM algorithm (Wold / Lohmöller) as used by
SmartPLS:

* indicators are standardised;
* outer weights are estimated iteratively with Mode A (reflective,
  correlation weights) or Mode B (formative, regression weights);
* inner weights use the path weighting scheme (SmartPLS default);
* convergence when the summed absolute change of the outer weights is
  below 1e-7 (max. 300 iterations);
* final construct scores are standardised; path coefficients are OLS
  regressions on the standardised scores, so they are standardised betas.

Also provides bootstrapping, the disjoint two-stage approach for
higher-order constructs, reverse-coding helpers and a cycle check.

Keeping all estimation in one module guarantees that every page reports
the same numbers for the same model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# GENERAL HELPERS
# ============================================================

def to_numeric_frame(data: pd.DataFrame) -> pd.DataFrame:
    return data.apply(pd.to_numeric, errors="coerce")


def standardize_array(values: np.ndarray) -> np.ndarray:
    """Standardise columns of a 2-D array (sample SD, ddof=1)."""
    values = np.asarray(values, dtype=float)
    mean = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1)
    sd = np.where((sd > 0) & np.isfinite(sd), sd, 1.0)
    return (values - mean) / sd


def standardize_series(series: pd.Series) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    sd = series.std(ddof=1)
    if pd.isna(sd) or sd == 0:
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / sd


def ols_standardized(y: pd.Series, X: pd.DataFrame) -> dict | None:
    """
    OLS on standardised variables (complete cases).

    Returns standardised betas, their classical standard errors,
    t-values and p-values (all conditional on every predictor in X),
    plus R² and N.
    """
    combined = pd.concat(
        [pd.to_numeric(y, errors="coerce").rename("__y__"),
         to_numeric_frame(X)],
        axis=1,
    ).replace([np.inf, -np.inf], np.nan).dropna()

    k = X.shape[1]
    n = len(combined)
    if k == 0 or n <= k + 1:
        return None

    yv = standardize_array(combined[["__y__"]].to_numpy())[:, 0]
    Xv = standardize_array(combined[list(X.columns)].to_numpy())
    design = np.column_stack([np.ones(n), Xv])

    try:
        beta, *_ = np.linalg.lstsq(design, yv, rcond=None)
    except np.linalg.LinAlgError:
        return None

    residuals = yv - design @ beta
    ss_res = float(residuals @ residuals)
    ss_tot = float(((yv - yv.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    dof = n - k - 1
    try:
        cov = (ss_res / dof) * np.linalg.pinv(design.T @ design)
        se = np.sqrt(np.clip(np.diag(cov)[1:], 0, None))
    except Exception:
        se = np.full(k, np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        t_values = beta[1:] / se
    p_values = 2 * stats.t.sf(np.abs(t_values), df=dof)

    return {
        "betas": pd.Series(beta[1:], index=X.columns),
        "se": pd.Series(se, index=X.columns),
        "t": pd.Series(t_values, index=X.columns),
        "p": pd.Series(p_values, index=X.columns),
        "r2": r2,
        "n": n,
    }


def normal_two_sided_p(t_value: float) -> float:
    if t_value is None or not np.isfinite(t_value):
        return np.nan
    return float(2 * stats.norm.sf(abs(t_value)))


# ============================================================
# MODEL STRUCTURE CHECKS
# ============================================================

def find_cycle(paths) -> list | None:
    """
    Return a list of constructs forming a cycle (e.g. [A, B, A]) or None.

    `paths` is an iterable of (predictor, outcome) pairs.
    PLS-SEM requires a recursive (acyclic) structural model.
    """
    graph: dict = {}
    for predictor, outcome in paths:
        graph.setdefault(predictor, []).append(outcome)
        graph.setdefault(outcome, [])

    WHITE, GREY, BLACK = 0, 1, 2
    colour = {node: WHITE for node in graph}
    stack: list = []

    def visit(node):
        colour[node] = GREY
        stack.append(node)
        for nxt in graph[node]:
            if colour[nxt] == GREY:
                return stack[stack.index(nxt):] + [nxt]
            if colour[nxt] == WHITE:
                found = visit(nxt)
                if found:
                    return found
        stack.pop()
        colour[node] = BLACK
        return None

    for node in graph:
        if colour[node] == WHITE:
            found = visit(node)
            if found:
                return found
    return None


# ============================================================
# REVERSE-CODED ITEMS
# ============================================================

def reverse_code(series: pd.Series, scale_min: float, scale_max: float) -> pd.Series:
    """Reverse a Likert item: x' = (min + max) - x."""
    return (scale_min + scale_max) - pd.to_numeric(series, errors="coerce")


def apply_reverse_coding(df: pd.DataFrame, reverse_items, scale_min, scale_max) -> pd.DataFrame:
    out = df.copy()
    for item in reverse_items or []:
        if item in out.columns:
            out[item] = reverse_code(out[item], scale_min, scale_max)
    return out


def suggest_reverse_items(item_data: pd.DataFrame) -> list:
    """
    Items whose corrected item-total correlation is negative.

    Such items usually are reverse-worded and not yet recoded.
    """
    data = to_numeric_frame(item_data).dropna()
    if data.shape[1] < 2 or data.shape[0] < 5:
        return []
    flagged = []
    for column in data.columns:
        rest = data.drop(columns=column)
        if rest.shape[1] == 0:
            continue
        rest_total = standardize_array(rest.to_numpy()).sum(axis=1)
        if np.std(data[column]) == 0 or np.std(rest_total) == 0:
            continue
        correlation = np.corrcoef(data[column].to_numpy(), rest_total)[0, 1]
        if np.isfinite(correlation) and correlation < 0:
            flagged.append(column)
    return flagged


def detect_likert_columns(df: pd.DataFrame, max_unique: int = 11) -> list:
    """
    Heuristic: numeric columns with few distinct small integer values.

    Used so that ID, age, income etc. are not checked against a
    Likert range.
    """
    likert = []
    for column in df.columns:
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if values.empty:
            continue
        if not np.allclose(values, np.round(values)):
            continue
        unique = values.unique()
        if len(unique) <= max_unique and values.min() >= -10 and values.max() <= 11:
            likert.append(column)
    return likert


# ============================================================
# PLS ALGORITHM
# ============================================================

@dataclass
class PLSResult:
    constructs: list
    blocks: dict
    modes: dict
    paths: list
    n: int
    weights: dict
    loadings: dict
    scores: pd.DataFrame
    path_coefficients: pd.DataFrame
    r2: dict
    r2_adjusted: dict
    iterations: int
    converged: bool
    indicator_data: pd.DataFrame
    warnings: list = field(default_factory=list)

    def path_table(self) -> pd.DataFrame:
        rows = []
        for predictor, outcome in self.paths:
            rows.append({
                "Predictor": predictor,
                "Outcome": outcome,
                "Path Coefficient (β)": self.path_coefficients.loc[predictor, outcome],
            })
        return pd.DataFrame(rows)

    def loading_table(self) -> pd.DataFrame:
        rows = []
        for construct, items in self.blocks.items():
            for item in items:
                rows.append({
                    "Construct": construct,
                    "Indicator": item,
                    "Mode": self.modes[construct],
                    "Outer Loading": self.loadings[construct][item],
                    "Outer Weight": self.weights[construct][item],
                })
        return pd.DataFrame(rows)

    def total_effects(self) -> pd.DataFrame:
        B = self.path_coefficients.to_numpy()
        size = B.shape[0]
        total = np.linalg.inv(np.eye(size) - B) - np.eye(size)
        return pd.DataFrame(total, index=self.constructs, columns=self.constructs)

    def specific_indirect_effects(self, max_length: int = 6) -> pd.DataFrame:
        rows = []
        for chain in enumerate_chains(self.paths, max_length):
            value = 1.0
            for a, b in zip(chain[:-1], chain[1:]):
                value *= self.path_coefficients.loc[a, b]
            rows.append({"Path": " → ".join(chain), "Chain": tuple(chain), "Specific Indirect Effect": value})
        return pd.DataFrame(rows, columns=["Path", "Chain", "Specific Indirect Effect"])


def enumerate_chains(paths, max_length: int = 6) -> list:
    """All directed chains with at least one mediator (length >= 3 nodes)."""
    graph: dict = {}
    for a, b in paths:
        graph.setdefault(a, []).append(b)
    chains = []

    def walk(chain):
        if len(chain) >= 3:
            chains.append(list(chain))
        if len(chain) >= max_length:
            return
        for nxt in graph.get(chain[-1], []):
            if nxt not in chain:
                walk(chain + [nxt])

    for start in list(graph):
        walk([start])
    return chains


def prepare_indicator_data(df: pd.DataFrame, blocks: dict, missing: str = "mean") -> tuple[pd.DataFrame, list]:
    """
    Select and clean the indicator matrix.

    missing="mean"     → mean replacement (SmartPLS default)
    missing="casewise" → listwise deletion
    """
    items = list(dict.fromkeys(item for block in blocks.values() for item in block))
    missing_columns = [item for item in items if item not in df.columns]
    if missing_columns:
        raise ValueError(f"Indicators not found in the dataset: {', '.join(missing_columns)}")

    data = to_numeric_frame(df[items]).replace([np.inf, -np.inf], np.nan)
    notes = []
    all_missing = [c for c in data.columns if data[c].notna().sum() == 0]
    if all_missing:
        raise ValueError(f"Indicators with no numeric values: {', '.join(all_missing)}")

    if missing == "casewise":
        before = len(data)
        data = data.dropna()
        if len(data) < before:
            notes.append(f"Casewise deletion removed {before - len(data)} incomplete response(s).")
    else:
        n_missing = int(data.isna().sum().sum())
        if n_missing:
            notes.append(f"{n_missing} missing value(s) replaced by the indicator mean.")
        data = data.fillna(data.mean())

    constant = [c for c in data.columns if data[c].std(ddof=1) == 0 or pd.isna(data[c].std(ddof=1))]
    if constant:
        raise ValueError(f"Indicators with zero variance: {', '.join(constant)}")
    return data, notes


def _estimate(X: np.ndarray, block_index: dict, constructs: list, modes: dict,
              paths: list, max_iter: int = 300, tol: float = 1e-7):
    """Core PLS iterations on a standardised indicator array."""
    n = X.shape[0]
    c_index = {name: i for i, name in enumerate(constructs)}
    m = len(constructs)

    predecessors = {c: [] for c in constructs}
    successors = {c: [] for c in constructs}
    for a, b in paths:
        predecessors[b].append(a)
        successors[a].append(b)

    weights = {c: np.ones(len(block_index[c])) for c in constructs}

    def scores_from(wts):
        Y = np.empty((n, m))
        for c in constructs:
            raw = X[:, block_index[c]] @ wts[c]
            sd = raw.std(ddof=1)
            Y[:, c_index[c]] = (raw - raw.mean()) / (sd if sd > 0 else 1.0)
        return Y

    Y = scores_from(weights)
    converged = False
    iteration = 0
    for iteration in range(1, max_iter + 1):
        # ---- inner approximation (path weighting scheme) ----
        Z = np.zeros_like(Y)
        for c in constructs:
            j = c_index[c]
            inner = np.zeros(n)
            preds = predecessors[c]
            if preds:
                P = Y[:, [c_index[p] for p in preds]]
                coef, *_ = np.linalg.lstsq(P, Y[:, j], rcond=None)
                inner += P @ coef
            for s in successors[c]:
                k = c_index[s]
                inner += np.corrcoef(Y[:, j], Y[:, k])[0, 1] * Y[:, k]
            if not preds and not successors[c]:
                inner = Y[:, j]
            sd = inner.std(ddof=1)
            Z[:, j] = (inner - inner.mean()) / (sd if sd > 0 else 1.0)

        # ---- outer approximation ----
        new_weights = {}
        for c in constructs:
            Xb = X[:, block_index[c]]
            z = Z[:, c_index[c]]
            if Xb.shape[1] == 1:
                w = np.ones(1)
            elif modes[c] == "B":
                w, *_ = np.linalg.lstsq(Xb, z, rcond=None)
            else:
                w = Xb.T @ z / (n - 1)
            raw = Xb @ w
            sd = raw.std(ddof=1)
            new_weights[c] = w / (sd if sd > 0 else 1.0)

        change = sum(np.abs(new_weights[c] - weights[c]).sum() for c in constructs)
        weights = new_weights
        Y = scores_from(weights)
        if change < tol:
            converged = True
            break

    return weights, Y, iteration, converged


def run_pls(df: pd.DataFrame, blocks: dict, paths, modes: dict | None = None,
            missing: str = "mean", max_iter: int = 300, tol: float = 1e-7,
            _prepared: pd.DataFrame | None = None) -> PLSResult:
    """
    Estimate a PLS path model.

    blocks : {construct: [indicator, ...]}
    paths  : [(predictor, outcome), ...]
    modes  : {construct: "A" | "B"}  (default "A"; "Reflective"/"Formative" accepted)
    """
    constructs = list(blocks.keys())
    paths = [(str(a), str(b)) for a, b in paths]
    for a, b in paths:
        if a not in blocks or b not in blocks:
            raise ValueError(f"Path {a} → {b} uses a construct without indicators.")
        if a == b:
            raise ValueError(f"Path {a} → {b} connects a construct to itself.")
    cycle = find_cycle(paths)
    if cycle:
        raise ValueError("The structural model contains a cycle: " + " → ".join(cycle))

    norm_modes = {}
    for c in constructs:
        value = str((modes or {}).get(c, "A")).strip().lower()
        norm_modes[c] = "B" if value in ("b", "formative", "mode b") else "A"

    notes: list = []
    if _prepared is None:
        data, notes = prepare_indicator_data(df, blocks, missing)
    else:
        data = _prepared
    if len(data) < 10:
        raise ValueError("At least 10 complete responses are required.")

    columns = list(data.columns)
    block_index = {c: [columns.index(item) for item in blocks[c]] for c in constructs}
    X = standardize_array(data.to_numpy())

    weights, Y, iterations, converged = _estimate(X, block_index, constructs, norm_modes, paths, max_iter, tol)

    # Sign indeterminacy: orient each construct so most loadings are positive.
    loadings = {}
    for c in constructs:
        Xb = X[:, block_index[c]]
        y = Y[:, constructs.index(c)]
        lds = np.array([np.corrcoef(Xb[:, i], y)[0, 1] for i in range(Xb.shape[1])])
        if np.nansum(lds) < 0:
            weights[c] = -weights[c]
            Y[:, constructs.index(c)] = -y
            lds = -lds
        loadings[c] = pd.Series(lds, index=blocks[c])

    weight_series = {c: pd.Series(weights[c], index=blocks[c]) for c in constructs}
    scores = pd.DataFrame(Y, columns=constructs, index=data.index)

    B = pd.DataFrame(0.0, index=constructs, columns=constructs)
    r2, r2_adj = {}, {}
    for c in constructs:
        preds = [a for a, b in paths if b == c]
        if not preds:
            continue
        P = Y[:, [constructs.index(p) for p in preds]]
        y = Y[:, constructs.index(c)]
        coef, *_ = np.linalg.lstsq(P, y, rcond=None)
        for p, value in zip(preds, coef):
            B.loc[p, c] = value
        resid = y - P @ coef
        r2[c] = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
        n, k = len(y), len(preds)
        r2_adj[c] = 1 - (1 - r2[c]) * (n - 1) / (n - k - 1) if n - k - 1 > 0 else np.nan

    if not converged:
        notes.append(f"The PLS algorithm did not converge within {max_iter} iterations.")

    return PLSResult(
        constructs=constructs, blocks=blocks, modes=norm_modes, paths=paths,
        n=len(data), weights=weight_series, loadings=loadings, scores=scores,
        path_coefficients=B, r2=r2, r2_adjusted=r2_adj, iterations=iterations,
        converged=converged, indicator_data=data, warnings=notes,
    )


# ============================================================
# QUALITY CRITERIA
# ============================================================

def composite_reliability(loadings) -> float:
    """rho_c from standardised loadings (signed)."""
    lds = np.asarray(loadings, dtype=float)
    lds = lds[np.isfinite(lds)]
    if len(lds) < 2:
        return np.nan
    numerator = lds.sum() ** 2
    denominator = numerator + (1 - lds ** 2).sum()
    return float(numerator / denominator) if denominator > 0 else np.nan


def average_variance_extracted(loadings) -> float:
    lds = np.asarray(loadings, dtype=float)
    lds = lds[np.isfinite(lds)]
    return float(np.mean(lds ** 2)) if len(lds) else np.nan


def rho_a(result: PLSResult, construct: str) -> float:
    """Dijkstra-Henseler rho_A for a Mode A construct."""
    items = result.blocks[construct]
    if len(items) < 2:
        return np.nan
    data = result.indicator_data[items]
    S = np.corrcoef(standardize_array(data.to_numpy()), rowvar=False)
    w = result.weights[construct].to_numpy()
    off = S - np.diag(np.diag(S))
    ww = np.outer(w, w)
    off_w = ww - np.diag(np.diag(ww))
    denominator = w @ off_w @ w
    if denominator == 0:
        return np.nan
    return float((w @ w) ** 2 * (w @ off @ w) / denominator)


def cronbach_alpha(data: pd.DataFrame) -> float:
    data = to_numeric_frame(data).dropna()
    if data.shape[1] < 2 or data.shape[0] < 2:
        return np.nan
    total_variance = data.sum(axis=1).var(ddof=1)
    if pd.isna(total_variance) or total_variance == 0:
        return np.nan
    k = data.shape[1]
    return float(k / (k - 1) * (1 - data.var(axis=0, ddof=1).sum() / total_variance))


def htmt(data: pd.DataFrame, items_1: list, items_2: list) -> float:
    """Heterotrait–monotrait ratio (Henseler et al., 2015), absolute correlations."""
    combined = to_numeric_frame(data[list(dict.fromkeys(items_1 + items_2))]).dropna()
    if combined.shape[0] < 3 or len(items_1) < 2 or len(items_2) < 2:
        return np.nan
    R = combined.corr().abs()
    hetero = R.loc[items_1, items_2].to_numpy().mean()

    def mono(items):
        sub = R.loc[items, items].to_numpy()
        return sub[np.triu_indices(len(items), 1)].mean()

    denominator = np.sqrt(mono(items_1) * mono(items_2))
    return float(hetero / denominator) if denominator > 0 else np.nan


def f_squared(scores: pd.DataFrame, outcome: str, predictors: list, target: str) -> float:
    full = ols_standardized(scores[outcome], scores[predictors])
    if full is None:
        return np.nan
    remaining = [p for p in predictors if p != target]
    if remaining:
        reduced = ols_standardized(scores[outcome], scores[remaining])
        if reduced is None:
            return np.nan
        r2_excluded = reduced["r2"]
    else:
        r2_excluded = 0.0
    if 1 - full["r2"] <= 0:
        return np.nan
    return float((full["r2"] - r2_excluded) / (1 - full["r2"]))


def q2_cross_validated(scores: pd.DataFrame, outcome: str, predictors: list,
                       folds: int = 10, seed: int = 42) -> float:
    """
    k-fold cross-validated Q² on construct scores (shuffled folds).

    Every observation is predicted exactly once; if any fold cannot be
    estimated the result is NaN rather than an inflated value.
    """
    data = scores[[outcome] + list(predictors)].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(data)
    if n < max(20, folds) or not predictors:
        return np.nan
    order = np.random.default_rng(seed).permutation(n)
    y = data[outcome].to_numpy(dtype=float)
    X = data[list(predictors)].to_numpy(dtype=float)
    predicted = np.full(n, np.nan)
    for test in np.array_split(order, folds):
        train = np.setdiff1d(order, test)
        if len(train) <= X.shape[1] + 1:
            return np.nan
        design = np.column_stack([np.ones(len(train)), X[train]])
        coef, *_ = np.linalg.lstsq(design, y[train], rcond=None)
        predicted[test] = np.column_stack([np.ones(len(test)), X[test]]) @ coef
    if not np.all(np.isfinite(predicted)):
        return np.nan
    sse = ((y - predicted) ** 2).sum()
    sso = ((y - y.mean()) ** 2).sum()
    return float(1 - sse / sso) if sso > 0 else np.nan


# ============================================================
# BOOTSTRAP
# ============================================================

def bootstrap_pls(result: PLSResult, n_boot: int = 5000, seed: int = 42,
                  confidence: float = 0.95, progress=None) -> dict:
    """
    Re-estimate the full PLS model on bootstrap samples.

    Returns tables for path coefficients, specific indirect effects,
    total effects, outer loadings and outer weights.
    """
    data = result.indicator_data
    n = len(data)
    rng = np.random.default_rng(seed)
    chains = enumerate_chains(result.paths)
    constructs = result.constructs

    path_draws = {p: [] for p in result.paths}
    indirect_draws = {tuple(c): [] for c in chains}
    total_draws = {}
    loading_draws = {(c, i): [] for c in constructs for i in result.blocks[c]}
    weight_draws = {(c, i): [] for c in constructs for i in result.blocks[c]}
    failures = 0

    for b in range(int(n_boot)):
        sample = data.iloc[rng.integers(0, n, size=n)].reset_index(drop=True)
        if (sample.std(ddof=1) == 0).any():
            failures += 1
            continue
        try:
            res = run_pls(None, result.blocks, result.paths, result.modes, _prepared=sample)
        except Exception:
            failures += 1
            continue
        B = res.path_coefficients
        for a, c in result.paths:
            path_draws[(a, c)].append(B.loc[a, c])
        for chain in chains:
            value = 1.0
            for x, y in zip(chain[:-1], chain[1:]):
                value *= B.loc[x, y]
            indirect_draws[tuple(chain)].append(value)
        T = res.total_effects()
        for a in constructs:
            for c in constructs:
                if a != c:
                    total_draws.setdefault((a, c), []).append(T.loc[a, c])
        for c in constructs:
            for i in result.blocks[c]:
                loading_draws[(c, i)].append(res.loadings[c][i])
                weight_draws[(c, i)].append(res.weights[c][i])
        if progress is not None and (b % 25 == 0 or b == n_boot - 1):
            progress((b + 1) / n_boot)

    lower_q = 100 * (1 - confidence) / 2
    upper_q = 100 - lower_q

    def summarise(original, draws):
        values = np.asarray(draws, dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < 10:
            return dict(mean=np.nan, sd=np.nan, t=np.nan, p=np.nan, lo=np.nan, hi=np.nan)
        sd = values.std(ddof=1)
        t = original / sd if sd > 0 else np.nan
        return dict(mean=values.mean(), sd=sd, t=t, p=normal_two_sided_p(t),
                    lo=np.percentile(values, lower_q), hi=np.percentile(values, upper_q))

    def table(items, label_fn, original_fn, draw_dict):
        rows = []
        for key in items:
            original = original_fn(key)
            s = summarise(original, draw_dict[key])
            row = label_fn(key)
            row.update({
                "Original Sample (O)": original,
                "Sample Mean (M)": s["mean"],
                "Standard Deviation (STDEV)": s["sd"],
                "T Statistics (|O/STDEV|)": abs(s["t"]) if np.isfinite(s["t"]) else np.nan,
                "P Values": s["p"],
                f"{lower_q:.1f}% CI": s["lo"],
                f"{upper_q:.1f}% CI": s["hi"],
            })
            rows.append(row)
        return pd.DataFrame(rows)

    B0 = result.path_coefficients
    T0 = result.total_effects()

    paths_df = table(result.paths, lambda k: {"Predictor": k[0], "Outcome": k[1]},
                     lambda k: B0.loc[k[0], k[1]], path_draws)

    def chain_value(chain):
        value = 1.0
        for x, y in zip(chain[:-1], chain[1:]):
            value *= B0.loc[x, y]
        return value

    indirect_df = table([tuple(c) for c in chains],
                        lambda k: {"Path": " → ".join(k), "From": k[0], "To": k[-1],
                                   "Mediators": " → ".join(k[1:-1])},
                        chain_value, indirect_draws)
    total_keys = [k for k in total_draws if abs(T0.loc[k[0], k[1]]) > 0]
    total_df = table(total_keys, lambda k: {"Predictor": k[0], "Outcome": k[1]},
                     lambda k: T0.loc[k[0], k[1]], total_draws)
    loading_df = table(list(loading_draws), lambda k: {"Construct": k[0], "Indicator": k[1]},
                       lambda k: result.loadings[k[0]][k[1]], loading_draws)
    weight_df = table(list(weight_draws), lambda k: {"Construct": k[0], "Indicator": k[1]},
                      lambda k: result.weights[k[0]][k[1]], weight_draws)

    return {
        "paths": paths_df,
        "indirect": indirect_df,
        "total": total_df,
        "loadings": loading_df,
        "weights": weight_df,
        "n_boot": int(n_boot),
        "failures": failures,
        "confidence": confidence,
    }


# ============================================================
# HIGHER-ORDER CONSTRUCTS (DISJOINT TWO-STAGE APPROACH)
# ============================================================

def _mode_of(value) -> str:
    return "B" if str(value).strip().lower() in ("formative", "b", "mode b") else "A"


def two_stage_hoc(df: pd.DataFrame, hoc_models: dict, simple_constructs: dict,
                  paths, missing: str = "mean"):
    """
    Disjoint two-stage approach (Sarstedt et al., 2019; Becker et al., 2023).

    Stage 1: every lower-order dimension is estimated as its own
             construct; each HOC in the structural model is replaced by
             its dimensions.
    Stage 2: the dimension scores from stage 1 become the indicators of
             the HOC, which is then estimated with the other constructs.

    Returns (stage2_result, stage1_result, stage2_dataframe).
    """
    simple_constructs = simple_constructs or {}
    hoc_dims: dict = {}
    blocks1: dict = {}
    modes1: dict = {}
    for hoc_name, info in hoc_models.items():
        dims = info.get("dimensions", {}) if isinstance(info, dict) else {}
        hoc_dims[hoc_name] = []
        for dim_name, dim_info in dims.items():
            items = [i for i in (dim_info or {}).get("items", []) if i]
            if not items:
                continue
            hoc_dims[hoc_name].append(dim_name)
            blocks1[dim_name] = items
            modes1[dim_name] = _mode_of((dim_info or {}).get("type", "Reflective"))

    used = {c for p in paths for c in p}
    for name, info in simple_constructs.items():
        if name in hoc_dims or name in blocks1:
            continue
        if name not in used:
            continue
        items = [i for i in info.get("items", []) if i]
        if items:
            blocks1[name] = items
            modes1[name] = _mode_of(info.get("type", "Reflective"))

    for name in used:
        if name not in hoc_dims and name not in blocks1:
            raise ValueError(f"Construct '{name}' in the structural model has no indicators or dimensions.")

    def expand(name):
        return hoc_dims.get(name, [name])

    paths1 = []
    for a, b in paths:
        for x in expand(a):
            for y in expand(b):
                if x != y and (x, y) not in paths1:
                    paths1.append((x, y))
    # Dimensions of a HOC that is not used in the structural model still
    # need to be estimated so the HOC can be described.
    stage1 = run_pls(df, blocks1, paths1, modes1, missing=missing)

    stage2_data = pd.DataFrame(index=stage1.indicator_data.index)
    blocks2: dict = {}
    modes2: dict = {}
    for hoc_name, dims in hoc_dims.items():
        if hoc_name not in used or not dims:
            continue
        indicator_names = []
        for dim in dims:
            column = f"{dim} (LOC score)"
            stage2_data[column] = stage1.scores[dim]
            indicator_names.append(column)
        blocks2[hoc_name] = indicator_names
        modes2[hoc_name] = _mode_of(hoc_models[hoc_name].get("type", "Reflective"))

    for name in used:
        if name in blocks2:
            continue
        items = blocks1[name]
        for item in items:
            stage2_data[item] = stage1.indicator_data[item]
        blocks2[name] = items
        modes2[name] = modes1[name]

    stage2 = run_pls(stage2_data, blocks2, list(paths), modes2, missing="mean")
    stage2.warnings = stage1.warnings + stage2.warnings
    return stage2, stage1, stage2_data
