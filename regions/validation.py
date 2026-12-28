"""Проверки устойчивости многомерного анализа среза регионов."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import chi2, spearmanr, ttest_ind
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.multivariate.factor_rotation import rotate_factors
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.multivariate import test_cov_oneway

from regions.indicators import FACTORS, TARGETS

REPS = 999


def gram_schmidt(matrix):
    """Модифицированный процесс Грама — Шмидта с повторным проходом."""
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or x.shape[0] < x.shape[1]:
        raise ValueError("Нужна конечная матрица с числом строк не меньше числа столбцов")
    q = np.zeros_like(x)
    r = np.zeros((x.shape[1], x.shape[1]))
    tol = np.finfo(float).eps * max(x.shape) * np.linalg.norm(x)
    for j in range(x.shape[1]):
        v = x[:, j].copy()
        for _ in range(2):
            for i in range(j):
                proj = q[:, i] @ v
                r[i, j] += proj
                v -= proj * q[:, i]
        r[j, j] = np.linalg.norm(v)
        if r[j, j] <= tol:
            raise ValueError("Линейная зависимость столбцов")
        q[:, j] = v / r[j, j]
    return q, r


def check_basis(z, roots):
    rows, reference = [], []
    for cols, name in [(FACTORS, "X"), (TARGETS, "Y")]:
        block = z[cols].to_numpy()
        q, r = gram_schmidt(block)
        reference.append(np.linalg.qr(block)[0])
        for i, col in enumerate(cols):
            rows.append({"block": name, "variable": col, "residual_norm": r[i, i],
                         "orth_error": np.linalg.norm(q.T @ q - np.eye(len(cols))),
                         "relative_error": np.linalg.norm(q @ r - block) / np.linalg.norm(block)})
    other = np.linalg.svd(reference[0].T @ reference[1], compute_uv=False)
    return pd.DataFrame(rows), np.max(np.abs(other - roots))


def factor_checks(z, tables):
    n, p = z.shape
    corr = z.corr().to_numpy(copy=True)
    prec = np.linalg.inv(corr)
    diag = np.sqrt(np.diag(prec))
    partial = -prec / np.outer(diag, diag)
    np.fill_diagonal(partial, 0)
    sign, logdet = np.linalg.slogdet(corr)
    if sign <= 0:
        raise ValueError("Невырожденная корреляционная матрица обязательна")
    statistic = -(n - 1 - (2 * p + 5) / 6) * logdet
    df = p * (p - 1) // 2
    np.fill_diagonal(corr, 0)
    a, b = (corr**2).sum(axis=0), (partial**2).sum(axis=0)
    tables["msa"] = pd.DataFrame({"msa": a / (a + b)}, index=z.columns)
    reduced_corr = corr.copy()
    np.fill_diagonal(reduced_corr, np.abs(corr).max(axis=0))
    rng = np.random.default_rng(42)
    # Независимые перестановки сохраняют эмпирические распределения столбцов.
    null = np.empty((REPS, p))
    for k in range(REPS):
        random = rng.permuted(z.to_numpy(), axis=0)
        reduced = np.corrcoef(random.T)
        np.fill_diagonal(reduced, 0)
        np.fill_diagonal(reduced, np.abs(reduced).max(axis=0))
        null[k] = np.linalg.eigvalsh(reduced)[::-1]
    observed = tables["spectrum"].eigenvalue.to_numpy()
    limit = np.quantile(null, .95, axis=0)
    keep = np.logical_and.accumulate((observed > limit) & (observed > 0))
    tables["parallel"] = pd.DataFrame({"observed": observed, "p95": limit, "keep": keep},
                                       index=pd.RangeIndex(1, p + 1, name="rank"))
    count = int(keep.sum())
    if not count:
        raise ValueError("Параллельный анализ не выделил факторов")
    values, vectors = np.linalg.eigh(reduced_corr)
    alt = vectors[:, ::-1][:, :count] * np.sqrt(values[::-1][:count])
    if count > 1:
        alt, _ = rotate_factors(alt, "varimax")
    alt *= np.sign(alt[np.abs(alt).argmax(axis=0), np.arange(count)])
    tables["parallel_loadings"] = pd.DataFrame(alt, index=z.columns,
                                                columns=[f"F{i+1}" for i in range(count)])
    raw = tables["loadings"].filter(regex=r"^F\d+$")
    rotated, transform = rotate_factors(raw.to_numpy(), "varimax")
    signs = np.sign(rotated[np.abs(rotated).argmax(axis=0), np.arange(raw.shape[1])])
    tables["varimax"] = pd.DataFrame(rotated * signs, columns=raw.columns, index=raw.index)
    tables["rotated_scores"] = tables["scores"] @ (transform * signs)
    tables["rotated_scores"].columns = raw.columns
    return {"kmo": a.sum() / (a + b).sum(), "bartlett": statistic, "df": df,
            "bartlett_p": chi2.sf(statistic, df), "parallel_count": int(keep.sum())}


def compare(data, groups, tables):
    # Полная регуляризованная ковариация даже при n класса < p.
    qda = make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis(solver="eigen", shrinkage=.5))
    predictions = tables["classification"].copy()
    predictions = predictions.rename(columns={"predicted": "LDA"})
    predictions["QDA"] = cross_val_predict(qda, data, groups, cv=LeaveOneOut())
    tables["cv_predictions"] = predictions
    rows = []
    for name in ["LDA", "QDA"]:
        y = predictions[name]
        rows.append({"method": name, "correct": int((y == groups).sum()),
                     "accuracy": (y == groups).mean(), "balanced": balanced_accuracy_score(groups, y)})
    tables["cv"] = pd.DataFrame(rows).set_index("method")


def mardia(x):
    centered = x - x.mean(axis=-2, keepdims=True)
    q = np.linalg.qr(centered)[0]
    gram = x.shape[-2] * (q @ q.swapaxes(-1, -2))
    return (gram**3).mean(axis=(-2, -1)), (np.diagonal(gram, axis1=-2, axis2=-1)**2).mean(axis=-1)


def group_checks(data, groups, tables):
    samples = {name: part[TARGETS].to_numpy() for name, part in data.groupby(groups)}
    box = test_cov_oneway([np.cov(x.T) for x in samples.values()], [len(x) for x in samples.values()])
    rng = np.random.default_rng(42)
    rows = []
    for name, x in samples.items():
        row = {"district": name, "n": len(x)}
        if len(x) > x.shape[1] + 1:
            skew, kurt = mardia(x)
            s, k = mardia(rng.normal(size=(REPS, *x.shape)))
            row.update(skew=skew, kurtosis=kurt, p_skew=(1 + (s >= skew).sum()) / (REPS + 1),
                       p_kurtosis=min(1., 2 * (1 + min((k >= kurt).sum(), (k <= kurt).sum())) / (REPS + 1)))
        rows.append(row)
    normal = pd.DataFrame(rows).set_index("district")
    pvals = normal[["p_skew", "p_kurtosis"]].dropna()
    normal.loc[pvals.index, ["holm_skew", "holm_kurtosis"]] = multipletests(
        pvals.to_numpy().ravel(), method="holm")[1].reshape(-1, 2)
    tables["normality"] = normal
    rows = []
    for (left, x), (right, y) in combinations(samples.items(), 2):
        test = ttest_ind(x, y, equal_var=False)
        ci = test.confidence_interval()
        for i, target in enumerate(TARGETS):
            rows.append({"left": left, "right": right, "target": target,
                         "delta": x[:, i].mean() - y[:, i].mean(), "low": ci.low[i],
                         "high": ci.high[i], "p": test.pvalue[i]})
    pairs = pd.DataFrame(rows)
    pairs["holm"] = multipletests(pairs.p, method="holm")[1]
    tables["contrasts"] = pairs.sort_values("holm").reset_index(drop=True)
    return {"box_m": box.statistic_base, "box_p": box.pvalue_f, "reject": int((pairs.holm < .05).sum())}


def diagnostics(data, groups, z, tables, roots):
    metrics = factor_checks(z, tables)
    compare(data, groups, tables)
    metrics.update(group_checks(data, groups, tables))
    tables["basis"], metrics["qr_difference"] = check_basis(z, roots)
    i, j = np.triu_indices(len(z), 1)
    original, projected = pdist(z), pdist(tables["mds"][["x", "y"]])
    tables["shepard"] = pd.DataFrame({"first": z.index[i], "second": z.index[j],
                                     "original": original, "projected": projected})
    metrics["spearman"] = spearmanr(original, projected).statistic
    tables["diagnostics"] = pd.DataFrame([metrics])
