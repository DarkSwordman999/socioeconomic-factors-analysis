"""Многомерный анализ одного среза. Строка соответствует одному региону."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import MDS
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.multivariate.manova import MANOVA

from regions.validation import diagnostics, gram_schmidt
from regions.dataset import LAST_YEAR
from regions.indicators import FACTORS, TARGETS

FEATURES = [*FACTORS, *TARGETS, "unemployment", "doctors", "urban", "elderly"]
SEED = 42


def sample(panel, year=LAST_YEAR):
    frame = panel.loc[panel.year == year, ["region", "district", *FEATURES]].copy()
    if frame.empty or frame.region.duplicated().any() or frame.isna().any().any():
        raise ValueError("Нужен полный срез с одной строкой на регион")
    if (frame[FACTORS] <= 0).any().any():
        raise ValueError("Денежные показатели должны быть положительными")
    frame = frame.set_index("region").sort_index()
    data = frame[FEATURES].astype(float)
    data[FACTORS] = np.log(data[FACTORS])
    if not np.isfinite(data).all().all() or (data.std() == 0).any():
        raise ValueError("Проверьте конечность значений и дисперсию признаков")
    return data, frame.district


def factors(z):
    corr = z.corr().to_numpy()
    reduced = corr.copy()
    np.fill_diagonal(reduced, 0)
    initial = np.abs(reduced).max(axis=1)
    np.fill_diagonal(reduced, initial)
    eigen, vectors = np.linalg.eigh(reduced)
    keep = np.flatnonzero(eigen > 1)[::-1]
    if not len(keep):
        raise ValueError("Нет собственных значений выше порога 1")
    loads = vectors[:, keep] * np.sqrt(eigen[keep])
    loads *= np.sign(loads[np.abs(loads).argmax(axis=0), np.arange(len(keep))])
    names = [f"F{i+1}" for i in range(len(keep))]
    scores = pd.DataFrame(z.to_numpy() @ np.linalg.solve(corr, loads), index=z.index, columns=names)
    table = pd.DataFrame(loads, index=z.columns, columns=names)
    table["initial"] = initial
    table["communality"] = (loads ** 2).sum(axis=1)
    spectrum = pd.DataFrame({"eigenvalue": eigen[::-1], "retained": eigen[::-1] > 1})
    return table, scores, spectrum


def classify(data, groups):
    if groups.value_counts().min() < 2:
        raise ValueError("В каждом округе нужны минимум два региона")
    model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    pred = cross_val_predict(model, data, groups, cv=LeaveOneOut())
    result = pd.DataFrame({"district": groups, "predicted": pred}, index=data.index)
    matrix = pd.crosstab(result.district, result.predicted).reindex(
        columns=sorted(groups.unique()), fill_value=0)
    return result, matrix, balanced_accuracy_score(groups, pred)


def canonical(z, permutations=1999):
    # Ортонормированные базисы двух центрированных блоков.
    x, y = z[FACTORS].to_numpy(), z[TARGETS].to_numpy()
    if any(np.linalg.matrix_rank(a) < a.shape[1] for a in (x, y)):
        raise ValueError("Линейная зависимость внутри блока")
    qx, qy = gram_schmidt(x)[0], gram_schmidt(y)[0]
    u, roots, vt = np.linalg.svd(qx.T @ qy)
    a, b = qx @ u, qy @ vt.T
    sign = np.where(x[:, 2] @ a < 0, -1, 1)
    load = np.vstack([x.T @ a, y.T @ b]) * sign / np.sqrt(len(z) - 1)
    rng = np.random.default_rng(SEED)
    null = [np.linalg.svd(qx.T @ rng.permutation(qy), compute_uv=False)[0] for _ in range(permutations)]
    p = (1 + np.count_nonzero(null >= roots[0])) / (1 + permutations)
    return pd.DataFrame(load, index=FACTORS + TARGETS, columns=["C1", "C2", "C3"]), roots, p


def manova(data, groups):
    model = MANOVA.from_formula(" + ".join(TARGETS) + " ~ C(district)", data.assign(district=groups))
    stats = model.mv_test().results["C(district)"]["stat"].astype(float)
    means = data.groupby(groups)[TARGETS].mean()
    means.insert(0, "n", groups.value_counts())
    return stats, means


def scaling(z):
    coords = MDS(n_components=2, init="random", n_init=8, random_state=SEED,
                 max_iter=600, eps=1e-8, normalized_stress=False).fit_transform(z)
    original, projected = pdist(z), pdist(coords)
    error = np.linalg.norm(original - projected) / np.linalg.norm(original)
    distances = squareform(original)
    np.fill_diagonal(distances, np.inf)
    nearest = distances.argmin(axis=1)
    points = pd.DataFrame(coords, columns=["x", "y"], index=z.index)
    points["nearest"] = z.index[nearest]
    points["distance"] = distances.min(axis=1)
    return points, error


def analyse(panel):
    data, groups = sample(panel)
    z = (data - data.mean()) / data.std()
    loads, scores, spectrum = factors(z)
    classified, matrix, balanced = classify(data, groups)
    structure, roots, p = canonical(z)
    tests, means = manova(data, groups)
    points, error = scaling(z)
    tables = {"loadings": loads, "scores": scores, "spectrum": spectrum,
              "classification": classified, "confusion": matrix, "canonical": structure,
              "manova": tests, "districts": means, "mds": points.assign(district=groups)}
    metrics = {"balanced": balanced, "permutation_p": p, "distance_error": error,
               **{f"rho{i+1}": r for i, r in enumerate(roots)}}
    tables["metrics"] = pd.DataFrame([metrics])
    diagnostics(data, groups, z, tables, roots)
    return tables
