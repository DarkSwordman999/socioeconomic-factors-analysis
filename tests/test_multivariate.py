"""Независимые проверки многомерного анализа и опубликованных результатов."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import subspace_angles
from scipy.spatial.distance import pdist, squareform
from streamlit.testing.v1 import AppTest

from regions.dataset import load_panel
from regions.indicators import FACTORS, TARGETS
from regions.multivariate import analyse, sample

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def result():
    return analyse(load_panel())


def test_complete_sample():
    frame = load_panel().query("year == 2023").copy()
    with pytest.raises(ValueError):
        sample(pd.concat([frame, frame]))
    frame.loc[frame.index[0], "income_real"] = 0
    with pytest.raises(ValueError):
        sample(frame)


def test_factor_solution(result):
    data, _ = sample(load_panel())
    load = result["loadings"]
    reduced = data.corr().to_numpy(copy=True)
    np.fill_diagonal(reduced, load.initial)
    assert np.allclose(load.F1**2 + load.F2**2, load.communality)
    assert np.allclose(np.linalg.eigvalsh(reduced)[::-1], result["spectrum"].eigenvalue)
    assert result["scores"].shape == (82, 2)


def test_out_of_sample(result):
    classification = result["classification"]
    assert classification.index.is_unique and len(classification) == 82
    assert result["confusion"].shape == (8, 8)
    assert np.trace(result["confusion"]) == (classification.district == classification.predicted).sum() == 40
    assert result["metrics"].balanced.item() == pytest.approx(.417884, abs=1e-5)


def test_canonical_and_manova(result):
    data, groups = sample(load_panel())
    centered = data - data.mean()
    expected = np.cos(subspace_angles(centered[FACTORS], centered[TARGETS]))[::-1]
    assert np.allclose(expected, result["metrics"][["rho1", "rho2", "rho3"]].iloc[0])
    y = centered[TARGETS].to_numpy()
    fitted = centered[TARGETS].groupby(groups).transform("mean").to_numpy()
    pillai = np.trace(np.linalg.solve(y.T @ y, fitted.T @ fitted))
    assert pillai == pytest.approx(result["manova"].loc["Pillai's trace", "Value"])


def test_distances_and_publication(result):
    data, _ = sample(load_panel())
    distances = squareform(pdist((data - data.mean()) / data.std()))
    np.fill_diagonal(distances, np.inf)
    assert (data.index[distances.argmin(1)] == result["mds"].nearest).all()
    assert result["metrics"].distance_error.item() < .2
    folder = ROOT / "results" / "multivariate"
    for name in result:
        assert len(pd.read_csv(folder / f"{name}.csv")) == len(result[name])
    for name in ["README.md", "map.png", "loadings.png", "validation.png"]:
        assert (folder / name).stat().st_size > 1000


def test_interactive_map():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    app.radio(key="map_mode").set_value("Сходство регионов").run()
    app.selectbox(key="focus").select("Пермский край").run()
    assert not app.exception and not app.error
    assert any("Приморский край" in text.value for text in app.markdown)
    assert len(app.get("plotly_chart")) == 4


def test_reorthogonalization():
    from regions.validation import gram_schmidt

    x = np.array([[1., 1., 1.], [1e-8, 0., 0.], [0., 1e-8, 0.], [0., 0., 1e-8]])
    q, r = gram_schmidt(x)
    assert np.allclose(q.T @ q, np.eye(3), atol=1e-14)
    assert np.allclose(q @ r, x, atol=1e-14)
    assert np.allclose(r, np.triu(r))
    with pytest.raises(ValueError):
        gram_schmidt(np.ones((5, 2)))


def test_rotations_and_diagnostics(result):
    d = result["diagnostics"].iloc[0]
    assert d.kmo == pytest.approx(.69754, abs=1e-5)
    assert d.df == 45 and d.bartlett_p < .001
    assert result["parallel"].keep.sum() == 3
    assert result["parallel_loadings"].shape == (10, 3)
    assert d.qr_difference < 1e-12
    a = result["loadings"][["F1", "F2"]].to_numpy()
    rotated = result["varimax"].to_numpy()
    assert np.allclose(a @ a.T, rotated @ rotated.T)
    assert np.allclose(result["scores"].to_numpy() @ a.T, result["rotated_scores"].to_numpy() @ rotated.T)
    assert len(result["shepard"]) == 3321 and .94 < d.spearman < .96


def test_comparisons(result):
    pairs = result["contrasts"]
    assert len(pairs) == 84 and not pairs.duplicated(["left", "right", "target"]).any()
    assert (pairs.holm >= pairs.p).all() and (pairs.holm < .05).sum() == 14
    assert result["normality"]["kurtosis"].dropna().map(np.isscalar).all()
    assert pd.isna(result["normality"].loc["Уральский", "skew"])
    pred = result["cv_predictions"]
    for name in ["LDA", "QDA"]:
        assert (pred[name] == pred.district).sum() == result["cv"].loc[name, "correct"]
    assert result["cv"].correct.tolist() == [40, 38]


def test_explorer():
    from regions.explorer import MODES

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    for mode, control, value in zip(MODES, ["factor_choice", "classifier", "canonical_pair", "response",
                                            "shepard_region"],
                                    ["Параллельный анализ", "QDA", "C3", "housing", "Пермский край"], strict=True):
        app.radio(key="map_mode").set_value(mode).run()
        assert not app.exception and not app.error
        app.selectbox(key=control).select(value).run()
        assert not app.exception and len(app.get("plotly_chart")) == 4
    assert any("Показано пар — 81." in item.value for item in app.caption)
