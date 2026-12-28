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
    for name in ["README.md", "map.png", "loadings.png"]:
        assert (folder / name).stat().st_size > 1000


def test_interactive_map():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    app.radio(key="map_mode").set_value("Сходство регионов").run()
    app.selectbox(key="focus").select("Пермский край").run()
    assert not app.exception and not app.error
    assert any("Приморский край" in text.value for text in app.markdown)
    assert len(app.get("plotly_chart")) == 4
