"""Regression checks for the published edition, independent of dashboard availability."""

from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_research_snapshot():
    tables = RESULTS / "tables"
    assert len(list(tables.glob("*.csv"))) == 29
    models = pd.read_csv(tables / "model_summary.csv").set_index(["target", "spec"])
    assert models.index.is_unique and len(models) == 12
    assert models.loc[("poverty", "fe_controls"), "n"] == 1924
    elasticity = pd.read_csv(tables / "poverty_elasticity.csv").iloc[0]
    assert elasticity.coef == pytest.approx(-1.17838, abs=1e-5)
    assert elasticity.ci_low < elasticity.coef < elasticity.ci_high < 0
    beta = pd.read_csv(tables / "beta_convergence.csv").set_index("indicator")
    assert beta.loc["income_real", "speed_pct"] == pytest.approx(2.86021, abs=1e-5)
    assert beta.loc["gdp_real", "p"] > 0.05


def test_report_figures():
    report = (RESULTS / "REPORT.md").read_text(encoding="utf-8")
    figures = list((RESULTS / "figures").glob("*.png"))
    assert len(figures) == 15
    for path in figures:
        assert f"figures/{path.name}" in report
        with Image.open(path) as image:
            image.verify()
