"""Проверки опубликованных данных и интерфейса без доступа к сети."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from regions import dataset
from regions.analysis import beta_convergence


@pytest.mark.parametrize("column,value", [
    ("income", 0), ("price_index", -1), ("gdp_real", 1),
    ("urban", 101), ("housing", float("inf")), ("district", None),
])
def test_bad_value(column, value):
    panel = dataset.load_panel()
    panel.loc[0, column] = value
    with pytest.raises(ValueError, match=column + "|округов"):
        dataset.validate_panel(panel, dataset.load_russia())


def test_snapshot():
    panel, country = dataset.load_panel(), dataset.load_russia()
    dataset.validate_panel(panel, country)
    with pytest.raises(ValueError, match="ключ"):
        dataset.validate_panel(pd.concat([panel, panel.iloc[:1]]), country)
    with pytest.raises(ValueError, match="состав"):
        dataset.validate_panel(panel.iloc[1:], country)
    with pytest.raises(ValueError, match="столбцов"):
        dataset.validate_panel(panel, country.drop(columns="income"))
    with pytest.raises(ValueError, match="год"):
        beta_convergence(panel, 2023, 2023)


def test_dashboard():
    app = AppTest.from_file(str(dataset.PANEL_PATH.parents[2] / "app.py"), default_timeout=90).run()
    assert not app.exception and not app.error
    assert len(app.tabs) == 4
    app.selectbox(key="region_key").select("housing")
    app.slider(key="rating_year").set_value(2000)
    app.selectbox[2].select("income_real").run()
    assert not app.exception and app.info
    assert len(app.get("plotly_chart")) == 4


def test_missing_country(monkeypatch, tmp_path):
    monkeypatch.setattr(dataset, "RUSSIA_PATH", tmp_path / "missing.csv")
    app = AppTest.from_file(str(dataset.PANEL_PATH.parents[2] / "app.py"), default_timeout=60).run()
    assert not app.exception and "python -m regions" in app.error[0].value
    assert not dataset.RUSSIA_PATH.exists()

def test_dashboard_filters():
    app = AppTest.from_file(str(dataset.PANEL_PATH.parents[2] / "app.py"), default_timeout=90).run()
    app.slider(key="period").set_range(2010, 2010)
    district = dataset.load_panel().district.iloc[0]
    app.multiselect(key="districts").select(district)
    app.radio(key="rank_view").set_value("10 наименьших значений").run()
    assert not app.exception and not app.error
    assert any("2010" in item.value for item in app.subheader)
    assert len(app.get("download_button")) == 3
    assert any("Показано регионов — 10." in item.value for item in app.caption)
    count = dataset.load_panel().query("year == 2023 and district == @district").shape[0]
    assert any(f"В выборке {count} регионов" in item.value for item in app.caption)
    app.multiselect[0].set_value([]).run()
    assert not app.exception and len(app.get("download_button")) == 2
