"""Сборка панели «регион × год» и пересчёт денежных показателей в реальные."""

from pathlib import Path

import numpy as np
import pandas as pd

from regions.indicators import INDICATORS, MONEY
from regions.loader import RAW_DIR, read_indicator

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
PANEL_PATH = PROCESSED_DIR / "panel.csv"
RUSSIA_PATH = PROCESSED_DIR / "russia.csv"

FIRST_YEAR, LAST_YEAR = 2000, 2023
BASE_YEAR = 2023


def build_panel(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Собирает панель по регионам и ряд по России в целом.

    Денежные показатели делятся на индекс цен региона: стоимость фиксированного
    набора товаров и услуг в регионе в данном году, отнесённая к его стоимости
    в среднем по России в базовом году. Так убираются и инфляция, и разница
    в уровне цен между регионами.
    """
    tables = {ind.key: read_indicator(ind, raw_dir) for ind in INDICATORS}

    def wide(kind: str) -> pd.DataFrame:
        parts = [
            t[t["kind"] == kind].set_index(["name", "year"])["value"].rename(key)
            for key, t in tables.items()
        ]
        frame = pd.concat(parts, axis=1).reset_index()
        return frame[frame["year"].between(FIRST_YEAR, LAST_YEAR)].copy()

    regions, russia = wide("region"), wide("country")

    base_cost = russia.loc[russia["year"] == BASE_YEAR, "basket"].iloc[0]
    for frame in (regions, russia):
        frame["price_index"] = frame["basket"] / base_cost
        for key in MONEY:
            frame[f"{key}_real"] = frame[key] / frame["price_index"]

    income = tables["income"]
    districts = income[income["kind"] == "region"].drop_duplicates("name").set_index("name")["district"]
    regions.insert(1, "district", regions["name"].map(districts).str.replace(" федеральный округ", ""))

    regions = regions.rename(columns={"name": "region"}).sort_values(["region", "year"]).reset_index(drop=True)
    russia = russia.drop(columns="name").sort_values("year").reset_index(drop=True)
    validate_panel(regions, russia)
    return regions, russia


def save_panel(regions: pd.DataFrame, russia: pd.DataFrame) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    regions.round(4).to_csv(PANEL_PATH, index=False)
    russia.round(4).to_csv(RUSSIA_PATH, index=False)


def load_panel() -> pd.DataFrame:
    return pd.read_csv(PANEL_PATH)


def load_russia() -> pd.DataFrame:
    return pd.read_csv(RUSSIA_PATH)


def validate_panel(panel: pd.DataFrame, country: pd.DataFrame) -> None:
    """Контракт выпуска Росстата 2025. Допускаются пропуски отдельных наблюдений."""
    years = set(range(FIRST_YEAR, LAST_YEAR + 1))
    metrics = [ind.key for ind in INDICATORS] + ["price_index"] + [f"{k}_real" for k in MONEY]
    for frame, keys in [(panel, ["region", "year"]), (country, ["year"])]:
        missing = set(keys + metrics).difference(frame.columns)
        if missing:
            raise ValueError(f"Нет столбцов: {sorted(missing)}")
        if frame[keys].isna().any().any() or frame.duplicated(keys).any():
            raise ValueError(f"Пустой или повторный ключ: {keys}")
        if set(frame.year) != years:
            raise ValueError("Нарушен диапазон лет")
        for key in metrics:
            values = frame[key].dropna()
            if values.empty or not pd.api.types.is_numeric_dtype(values) or not np.isfinite(values).all():
                raise ValueError(f"Некорректные данные: {key}")
            if key in MONEY + ["price_index", "basket", "poverty"] and (values <= 0).any():
                raise ValueError(f"Неположительные значения: {key}")
            if key in ("poverty", "urban", "elderly", "unemployment") and not values.between(0, 100).all():
                raise ValueError(f"Процент за пределами шкалы: {key}")
    if "district" not in panel or panel.district.isna().any() or panel.district.nunique() != 8:
        raise ValueError("Нарушен состав округов")
    if panel.region.nunique() != 82 or any(n != (80 if y < 2014 else 82)
                                           for y, n in panel.groupby("year").size().items()):
        raise ValueError("Нарушен состав регионов")
    base = country.loc[country.year == BASE_YEAR, "basket"].item()
    if pd.isna(base):
        raise ValueError("Нет стоимости базовой корзины")
    for frame in (panel, country):
        index = frame.basket / base
        for key, expected in [("price_index", index)] + [(f"{k}_real", frame[k] / index) for k in MONEY]:
            # Оба денежных столбца округлены до 4 знаков. Ошибка исходной суммы
            # при пересчёте в постоянные цены также делится на индекс.
            tolerance = 0.000051 if key == "price_index" else 0.000051 * (1 + 1 / index)
            if not frame[key].isna().equals(expected.isna()) or ((frame[key] - expected).abs() > tolerance).any():
                raise ValueError(f"Ошибка пересчёта цен: {key}")
