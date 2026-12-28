"""Интерактивная панель: streamlit run app.py"""

from io import BytesIO

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from regions.explorer import MODES, explore
from regions.clusters import cluster_regions
from regions.dataset import LAST_YEAR, PANEL_PATH, RUSSIA_PATH, validate_panel
from regions.indicators import LABELS, UNITS

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SHOWN = ["income_real", "gdp_real", "invest_real", "poverty", "life_exp", "housing",
         "infant_mort", "unemployment", "doctors", "urban", "elderly", "students"]
MONEY = {"income_real", "gdp_real", "invest_real"}

st.set_page_config(page_title="Регионы России", layout="wide")


@st.cache_data(max_entries=2)
def load(regional: bytes, national: bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel, country = pd.read_csv(BytesIO(regional)), pd.read_csv(BytesIO(national))
    validate_panel(panel, country)
    return panel, country


@st.cache_data
def clusters(panel: pd.DataFrame) -> pd.DataFrame:
    return cluster_regions(panel, LAST_YEAR)[0]


@st.cache_data(max_entries=2)
def similarity(panel):
    from regions.multivariate import sample, scaling

    data, districts = sample(panel)
    points, error = scaling((data - data.mean()) / data.std())
    return points.assign(district=districts).reset_index(), error


def title(key: str) -> str:
    return f"{LABELS[key]}, {UNITS[key]}"


def download(frame: pd.DataFrame, name: str) -> None:
    labels = {"region": "Регион", "district": "Федеральный округ", "year": "Год",
              **{key: title(key) for key in SHOWN}}
    content = frame.rename(columns=labels).to_csv(index=False, sep=";", decimal=",")
    st.download_button("Скачать данные CSV", content.encode("utf-8-sig"), name + ".csv",
                       mime="text/csv", key=name, on_click="ignore")


try:
    panel, russia = load(PANEL_PATH.read_bytes(), RUSSIA_PATH.read_bytes())
except (OSError, ValueError, pd.errors.ParserError) as error:
    st.error(f"Данные недоступны. Выполните python -m regions и обновите страницу. {error}")
    st.stop()
regions = sorted(panel["region"].unique())

st.title("Социально-экономические показатели регионов России")
st.caption("Данные: Росстат, приложение к сборнику «Регионы России. Социально-экономические показатели», 2025. "
           "Денежные показатели — в ценах 2023 г. с поправкой на уровень цен региона.")

tab_region, tab_compare, tab_rating, tab_types = st.tabs(["Регион", "Связь показателей", "Рейтинг", "Типология"])

with tab_region:
    left, right = st.columns([1, 3])
    chosen = left.multiselect("Регионы", regions, default=[r for r in ("г. Москва", "Республика Тыва") if r in regions], max_selections=6)
    key = left.selectbox("Показатель", SHOWN, format_func=LABELS.get, key="region_key")
    start, end = left.slider("Период", int(panel.year.min()), LAST_YEAR,
                             (int(panel.year.min()), LAST_YEAR), key="period")
    window = panel[panel.year.between(start, end)]
    country = russia[russia.year.between(start, end)]
    median = window.groupby("year")[key].median()
    if key in MONEY:
        left.caption("Логарифмическая шкала. Равные расстояния означают одинаковый относительный рост.")
    if start == end:
        left.info("Выбран один год. Расширьте период для сравнения динамики.")

    fig = go.Figure()
    fig.add_scatter(x=median.index, y=median, name="Медианный регион", line=dict(color="#898781", width=2, dash="dot"))
    fig.add_scatter(x=country["year"], y=country[key], name="Россия в целом", line=dict(color="#8b5cc7", width=2))
    for region, color in zip(chosen, SERIES):
        data = window[window["region"] == region]
        fig.add_scatter(x=data["year"], y=data[key], name=region, line=dict(color=color, width=2))
    fig.update_layout(title=title(key), yaxis_type="log" if key in MONEY else "linear",
                      hovermode="x unified", legend=dict(orientation="h", y=-0.15), height=480)
    if start == end:
        fig.update_traces(mode="markers", marker_size=10)
    fig.update_xaxes(tickformat="d", dtick=max(1, (end - start) // 8))
    right.plotly_chart(fig, width="stretch")

    if chosen:
        latest = window[window.year == end].set_index("region").reindex(chosen)
        st.subheader(f"Показатели за {end} год")
        if latest[key].isna().any():
            st.caption("Пустая ячейка означает, что для региона нет значения за выбранный год.")
        table = latest[SHOWN].T
        table.index = [title(k) for k in table.index]
        st.dataframe(table.round(1), width="stretch")
        download(window.loc[window.region.isin(chosen), ["region", "year", *SHOWN]], "regional_series")

with tab_compare:
    c1, c2, c3 = st.columns(3)
    x = c1.selectbox("По горизонтали", SHOWN, index=0, format_func=LABELS.get)
    y = c2.selectbox("По вертикали", SHOWN, index=3, format_func=LABELS.get)
    year = c3.slider("Год", int(panel["year"].min()), int(panel["year"].max()), LAST_YEAR)
    districts = st.multiselect("Федеральные округа", sorted(panel.district.unique()),
                               placeholder="Все округа", key="districts")
    sample = panel[panel.year == year]
    if districts:
        sample = sample[sample.district.isin(districts)]
    data = sample.dropna(subset=[x, y])
    fig = px.scatter(data, x=x, y=y, color="district", hover_name="region", log_x=x in MONEY, log_y=y in MONEY,
                     color_discrete_sequence=SERIES, labels={x: title(x), y: title(y), "district": "Федеральный округ"})
    fig.update_traces(marker=dict(size=10, line=dict(width=1, color="white")))
    fig.update_layout(height=540, legend=dict(orientation="h", y=-0.26))
    st.plotly_chart(fig, width="stretch")
    if x == y:
        st.info("Для оценки связи выберите два разных показателя.")
    elif min(data[x].nunique(), data[y].nunique()) < 2:
        st.info("Недостаточно данных для оценки корреляции.")
    else:
        rho = data[x].corr(data[y], method="spearman")
        st.caption(f"Корреляция Спирмена {rho:.2f} · {len(data)} регионов. Связь не доказывает причинность.")

    st.caption(f"В выборке {len(sample)} регионов. Пропущено из-за отсутствия данных — {len(sample) - len(data)}.")
    download(data[["region", "district", "year", *dict.fromkeys([x, y])]], "comparison")

with tab_rating:
    c1, c2 = st.columns(2)
    key = c1.selectbox("Показатель", SHOWN, format_func=LABELS.get, key="rating_key")
    year = c2.slider("Год", int(panel["year"].min()), int(panel["year"].max()), LAST_YEAR, key="rating_year")
    view = st.radio("Показать", ["Все регионы", "10 наибольших значений", "10 наименьших значений"],
                    horizontal=True, key="rank_view")
    data = panel[panel.year == year].dropna(subset=[key]).sort_values([key, "region"])
    if view == "10 наибольших значений":
        data = data.tail(10)
    elif view == "10 наименьших значений":
        data = data.head(10)
    st.caption(f"Показано регионов — {len(data)}. Большее значение не всегда означает более высокое качество жизни.")
    fig = px.bar(data, x=key, y="region", orientation="h", color_discrete_sequence=SERIES,
                 labels={key: title(key), "region": ""})
    fig.update_layout(height=max(420, 24 * len(data) + 100), margin=dict(l=10, r=10, t=30, b=10))
    fig.update_yaxes(automargin=True)
    download(data[["region", "year", key]].iloc[::-1], "ranking")
    st.plotly_chart(fig, width="stretch")

with tab_types:
    mode = st.radio("Представление", ["Кластеры", "Сходство регионов", *MODES], horizontal=True, key="map_mode")
    if mode in MODES:
        explore(mode, panel, download)
    elif mode == "Сходство регионов":
        points, error = similarity(panel)
        focus = st.selectbox("Регион для сравнения", points.region.tolist(), key="focus")
        row = points.loc[points.region == focus].iloc[0]
        st.write(f"Ближайший регион по десяти показателям — **{row.nearest}**. "
                 f"Расстояние в стандартизированных координатах — {row.distance:.2f}.")
        fig = px.scatter(points, x="x", y="y", color="district", hover_name="region",
                         color_discrete_sequence=SERIES, labels={"district": "Округ", "x": "Ось 1", "y": "Ось 2"})
        fig.update_traces(marker_size=10)
        pair = points[points.region.isin([focus, row.nearest])]
        fig.add_scatter(x=pair.x, y=pair.y, mode="lines+markers", name="Выбранная пара",
                        marker={"size": 17, "symbol": "circle-open", "color": "#db553a"},
                        line={"dash": "dot", "color": "#db553a"}, hoverinfo="skip")
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        fig.update_layout(height=600, title=f"Многомерное шкалирование · {LAST_YEAR}")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Относительная ошибка расстояний на плоскости — {error:.1%}. "
                   "Сосед определяется до проекции. Близость означает сходство показателей, не географию.")
        download(points.rename(columns={"nearest": "Ближайший регион", "distance": "Расстояние"}), "mds")
    else:
        st.caption("Близкие точки соответствуют похожим профилям по первым двум главным компонентам. "
                   "Номер кластера не является оценкой качества жизни.")
        groups = clusters(panel)
        groups["Кластер"] = "Кластер " + groups["cluster"].astype(str)
        fig = px.scatter(groups, x="pc1", y="pc2", color="Кластер", hover_name="region",
                         color_discrete_sequence=SERIES,
                         labels={"pc1": "Первая главная компонента", "pc2": "Вторая главная компонента"})
        fig.update_traces(marker=dict(size=10, line=dict(width=1, color="white")))
        fig.update_layout(height=520, title=f"Три типа регионов по профилю {LAST_YEAR} г.")
        st.plotly_chart(fig, width="stretch")
        for cluster, group in groups.groupby("cluster"):
            with st.expander(f"Кластер {cluster} — {len(group)} регионов"):
                st.write(", ".join(group["region"]))
