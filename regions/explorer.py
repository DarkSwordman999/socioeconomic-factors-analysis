"""Интерактивная диагностика среза. Вычисляется только при выборе метода."""

import pandas as pd
import plotly.express as px
import streamlit as st

from regions.indicators import LABELS, TARGETS

MODES = ["Факторы", "Классификация", "Канонические связи", "MANOVA", "Диаграмма Шепарда"]


@st.cache_data(max_entries=2, show_spinner="Выполняются повторные расчёты и проверка моделей…")
def calculate(panel):
    from regions.multivariate import analyse

    return analyse(panel)


def explore(mode, panel, download):
    t = calculate(panel)
    d = t["diagnostics"].iloc[0]
    if mode == "Факторы":
        options = {"Без вращения": "loadings", "Varimax": "varimax", "Три фактора": "parallel_loadings",
                   "Параллельный анализ": "parallel"}
        choice = st.selectbox("Решение", list(options), index=1, key="factor_choice")
        data = t[options[choice]]
        st.caption(f"KMO {d.kmo:.3f} · Бартлетт χ²({int(d.df)}) = {d.bartlett:.1f} · p = {d.bartlett_p:.2g}")
        if choice == "Параллельный анализ":
            chart = data.rename(columns={"observed": "Наблюдения", "p95": "Порог 95 %"})
            fig = px.line(chart, y=["Наблюдения", "Порог 95 %"], markers=True,
                          labels={"rank": "Номер", "value": "Собственное значение", "variable": ""})
            fig.add_hline(y=1, line_dash="dot")
        else:
            fig = px.imshow(data.filter(regex="^F").rename(index=LABELS), text_auto=".2f", aspect="auto",
                            color_continuous_scale="RdBu", zmin=-1, zmax=1)
        st.caption("Порог 1 выделяет два фактора. Перестановочный порог допускает третий.")
    elif mode == "Классификация":
        choice = st.selectbox("Дискриминантная модель", ["LDA", "QDA"], key="classifier")
        pred = t["cv_predictions"]
        scores = t["cv"].loc[choice]
        st.caption(f"Верно {int(scores.correct)} из {len(pred)} · Точность {scores.accuracy:.1%} · "
                   f"Средняя полнота {scores.balanced:.1%}. Каждый регион проверен вне обучающей выборки.")
        data = pd.crosstab(pred.district, pred[choice]).reindex(columns=sorted(pred.district.unique()), fill_value=0)
        fig = px.imshow(data, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                        labels={"x": "Прогноз", "y": "Фактический округ", "color": "Регионов"})
        fig.update_xaxes(side="bottom")
    elif mode == "Канонические связи":
        key = st.selectbox("Каноническая пара", ["C1", "C2", "C3"], key="canonical_pair")
        rho = t["metrics"].iloc[0]["rho" + key[-1]]
        st.caption(f"Корреляция пары {rho:.3f}. Нагрузки показывают связь признака с переменной своего блока.")
        data = t["canonical"][[key]].rename(index=LABELS)
        fig = px.bar(data, x=key, y=data.index, orientation="h", range_x=[-1, 1],
                     labels={key: "Структурная нагрузка", "index": ""}, text_auto=".2f")
        st.caption(f"Грам — Шмидт и стандартное QR-разложение · максимальное расхождение {d.qr_difference:.2g}.")
        with st.expander("Ортогонализация по шагам"):
            st.dataframe(t["basis"].rename(columns={"block": "Блок", "variable": "Признак",
                         "residual_norm": "Норма остатка", "orth_error": "Ошибка ортогональности",
                         "relative_error": "Ошибка восстановления"}), hide_index=True)
    elif mode == "MANOVA":
        key = st.selectbox("Социальный показатель", TARGETS, format_func=LABELS.get, key="response")
        st.caption(f"След Пиллая {t['manova'].loc["Pillai's trace", 'Value']:.3f}. "
                   f"Тест Бокса p = {d.box_p:.2g}. Ковариации неодинаковы.")
        data = t["contrasts"].loc[t["contrasts"].target == key].copy()
        data["Пара"] = data.left + " − " + data.right
        data["После поправки Холма"] = data.holm.lt(.05).map({True: "p < 0,05", False: "p ≥ 0,05"})
        fig = px.scatter(data, x="delta", y="Пара", color="После поправки Холма",
                         error_x=data.high - data.delta, error_x_minus=data.delta - data.low,
                         hover_data={"holm": ":.4g"}, labels={"delta": "Разность средних", "Пара": ""})
        fig.add_vline(x=0, line_dash="dot")
        st.caption("Интервалы 95 % показаны без поправки. Цвет учитывает все 84 сравнения.")
    else:
        data = t["shepard"]
        focus = st.selectbox("Пары с участием региона", ["Все регионы", *sorted(panel.region.unique())],
                             key="shepard_region")
        if focus != "Все регионы":
            data = data.loc[(data["first"] == focus) | (data.second == focus)]
        fig = px.scatter(data, x="original", y="projected", hover_data=["first", "second"],
                         opacity=.45, labels={"original": "Исходное расстояние", "projected": "На карте",
                                              "first": "Регион 1", "second": "Регион 2"})
        end = data[["original", "projected"]].max().max()
        fig.add_shape(type="line", x0=0, y0=0, x1=end, y1=end, line_dash="dash")
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        st.caption(f"Показано пар — {len(data)}. Общая корреляция Спирмена {d.spearman:.3f}. "
                   "Ниже диагонали расстояния на карте уменьшены.")
    fig.update_layout(height=850 if mode == "MANOVA" else 560)
    st.plotly_chart(fig, width="stretch")
    download(data.reset_index(drop=mode in ["MANOVA", "Диаграмма Шепарда"]), "analysis_" + str(MODES.index(mode)))
