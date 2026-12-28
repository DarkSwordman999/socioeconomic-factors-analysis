"""Публикация дополнительного исследования. python -m regions.multivariate_report"""

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from regions.dataset import LAST_YEAR, load_panel
from regions.multivariate import analyse
from regions.plots import SERIES, SHORT

OUTPUT = Path(__file__).resolve().parents[1] / "results" / "multivariate"


def figures(t, folder):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    for ax, table, title in zip(axes, ["loadings", "canonical"],
                                ["Факторные нагрузки", "Канонические нагрузки"]):
        frame = t[table].filter(regex=r"^[FC]\d+$")
        ax.imshow(frame, vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
        ax.set_xticks(range(frame.shape[1]), frame.columns)
        ax.set_yticks(range(len(frame)), [SHORT[c] for c in frame.index])
        ax.set_title(title, loc="left", pad=14)
        ax.grid(False)
        for (i, j), val in np.ndenumerate(frame.to_numpy()):
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center",
                    color="white" if abs(val) > .58 else "#172434")
    fig.savefig(folder / "loadings.png", dpi=150)
    plt.close(fig)

    points = t["mds"]
    fig, ax = plt.subplots(figsize=(12, 8), layout="constrained")
    legend = []
    for (name, group), color in zip(points.groupby("district"), SERIES):
        ax.scatter(group.x, group.y, s=76, color=color, edgecolors="white", linewidths=.9, zorder=3)
        legend.append(Line2D([], [], marker="o", linestyle="", color=color, label=name))
    ax.legend(handles=legend, loc="center left", bbox_to_anchor=(1, .5), frameon=False, title="Федеральный округ")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"Сходство региональных профилей  ·  {LAST_YEAR}", loc="left", pad=18)
    ax.margins(.18)
    ax.set(xlabel="Координата 1", ylabel="Координата 2")
    ax.grid(color="#e0e5eb", linewidth=.7)
    for name in {points.x.idxmin(), points.x.idxmax(), points.y.idxmin(), points.y.idxmax()}:
        row = points.loc[name]
        ax.annotate(name, (row.x, row.y), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=9, bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
    fig.savefig(folder / "map.png", dpi=150)
    plt.close(fig)


def describe(t):
    m = t["metrics"].iloc[0]
    c, g, points = t["classification"], t["districts"], t["mds"]
    correct = int((c.district == c.predicted).sum())
    pillai = t["manova"].loc["Pillai's trace"]
    nearest = points.distance.idxmin()
    districts = "\n".join(
        f"| {name} | {int(row.n)} | {row.poverty:.2f} | {row.life_exp:.2f} | {row.housing:.2f} |"
        for name, row in g.iterrows())
    return f"""# Что объединяет регионы России

[Основное исследование](../REPORT.md) · [Методика и воспроизведение](../../docs/MULTIVARIATE.md)

В {LAST_YEAR} году для {len(c)} регионов доступны все десять показателей. Сравниваем регионы
с одинаковым весом. Этот срез описывает различия между ними. Динамика внутри одного
региона исследуется отдельно в панельных моделях.

## 1. Какие показатели меняются вместе

Порог 1 для собственных значений редуцированной матрицы оставляет {int(t['spectrum'].retained.sum())} фактора.
Первый противопоставляет высокие ВРП и доходы высокой бедности и безработице.
Во втором выделяются доля пожилых и площадь жилья на человека. Общность
продолжительности жизни составляет {t['loadings'].loc['life_exp', 'communality']:.3f}.
Эти факторы слабо описывают её межрегиональные различия.

![Нагрузки факторов и канонических переменных](loadings.png)

Синий цвет обозначает положительные нагрузки, красный — отрицательные. У двух панелей разные оси.
[Нагрузки](loadings.csv) · [Спектр](spectrum.csv) · [Оценки регионов](scores.csv)

## 2. Можно ли узнать округ по профилю региона

Линейный дискриминантный анализ определил округ верно для **{correct} из {len(c)}** регионов
({correct / len(c):.1%}). Каждый регион классифицирован моделью, которая его не видела.
Если всегда выбирать самый многочисленный округ, верных ответов будет {int(g.n.max())} из {len(c)}.
Средняя полнота по округам составляет {m.balanced:.1%} против {1 / len(g):.1%} у постоянного правила.
Для Центрального округа правильно распознаны {t['confusion'].loc['Центральный', 'Центральный']} из {int(g.loc['Центральный','n'])} регионов,
для Уральского — {t['confusion'].loc['Уральский','Уральский']} из {int(g.loc['Уральский','n'])}. В малых группах каждая ошибка заметно меняет результат.

[Прогнозы для каждого региона](classification.csv) · [Матрица ошибок, строки — фактические округа](confusion.csv)

## 3. Как связаны экономика и социальные условия

Канонические корреляции двух блоков равны **{m.rho1:.3f}**, {m.rho2:.3f} и {m.rho3:.3f}.
В первой паре наиболее выражены доходы ({t['canonical'].loc['income_real', 'C1']:.3f})
и бедность ({t['canonical'].loc['poverty', 'C1']:.3f}). Это корреляции признаков со своей
канонической переменной. Перестановочная проверка первой пары даёт p = {m.permutation_p:.4f}.
Вторая и третья пары приведены для описания. [Структурные нагрузки](canonical.csv)

## 4. Различаются ли округа сразу по трём показателям

MANOVA проверяет равенство векторов средних бедности, продолжительности жизни и площади жилья.
След Пиллая равен {pillai['Value']:.3f}, F({pillai['Num DF']:.0f}, {pillai['Den DF']:.0f}) = {pillai['F Value']:.2f},
p = {pillai['Pr > F']:.3g}. На уровне 5 % гипотеза равенства всех векторов отвергается.
Из общего теста нельзя заключить, что различается каждая пара округов.

| Округ | Регионов | Бедность, % | Жизнь, лет | Жильё, м²/чел. |
|---|---:|---:|---:|---:|
{districts}

Это средние региональных значений без взвешивания по населению. Малые группы, различия
ковариаций и пространственная зависимость ограничивают точность статистического вывода.
[Четыре критерия MANOVA](manova.csv) · [Средние округов](districts.csv)

## 5. Какие регионы похожи

![Метрическое многомерное шкалирование](map.png)

Ближайшая пара в исходном пространстве — **{nearest}** и **{points.loc[nearest, 'nearest']}**.
Относительная ошибка воспроизведения расстояний в двух измерениях составляет {m.distance_error:.1%}.
Положение точек отражает сходство показателей. Направления осей произвольны.
Ближайший сосед на плоскости может отличаться от ближайшего в десяти измерениях.

[Координаты и ближайшие соседи](mds.csv) · [Сводные метрики](metrics.csv)
"""


def publish(panel, folder=OUTPUT):
    folder.mkdir(parents=True, exist_ok=True)
    tables = analyse(panel.round(4))
    for name, frame in tables.items():
        frame.to_csv(folder / f"{name}.csv", index=name not in {"metrics", "spectrum"},
                     index_label=frame.index.name or "indicator", float_format="%.12g")
    figures(tables, folder)
    (folder / "README.md").write_text(describe(tables), encoding="utf-8")


if __name__ == "__main__":
    publish(load_panel())
