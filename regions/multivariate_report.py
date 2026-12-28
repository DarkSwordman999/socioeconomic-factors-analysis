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


    distances = t["shepard"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")
    ref = t["parallel"]
    left.plot(ref.index, ref.observed, "o-", color="#176588", label="Данные регионов")
    left.plot(ref.index, ref.p95, "o--", color="#bf5128", label="95-й процентиль перестановок")
    left.axhline(1, color="#637184", ls=":", label="Исходный порог")
    left.set(xticks=ref.index, xlabel="Номер фактора", ylabel="Собственное значение")
    left.set_title("Сколько факторов сохранить", pad=15)
    left.legend()
    right.scatter(distances.original, distances.projected, s=8, alpha=.24, color="#09658a", linewidths=0)
    end = max(distances.original.max(), distances.projected.max())
    right.plot([0, end], [0, end], "--", color="#bf5128", label="Точное совпадение")
    right.set(xlabel="Расстояние по десяти признакам", ylabel="Расстояние на карте", aspect="equal")
    right.set_title("Диаграмма Шепарда", pad=15)
    right.legend()
    fig.savefig(folder / "validation.png", dpi=150)
    plt.close(fig)


def describe(t):
    d = t["diagnostics"].iloc[0]
    m = t["metrics"].iloc[0]
    c, g, points = t["classification"], t["districts"], t["mds"]
    correct = int((c.district == c.predicted).sum())
    pillai = t["manova"].loc["Pillai's trace"]
    nearest = points.distance.idxmin()
    comparison = t["contrasts"].query(
        "left == 'Дальневосточный' and right == 'Северо-Кавказский' and target == 'life_exp'"
    ).iloc[0]
    third = t["parallel_loadings"].get("F3")
    extra = (f"Наибольшая по модулю нагрузка третьего фактора относится к показателю "
             f"«{SHORT[third.abs().idxmax()]}» ({third.loc[third.abs().idxmax()]:.3f})."
             if third is not None else "Третий фактор не выделен.")
    districts = "\n".join(
        f"| {name} | {int(row.n)} | {row.poverty:.2f} | {row.life_exp:.2f} | {row.housing:.2f} |"
        for name, row in g.iterrows())
    return f"""# Что объединяет регионы России

[Основное исследование](../REPORT.md) · [Методика и воспроизведение](../../docs/MULTIVARIATE.md)

## Аннотация

**Цель исследования** — выяснить, какие характеристики регионов меняются совместно,
насколько различимы федеральные округа и как точно плоская карта передаёт сходство регионов.
Источник — [Росстат, сборник «Регионы России»](../../data/SOURCES.md).
Первая каноническая корреляция составляет {m.rho1:.3f}. Обе модели классификации распознают
меньше половины регионов. При интерпретации различий между округами особенно важна
неоднородность внутригрупповых ковариаций.

*Ключевые слова* — региональная экономика, факторные нагрузки, дискриминантный анализ,
канонические корреляции, MANOVA, многомерное шкалирование.

## Данные и дизайн исследования

В {LAST_YEAR} году для {len(c)} регионов доступны все десять показателей. Сравниваем регионы
с одинаковым весом. Этот срез описывает различия между ними. Динамика внутри одного
региона исследуется отдельно в панельных моделях.

## 1. Какие показатели меняются вместе

Индекс KMO равен {d.kmo:.3f}. Критерий сферичности Бартлетта даёт χ²({int(d.df)}) = {d.bartlett:.2f},
p = {d.bartlett_p:.2g}. Корреляционная матрица отличается от единичной. Это само по себе
не определяет число факторов. [Пригодность отдельных переменных](msa.csv).

Порог 1 для собственных значений редуцированной матрицы оставляет {int(t['spectrum'].retained.sum())} фактора.
Первый противопоставляет высокие ВРП и доходы высокой бедности и безработице.
Во втором выделяются доля пожилых и площадь жилья на человека. Общность
продолжительности жизни составляет {t['loadings'].loc['life_exp', 'communality']:.3f}.
Эти факторы слабо описывают её межрегиональные различия.

После [вращения Varimax](varimax.csv) первый фактор теснее всего связан с ВРП и доходами,
второй — с возрастной структурой и жильём. [Оценки после вращения](rotated_scores.csv).
[Параллельный анализ](parallel.csv) выделяет {int(d.parallel_count)} фактора.
Третье собственное значение ({t['parallel'].loc[3, 'observed']:.3f}) лишь немного превышает
перестановочный порог ({t['parallel'].loc[3, 'p95']:.3f}).
[Нагрузки альтернативного решения](parallel_loadings.csv). {extra}
При этом у продолжительности жизни низкий индивидуальный MSA ({t['msa'].loc['life_exp', 'msa']:.3f}). Третий фактор требует проверки на других годах.
Поэтому двухфакторную интерпретацию рассматриваем как компактное описание, а не единственное решение.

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

На тех же разбиениях с исключением одного региона [регуляризованный QDA](cv.csv)
правильно классифицировал {int(t['cv'].loc['QDA', 'correct'])} из {len(c)} регионов.
Средняя полнота по округам составила {t['cv'].loc['QDA', 'balanced']:.1%}.
Преимущество LDA в этой выборке невелико. Статистическое превосходство не проверялось.
[Парные прогнозы обеих моделей](cv_predictions.csv).

## 3. Как связаны экономика и социальные условия

Канонические корреляции двух блоков равны **{m.rho1:.3f}**, {m.rho2:.3f} и {m.rho3:.3f}.
В первой паре наиболее выражены доходы ({t['canonical'].loc['income_real', 'C1']:.3f})
и бедность ({t['canonical'].loc['poverty', 'C1']:.3f}). Это корреляции признаков со своей
канонической переменной. Перестановочная проверка первой пары даёт p = {m.permutation_p:.4f}.
Вторая и третья пары приведены для описания. [Структурные нагрузки](canonical.csv)

Ортонормированные базисы построены модифицированным процессом Грама — Шмидта с повторным
проходом. Максимальное расхождение трёх корреляций со стандартным QR-разложением
составило {d.qr_difference:.2g}. [Нормы остатков и ошибки разложения](basis.csv).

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

**Проверка предпосылок.** M-критерий Бокса (M = {d.box_m:.2f}, p = {d.box_p:.3g})
указывает на различие ковариаций. [Проверка Мардиа](normality.csv) выявила отклонение
от многомерной нормальности в Центральном округе. В Уральском округе для этой проверки
недостаточно наблюдений. При малых неодинаковых группах p-значение MANOVA считаем ориентировочным.

После поправки Холма значимы {int(d.reject)} из 84 [сравнений Уэлча](contrasts.csv).
Например, средняя продолжительность жизни на Дальнем Востоке ниже, чем на Северном Кавказе,
на {abs(comparison.delta):.2f} года (скорректированное p = {comparison.holm:.3g}). Это сравнение средних регионов без весов населения.

## 5. Какие регионы похожи

![Метрическое многомерное шкалирование](map.png)

Ближайшая пара в исходном пространстве — **{nearest}** и **{points.loc[nearest, 'nearest']}**.
Относительная ошибка воспроизведения расстояний в двух измерениях составляет {m.distance_error:.1%}.
Положение точек отражает сходство показателей. Направления осей произвольны.
Ближайший сосед на плоскости может отличаться от ближайшего в десяти измерениях.

![Сопоставление спектра и диаграмма Шепарда](validation.png)

На правом графике одна точка соответствует паре регионов. Точки ниже диагонали обозначают
сжатие расстояний. Ранговая корреляция расстояний равна {d.spearman:.3f}.
[Все 3 321 пары](shepard.csv) · [Диагностика](diagnostics.csv).

[Координаты и ближайшие соседи](mds.csv) · [Сводные метрики](metrics.csv)

## Выводы и ограничения

Наиболее выраженная связь экономического и социального блоков проходит через доходы
и бедность. Карта хорошо сохраняет общий порядок расстояний, но соседство отдельных
точек следует проверять в исходном пространстве. Различия округов не позволяют надёжно
определить округ отдельного региона. Один год наблюдений не даёт оснований судить
о причинности, изменениях во времени или точности прогноза для будущих лет.

[Методы, формулы и библиография](../../docs/MULTIVARIATE.md#литература)
"""


def publish(panel, folder=OUTPUT):
    folder.mkdir(parents=True, exist_ok=True)
    tables = analyse(panel.round(4))
    for name, frame in tables.items():
        frame.to_csv(folder / f"{name}.csv", index=name not in {"metrics", "spectrum", "diagnostics", "basis", "contrasts", "shepard"},
                     index_label=frame.index.name or "indicator", float_format="%.12g")
    figures(tables, folder)
    (folder / "README.md").write_text(describe(tables), encoding="utf-8")


if __name__ == "__main__":
    publish(load_panel())
