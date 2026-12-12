"""Подписанные графики, используемые ноутбуками и командой запуска."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_figure(fig, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    return fig


def plot_reference(matched):
    # Не рисуем сплошной ценовой ряд по 20 разреженным наблюдениям.
    frame = matched.drop_duplicates("information_group").copy()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(frame["information_group"], frame["reference_open_to_close_pct"])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(title="TCSG: справочное open-to-close первой полной сессии",
           xlabel="Изменение цены, %; состав сессий источника не подтверждён",
           ylabel="Информационная группа")
    ax.invert_yaxis()
    return fig


def plot_news_counts(news):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    news["topic_manual"].value_counts().plot.barh(ax=axes[0], color="#3274A1")
    news["sentiment_rule"].value_counts().plot.barh(ax=axes[1], color="#C0952B")
    axes[0].set(title="Ручные темы", xlabel="Число публикаций", ylabel="Тема")
    axes[1].set(title="Тональность по правилам", xlabel="Число публикаций", ylabel="Метка")
    for ax in axes:
        ax.invert_yaxis()
    return fig


def plot_market(daily):
    frame = daily.dropna(subset=["stock_close", "market_close"])
    fig, ax = plt.subplots(figsize=(11, 4))
    for field, label in [("stock_close", "TCSG"), ("market_close", "IMOEX")]:
        ax.plot(frame["date"], frame[field] / frame[field].iloc[0] * 100, label=label)
    ax.axvline(pd.Timestamp("2024-06-05"), color="black", linestyle="--", label="Объявление бренда")
    ax.set(title="Закрытия основной сессии: TCSG и IMOEX", xlabel="Дата", ylabel="Индекс, первое общее наблюдение = 100")
    ax.legend()
    fig.autofmt_xdate()
    return fig


def plot_event_reactions(events):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(events["information_group"], events["AR0"] * 100)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(title="Дневное отклонение доходности TCSG от IMOEX",
           xlabel="AR₀, процентные пункты; дневная ассоциация с событием",
           ylabel="Информационная группа")
    ax.invert_yaxis()
    return fig


def plot_rebranding_paths(paths):
    fig, ax = plt.subplots(figsize=(9, 4))
    for group in ["brand_announcement", "legal_name_change"]:
        frame = paths.loc[paths["information_group"].eq(group)]
        if not frame.empty:
            ax.plot(frame["offset"], 100 * frame["CAR_from_minus3"], marker="o", label=group)
    ax.axvline(0, color="black", linestyle="--")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set(title="Ребрендинг: накопленная сумма AR в окне [−3, +3]",
           xlabel="Торговые сессии относительно первого подходящего закрытия",
           ylabel="Сумма AR с сессии −3, процентные пункты")
    if ax.lines and ax.get_legend_handles_labels()[0]:
        ax.legend()
    return fig
