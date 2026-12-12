"""Чтение исходных публикаций и справочных цен из репозитория."""
from pathlib import Path

import numpy as np
import pandas as pd

from .sessions import TZ

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_news(path=None):
    path = Path(path) if path is not None else PROJECT_ROOT / "data/raw/news_pilot.csv"
    news = pd.read_csv(path, keep_default_na=False)
    required = {"news_id", "published_local", "headline", "source", "url",
                "topic_manual", "information_group"}
    missing = required - set(news)
    if missing:
        raise ValueError(f"В новостях отсутствуют поля: {sorted(missing)}")
    if news.empty or news[list(required)].eq("").any().any():
        raise ValueError("Обязательные поля новостей не должны быть пустыми")
    if news["news_id"].duplicated().any() or news["url"].duplicated().any():
        raise ValueError("В новостях повторяются news_id или URL")
    news["published_at_msk"] = pd.to_datetime(
        news["published_local"], format="%Y-%m-%d %H:%M", errors="raise"
    ).dt.tz_localize(TZ)
    if news["published_at_msk"].isna().any():
        raise ValueError("Не удалось распознать время публикации")
    news["published_at_utc"] = news["published_at_msk"].dt.tz_convert("UTC")
    news["time_precision"] = "minute"
    news["timezone_basis"] = "assumed_moscow_from_visible_publication_time"
    return news.sort_values("published_at_msk").reset_index(drop=True)


def reference_quotes(root=PROJECT_ROOT):
    frame = pd.read_csv(Path(root) / "data/raw/tcsg_reference_quotes.csv")
    frame["date"] = pd.to_datetime(frame["date"])
    if frame["date"].duplicated().any():
        raise ValueError("Повторяющиеся даты справочных цен")
    for field in ["open", "close"]:
        values = pd.to_numeric(frame[field], errors="raise")
        if not (np.isfinite(values) & values.gt(0)).all():
            raise ValueError("Цены должны быть конечными положительными числами")
        frame[field] = values
    frame["quote_source"] = "https://swingtrading.ru/moex/stock/tcsg/history/"
    frame["quote_session_status"] = "unverified_daily_aggregation"
    return frame.sort_values("date").reset_index(drop=True)


def join_reference_quotes(matched, quotes):
    renamed = quotes.rename(columns={
        "date": "reference_date", "open": "open_reference_rub",
        "close": "close_reference_rub",
    })
    frame = matched.merge(
        renamed, left_on="first_full_session_date", right_on="reference_date",
        how="left", validate="many_to_one",
    )
    frame["quote_join_ok"] = frame["close_reference_rub"].notna()
    frame["reference_open_to_close_pct"] = 100 * (
        frame["close_reference_rub"] / frame["open_reference_rub"] - 1
    )
    # Это справочный open-to-close, не AR: состав сессий источника не подтверждён.
    return frame
