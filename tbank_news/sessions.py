"""Историческое расписание TQBR за май–август 2024 года (Москва)."""
from datetime import time

import pandas as pd

TZ = "Europe/Moscow"


def publication_phase(timestamp, trading_dates):
    timestamp = pd.Timestamp(timestamp)
    if timestamp.tzinfo is None:
        raise ValueError("Время публикации должно содержать часовой пояс")
    timestamp = timestamp.tz_convert(TZ)
    if timestamp.date() not in trading_dates:
        return "non_trading_date"
    clock = timestamp.time()
    for boundary, phase in [
        (time(9, 50), "before_opening_auction"),
        (time(10), "opening_auction"),
        (time(18, 40), "main_continuous"),
        (time(18, 50), "closing_auction"),
        (time(19), "between_sessions"),
        (time(23, 50), "evening_admission_unchecked"),
    ]:
        if clock < boundary:
            return phase
    return "after_evening"


def make_calendar(dates):
    dates = pd.DatetimeIndex(pd.to_datetime(list(dates))).sort_values()
    if dates.tz is not None or dates.hasnans or dates.has_duplicates:
        raise ValueError("Календарю нужны уникальные даты без времени и часового пояса")
    if not dates.equals(dates.normalize()) or not len(dates):
        raise ValueError("Календарь должен содержать непустой список дат")
    if not (dates.year == 2024).all():
        raise ValueError("Это расписание применимо только к исследуемому 2024 году")
    frame = pd.DataFrame({"session_date": dates})
    local = frame["session_date"].dt.tz_localize(TZ)
    frame["session_start"] = local + pd.Timedelta(hours=9, minutes=50)
    frame["continuous_start"] = local + pd.Timedelta(hours=10)
    # Цена может быть определена в 18:45, до завершения исполнения сделок.
    frame["earliest_close_fix"] = local + pd.Timedelta(hours=18, minutes=45)
    frame["session_end"] = local + pd.Timedelta(hours=18, minutes=50)
    return frame


def match_sessions(news, calendar):
    if news.empty:
        raise ValueError("Список новостей пуст")
    frame = news.sort_values("published_at_msk").copy()
    if frame["published_at_msk"].isna().any():
        raise ValueError("Есть публикации без времени")
    if frame["published_at_msk"].dt.tz is None:
        raise ValueError("Время публикации должно содержать часовой пояс")
    frame["published_at_msk"] = frame["published_at_msk"].dt.tz_convert(TZ)
    # Видимая минута не задаёт секунды. Берём конец минуты как границу доступности.
    frame["available_at"] = frame["published_at_msk"] + pd.Timedelta(minutes=1)
    dates = set(calendar["session_date"].dt.date)
    frame["session_phase"] = frame["published_at_msk"].map(
        lambda stamp: publication_phase(stamp, dates)
    )
    first_start = calendar["session_date"].min().tz_localize(TZ)
    if (frame["published_at_msk"] < first_start).any():
        raise ValueError("Календарь начинается позже публикаций: расширьте историю")
    full = calendar[["session_date", "session_start", "session_end"]].rename(columns={
        "session_date": "first_full_session_date",
        "session_start": "full_session_start",
        "session_end": "full_session_end",
    })
    frame = pd.merge_asof(
        frame, full, left_on="available_at", right_on="full_session_start",
        direction="forward", allow_exact_matches=True,
    )
    close = calendar[["session_date", "earliest_close_fix"]].rename(columns={
        "session_date": "first_close_date",
        "earliest_close_fix": "close_fix_lower_bound",
    })
    frame = pd.merge_asof(
        frame, close, left_on="available_at", right_on="close_fix_lower_bound",
        direction="forward", allow_exact_matches=False,
    )
    frame["session_mapping_ok"] = frame[
        ["first_full_session_date", "first_close_date"]
    ].notna().all(axis=1)
    return frame
