"""Дневные ассоциации с новостями. Причинный эффект по этим данным не оценивается."""
import numpy as np
import pandas as pd

from .moex import validate_history
from .sessions import make_calendar, match_sessions


def daily_returns(stock, market):
    stock = validate_history(stock, "TCSG")
    market = validate_history(market, "IMOEX")
    left = stock[["TRADEDATE", "OPEN", "CLOSE"]].rename(columns={
        "TRADEDATE": "date", "OPEN": "stock_open", "CLOSE": "stock_close",
    })
    right = market[["TRADEDATE", "OPEN", "CLOSE"]].rename(columns={
        "TRADEDATE": "date", "OPEN": "market_open", "CLOSE": "market_close",
    })
    # Сохраняем календарь бумаги: пропущенный индекс не должен сжимать окна.
    frame = left.merge(right, on="date", how="left", validate="one_to_one")
    frame["stock_return"] = frame["stock_close"].pct_change(fill_method=None)
    frame["market_return"] = frame["market_close"].pct_change(fill_method=None)
    frame["AR"] = frame["stock_return"] - frame["market_return"]
    frame["stock_open_to_close"] = frame["stock_close"] / frame["stock_open"] - 1
    frame["market_open_to_close"] = frame["market_close"] / frame["market_open"] - 1
    frame["AR_open_to_close"] = frame["stock_open_to_close"] - frame["market_open_to_close"]
    return frame


def group_events(news):
    rows = []
    for group, items in news.sort_values("published_at_msk").groupby("information_group", sort=False):
        first = items.iloc[0].to_dict()
        topics = sorted(items["topic_manual"].unique())
        sentiments = sorted(items["sentiment_rule"].unique())
        first.update({"information_group": group, "publications": len(items),
                      "news_ids": ";".join(items["news_id"]),
                      "headlines": " | ".join(items["headline"]),
                      "topics": ";".join(topics),
                      "topic_event": topics[0] if len(topics) == 1 else "mixed",
                      "sentiment_event": sentiments[0] if len(sentiments) == 1 else "mixed"})
        rows.append(first)
    return pd.DataFrame(rows).sort_values("published_at_msk").reset_index(drop=True)


def build_event_study(news, stock, market):
    daily = daily_returns(stock, market)
    calendar = make_calendar(daily["date"])
    events = match_sessions(group_events(news), calendar)
    positions = {date: i for i, date in enumerate(daily["date"])}
    other_times = news["published_at_msk"] + pd.Timedelta(minutes=1)
    records, paths = [], []
    for _, event in events.iterrows():
        row = event.to_dict()
        index = positions.get(event["first_close_date"])
        full_index = positions.get(event["first_full_session_date"])
        row["full_session_AR_open_to_close"] = (
            daily.iloc[full_index]["AR_open_to_close"] if full_index is not None else np.nan
        )
        row["AR0"] = daily.iloc[index]["AR"] if index is not None else np.nan
        row["includes_prepublication_trading"] = bool(
            index is not None and event["available_at"] > calendar.iloc[index]["session_start"]
        )
        row["close_anchor_is_next_date"] = bool(
            index is not None and daily.iloc[index]["date"].date() > event["published_at_msk"].date()
        )
        for horizon in (1, 2, 3):
            window = daily.iloc[index:index + horizon] if index is not None else daily.iloc[0:0]
            complete = (index is not None and index > 0 and len(window) == horizon
                        and window[["stock_return", "market_return"]].notna().all().all())
            row[f"window_complete_{horizon}"] = bool(complete)
            row[f"CAR_{horizon}_sessions"] = float(window["AR"].sum()) if complete else np.nan
            row[f"BHAR_{horizon}_sessions"] = float(
                (1 + window["stock_return"]).prod() - (1 + window["market_return"]).prod()
            ) if complete else np.nan
            if index is not None and index > 0 and len(window) == horizon:
                lower = calendar.iloc[index - 1]["session_end"]
                upper = calendar.iloc[index + horizon - 1]["session_end"]
                other = news.loc[
                    other_times.between(lower, upper, inclusive="right")
                    & news["information_group"].ne(event["information_group"]),
                    "information_group",
                ]
                row[f"other_groups_in_{horizon}_session_window"] = int(other.nunique())
                row[f"window_end_{horizon}"] = window.iloc[-1]["date"]
            else:
                row[f"other_groups_in_{horizon}_session_window"] = pd.NA
                row[f"window_end_{horizon}"] = pd.NaT
        if index is not None and index >= 3 and index + 3 < len(daily):
            window = daily.iloc[index - 3:index + 4]
            if window["AR"].notna().all():
                cumulative = window["AR"].cumsum().to_numpy()
                for offset, (_, day), value in zip(range(-3, 4), window.iterrows(), cumulative):
                    paths.append({"information_group": event["information_group"],
                                  "topic_event": event["topic_event"], "offset": offset,
                                  "date": day["date"], "AR": day["AR"],
                                  "CAR_from_minus3": value})
        records.append(row)
    events = pd.DataFrame(records)
    # Пересечения дневных окон важны даже без второй публикации внутри этого дня.
    for horizon in (1, 2, 3):
        overlap_counts = []
        for _, row in events.iterrows():
            start = positions.get(row["first_close_date"])
            overlaps = 0
            if start is not None:
                for _, other in events.iterrows():
                    other_start = positions.get(other["first_close_date"])
                    if (other["information_group"] != row["information_group"]
                            and other_start is not None and abs(start - other_start) < horizon):
                        overlaps += 1
            overlap_counts.append(overlaps)
        events[f"overlapping_event_windows_{horizon}"] = overlap_counts
    paths = pd.DataFrame(paths, columns=[
        "information_group", "topic_event", "offset", "date", "AR", "CAR_from_minus3",
    ])
    return daily, events, paths


def describe_groups(events, field):
    # Каждая информационная группа учитывается один раз; это описательная статистика.
    frame = events.copy()
    frame["abs_AR0"] = frame["AR0"].abs()
    return frame.groupby(field, dropna=False).agg(
        events=("information_group", "size"), measured_events=("AR0", "count"),
        mean_AR0=("AR0", "mean"), median_AR0=("AR0", "median"),
        mean_absolute_AR0=("abs_AR0", "mean"),
    ).reset_index()
