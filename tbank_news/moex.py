"""MOEX ISS: пагинация, проверка сессий, локальный снимок исходных данных."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


from .instruments import SPECS, history_url


def validate_history(frame, security):
    required = {"TRADEDATE", "OPEN", "CLOSE", "SECID", "BOARDID"}
    if frame.empty or not required.issubset(frame):
        raise ValueError(f"{security}: пустая история или нет полей {sorted(required)}")
    frame = frame.copy()
    if not frame["SECID"].eq(security).all() or not frame["BOARDID"].eq(SPECS[security][1]).all():
        raise ValueError(f"{security}: неверная бумага или режим торгов")
    frame["TRADEDATE"] = pd.to_datetime(frame["TRADEDATE"], errors="raise")
    dates = frame["TRADEDATE"]
    if dates.isna().any() or dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
        raise ValueError(f"{security}: некорректные торговые даты")
    if dates.duplicated().any():
        raise ValueError(f"{security}: несколько записей на дату (проверьте сессии/пагинацию)")
    if "TRADINGSESSION" in frame:
        if not pd.to_numeric(frame["TRADINGSESSION"], errors="raise").eq(1).all():
            raise ValueError(f"{security}: требуются только данные основной сессии (1)")
        session_status = "main_session_verified_field_1"
    elif security == "IMOEX" and dates.dt.year.eq(2024).all():
        # В исследуемом 2024 IMOEX — основная сессия, IMOEX2 — весь день.
        session_status = "main_by_imoex_definition_2024"
    else:
        raise ValueError(f"{security}: отсутствует подтверждение основной сессии TRADINGSESSION")
    for column in ["OPEN", "CLOSE"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not (np.isfinite(frame[column]) & frame[column].gt(0)).all():
            raise ValueError(f"{security}: пропущенные, нулевые или неверные цены {column}")
    frame = frame.sort_values("TRADEDATE").reset_index(drop=True)
    frame.attrs["quote_session_status"] = session_status
    frame.attrs["source_url"] = history_url(security)
    return frame


def load_moex_history(security, date_from="2024-04-01", date_till="2024-09-06", session=None):
    if security not in SPECS:
        raise ValueError(f"Неизвестный инструмент: {security}")
    if pd.Timestamp(date_from) > pd.Timestamp(date_till):
        raise ValueError("Начальная дата позже конечной")
    owns_session = session is None
    if owns_session:
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        session = requests.Session()
        retries = Retry(total=2, backoff_factor=0.25,
                        status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])
        session.mount("https://", HTTPAdapter(max_retries=retries))
    frames, offset = [], 0
    try:
        for _ in range(10000):
            response = session.get(history_url(security), params={
                "from": date_from, "till": date_till, "start": offset,
                "tradingsession": 1, "iss.meta": "off",
                "iss.only": "history,history.cursor",
            }, timeout=(5, 20))
            response.raise_for_status()
            payload = response.json()
            if "history" not in payload:
                raise ValueError(f"{security}: MOEX не вернула блок history")
            block = payload["history"]
            page = pd.DataFrame(block["data"], columns=block["columns"])
            if page.empty:
                break
            frames.append(page)
            cursor_block = payload.get("history.cursor", {})
            if cursor_block.get("data"):
                cursor = dict(zip(cursor_block["columns"], cursor_block["data"][0]))
                index, size, total = (int(cursor[key]) for key in ["INDEX", "PAGESIZE", "TOTAL"])
                if index != offset or size <= 0 or len(page) > size:
                    raise ValueError(f"{security}: некорректный курсор пагинации")
                offset = index + size
                if offset >= total:
                    break
            else:
                offset += len(page)
        else:
            raise ValueError(f"{security}: превышено число страниц истории")
    finally:
        if owns_session:
            session.close()
    if not frames:
        raise ValueError(f"{security}: за указанный период нет истории")
    frame = validate_history(pd.concat(frames, ignore_index=True), security)
    if not frame["TRADEDATE"].between(pd.Timestamp(date_from), pd.Timestamp(date_till)).all():
        raise ValueError(f"{security}: ответ вышел за запрошенный диапазон дат")
    return frame


def download_market_data(destination, date_from="2024-04-01", date_till="2024-09-06"):
    # Сначала оба запроса: недоступный индекс не превращается в нулевую доходность.
    histories = {name: load_moex_history(name, date_from, date_till) for name in SPECS}
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "date_from": date_from, "date_till": date_till, "requested_trading_session": 1,
        "sources": {},
    }
    for name, frame in histories.items():
        frame.to_csv(destination / f"{name.lower()}_history.csv", index=False)
        manifest["sources"][name] = {
            "url": history_url(name), "rows": len(frame),
            "quote_session_status": frame.attrs["quote_session_status"],
        }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return histories["TCSG"], histories["IMOEX"]


def read_market_data(directory, suffix="_history"):
    directory = Path(directory)
    paths = [directory / f"{name.lower()}{suffix}.csv" for name in SPECS]
    present = [path.is_file() for path in paths]
    if not any(present):
        return None
    if not all(present):
        raise ValueError(f"Нужны оба снимка MOEX: {paths[0]} и {paths[1]}")
    return tuple(validate_history(pd.read_csv(path), name) for name, path in zip(SPECS, paths))
