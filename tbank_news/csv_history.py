"""One-time ISS CSV export via system curl, without Python TLS."""
import csv
import io
import json
import math
import re
import subprocess
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from .instruments import SPECS, history_url

FIRST, LAST = "2024-04-01", "2024-09-06"


def parse_page(data):
    text = data.decode("utf-8-sig", errors="replace").strip()
    if not text:
        raise ValueError("пустой ответ")
    if text.startswith("<"):
        title = re.search(r"<title[^>]*>(.*?)</title>", text, re.I | re.S)
        label = " ".join(title[1].split())[:100] if title else "без заголовка"
        raise ValueError(f"вместо котировок получена разметка HTML/XML ({label!r})")
    if text.startswith("{"):
        payload = json.loads(text)
        block = payload.get("history")
        if not isinstance(block, dict) or not all(isinstance(block.get(k), list)
                                                  for k in ("columns", "data")):
            raise ValueError("в JSON отсутствует таблица history")
        header, rows = block["columns"], block["data"]
    else:
        for delimiter in (";", ",", "\t"):
            rows = csv.reader(io.StringIO(text), delimiter=delimiter)
            header = next((r for r in rows if any(c.strip().upper() == "TRADEDATE" for c in r)), None)
            if header:
                break
        else:
            raise ValueError(f"неизвестный ответ, начало {text[:100]!r}")
    header = [str(c).strip().upper() for c in header]
    columns = ["SECID", "BOARDID", "TRADEDATE", "OPEN", "CLOSE"]
    if "TRADINGSESSION" in header:
        columns.append("TRADINGSESSION")
    missing = set(columns).difference(header)
    if missing:
        raise ValueError(f"нет колонок {sorted(missing)}")
    indices = [header.index(key) for key in columns]
    result = []
    for row in rows:
        if not isinstance(row, list):
            raise ValueError("неверный формат строки history")
        if not row:
            continue
        if len(row) <= max(indices):
            raise ValueError("неполная строка MOEX")
        result.append({key: str(row[i]).strip() for key, i in zip(columns, indices)})
    return result


def fetch_page(name, offset):
    query = (f"?from={FIRST}&till={LAST}&start={offset}&tradingsession=1"
             "&iss.only=history&iss.meta=off")
    errors = []
    for fmt in ("json", "csv"):
        url = history_url(name).replace(".json", "." + fmt) + query
        try:
            data = subprocess.check_output([
                "curl", "-fsSL", "--proto", "=https", "--max-redirs", "3",
                "--compressed", "--connect-timeout", "10", "--max-time", "30", url
            ])
            result = parse_page(data)
            if not result:
                raise ValueError("таблица history пуста")
            return result
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 22:
                raise
            errors.append(f"{fmt}: HTTP-ошибка")
        except (ValueError, csv.Error) as exc:
            errors.append(f"{fmt}: {exc}")
    raise ValueError(f"{name}, start={offset}. " + " / ".join(errors))


def fetch_history(name):
    records = {}
    while len(records) < 200:
        page = fetch_page(name, len(records))
        if not page:
            break
        for row in page:
            day = date.fromisoformat(row["TRADEDATE"]).isoformat()
            if day in records or not FIRST <= day <= LAST:
                raise ValueError(f"{name}: повтор или неверная дата {day}")
            if row["SECID"] != name or row["BOARDID"] != SPECS[name][1]:
                raise ValueError(f"{name}: неверная бумага или режим торгов")
            if row.get("TRADINGSESSION", "1" if name == "IMOEX" else "") != "1":
                raise ValueError(f"{name}: основная сессия не подтверждена за {day}")
            for key in ("OPEN", "CLOSE"):
                price = float(row[key].replace(",", "."))
                if not math.isfinite(price) or price <= 0:
                    raise ValueError(f"{name}: неверная цена {key} за {day}")
                row[key] = price
            row["TRADEDATE"] = day
            records[day] = row
        if LAST in records:
            break
    if FIRST not in records or LAST not in records:
        raise ValueError(f"{name}: неполный период")
    return records


def export_pair(directory):
    directory = Path(directory)
    stock, index = (fetch_history(name) for name in SPECS)
    if stock.keys() != index.keys():
        raise ValueError("Даты TCSG и IMOEX расходятся")
    with (directory / "trading_calendar_reference.csv").open(encoding="utf-8-sig", newline="") as f:
        if any(row["session_date"] not in stock for row in csv.DictReader(f)):
            raise ValueError("В выгрузке отсутствуют даты из календаря проекта")
    with TemporaryDirectory(dir=directory) as tmp:
        for name, records in zip(SPECS, (stock, index)):
            with (Path(tmp) / f"{name.lower()}.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[FIRST]))
                writer.writeheader()
                writer.writerows(records[day] for day in sorted(records))
        for path in Path(tmp).glob("*.csv"):
            path.replace(directory / path.name)
    print(f"Сохранено по {len(stock)} сессий в {directory}/tcsg.csv и imoex.csv")


if __name__ == "__main__":
    try:
        export_pair("data/raw")
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode)
    except ValueError as exc:
        raise SystemExit(str(exc))
