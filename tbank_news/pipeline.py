"""Общий запуск для Jupyter и командной строки."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .data import PROJECT_ROOT, join_reference_quotes, load_news, reference_quotes
from .events import build_event_study, describe_groups
from .moex import download_market_data, read_market_data
from .nlp import annotate_news, temporal_topic_baseline
from .plots import (plot_event_reactions, plot_market, plot_news_counts,
                    plot_rebranding_paths, plot_reference, save_figure)
from .sessions import make_calendar, match_sessions


def run_analysis(root=PROJECT_ROOT, news_path=None, download=False):
    root = Path(root).resolve()
    news = annotate_news(load_news(news_path or root / "data/raw/news_pilot.csv"))
    market_data = (download_market_data(root / "data/moex") if download
                   else read_market_data(root / "data/raw", suffix="")
                   or read_market_data(root / "data/moex"))
    if market_data is None:
        dates = pd.read_csv(root / "data/raw/trading_calendar_reference.csv")["session_date"]
        calendar_status = "reference_calendar_from_original_notebook"
    else:
        dates = market_data[0]["TRADEDATE"]
        calendar_status = "moex_tcsg_main_session_dates"
    calendar = make_calendar(dates)
    matched = join_reference_quotes(match_sessions(news, calendar), reference_quotes(root))
    scores, predictions, per_class, diagnostics = temporal_topic_baseline(news)
    output = root / "data/processed"
    report_dir = root / "reports"
    output.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "news_pilot": news, "news_session_mapping": matched,
        "topic_baseline_scores": scores, "topic_predictions": predictions,
        "tcsg_reference_quotes": reference_quotes(root),
    }
    for name, frame in per_class.items():
        tables[f"topic_classification_report_{name}"] = frame.rename_axis("label").reset_index()
    figures = {"reference_changes": plot_reference(matched), "news_counts": plot_news_counts(news)}
    official_names = ["daily_market_returns", "event_reactions", "event_paths",
                      "reactions_by_topic", "reactions_by_sentiment"]
    if market_data is None:
        market_status = "not_downloaded_no_market_adjusted_results"
        # Повторный офлайн-запуск не должен оставить старые результаты MOEX.
        for name in official_names:
            (output / f"{name}.csv").unlink(missing_ok=True)
        for name in ["market_comparison", "event_reactions", "rebranding_paths"]:
            (report_dir / "figures" / f"{name}.png").unlink(missing_ok=True)
    else:
        market_status = "official_main_session_history"
        daily, events, paths = build_event_study(news, *market_data)
        tables.update({"daily_market_returns": daily, "event_reactions": events,
                       "event_paths": paths,
                       "reactions_by_topic": describe_groups(events, "topic_event"),
                       "reactions_by_sentiment": describe_groups(events, "sentiment_event")})
        figures.update({"market_comparison": plot_market(daily),
                        "event_reactions": plot_event_reactions(events),
                        "rebranding_paths": plot_rebranding_paths(paths)})
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    for name, fig in figures.items():
        save_figure(fig, report_dir / "figures" / f"{name}.png")
        plt.close(fig)
    summary = {
        "publications": len(news), "information_groups": news["information_group"].nunique(),
        "session_mapping_ok": int(matched["session_mapping_ok"].sum()),
        "reference_quotes_joined": int(matched["quote_join_ok"].sum()),
        "calendar_status": calendar_status, "market_status": market_status,
        "nlp": diagnostics,
        "limitations": [
            "Ручная выборка из одного источника; не полный новостной поток.",
            "Тональность — эвристика текста, без независимой ручной контрольной разметки.",
            "Дневные окна не выделяют мгновенный или причинный эффект новости.",
            "Несколько публикаций и пересекающиеся окна не являются независимыми наблюдениями.",
            "Доходности ценовые, без поправки на дивиденды; IMOEX также ценовой индекс.",
        ],
    }
    (report_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = ["# Результаты запуска", "",
             f"Публикаций: {len(news)}; информационных групп: {summary['information_groups']}.",
             f"Привязано к сессиям: {summary['session_mapping_ok']}; справочных цен: {summary['reference_quotes_joined']}.",
             "", f"Временная проверка тем: train={diagnostics['train_n']}, test={diagnostics['test_n']}.",
             "Macro-F1 усредняется по всем темам корпуса, включая классы без поддержки в тесте."]
    for _, row in scores.iterrows():
        lines.append(f"- {row['model']}: macro-F1 = {row['macro_f1_all_topics']:.4f}.")
    lines += ["", "Это диагностический пилот; выборка слишком мала для устойчивой оценки качества.", ""]
    if market_data is None:
        lines += ["Официальная история MOEX не загружена. AR и CAR не рассчитывались.",
                  "Для полной обработки: `python -m tbank_news --download` при доступе к MOEX ISS."]
    else:
        dates = market_data[0]["TRADEDATE"]
        lines.append(f"История TCSG и IMOEX включает {len(dates)} сессий "
                     f"с {dates.min():%d.%m.%Y} по {dates.max():%d.%m.%Y}.")
        event_table = tables["event_reactions"]
        lines.append(f"Расчёт AR₀ выполнен для {event_table['AR0'].notna().sum()} информационных групп.")
        for _, row in event_table.loc[event_table["information_group"].isin(
                ["brand_announcement", "legal_name_change"])].iterrows():
            lines.append(f"- {row['information_group']}: AR₀ = {100 * row['AR0']:+.3f} п.п.; "
                         f"CAR за 3 сессии = {100 * row['CAR_3_sessions']:+.3f} п.п.")
        lines += ["", "Эти значения описывают совместное движение новостей и цен, без причинного вывода."]
    lines += ["", "## Ограничения", ""] + [f"- {item}" for item in summary["limitations"]]
    (report_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"news": news, "matched": matched, "calendar": calendar, "scores": scores,
            "predictions": predictions, "per_class": per_class, "summary": summary,
            "tables": tables, "output_dir": output, "report_dir": report_dir}
