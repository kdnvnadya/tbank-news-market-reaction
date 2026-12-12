import json
import tempfile
import unittest
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from tbank_news.data import PROJECT_ROOT, load_news
from tbank_news.events import build_event_study, daily_returns
from tbank_news.moex import load_moex_history, read_market_data, validate_history
from tbank_news.nlp import annotate_news, sentiment_by_rules, temporal_topic_baseline
from tbank_news.sessions import TZ, make_calendar, match_sessions, publication_phase


def history(security, closes, dates=None):
    dates = pd.date_range("2024-06-03", periods=len(closes), freq="B") if dates is None else dates
    return pd.DataFrame({
        "TRADEDATE": dates, "SECID": security,
        "BOARDID": "TQBR" if security == "TCSG" else "SNDX",
        "OPEN": closes, "CLOSE": closes, "TRADINGSESSION": 1,
    })


def one_news(timestamp="2024-06-04 12:00", group="event", news_id="a"):
    return pd.DataFrame({"news_id": [news_id], "headline": ["Тестовое событие"],
                         "published_at_msk": [pd.Timestamp(timestamp, tz=TZ)],
                         "information_group": [group], "topic_manual": ["rebranding"],
                         "sentiment_rule": ["neutral"]})


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.calendar = make_calendar(["2024-06-07", "2024-06-10", "2024-06-11"])

    def match(self, timestamp):
        return match_sessions(one_news(timestamp), self.calendar).iloc[0]

    def test_before_auction_is_full_session(self):
        row = self.match("2024-06-07 09:42")
        self.assertEqual(row.first_full_session_date, pd.Timestamp("2024-06-07"))

    def test_publication_in_opening_auction_skips_full_session(self):
        row = self.match("2024-06-07 09:55")
        self.assertEqual(row.first_full_session_date, pd.Timestamp("2024-06-10"))
        self.assertEqual(row.first_close_date, pd.Timestamp("2024-06-07"))

    def test_minute_end_matches_start_conservatively(self):
        self.assertEqual(self.match("2024-06-07 09:49").first_full_session_date,
                         pd.Timestamp("2024-06-07"))
        self.assertEqual(self.match("2024-06-07 09:50").first_full_session_date,
                         pd.Timestamp("2024-06-10"))

    def test_after_earliest_close_fix_skips_same_closing_price(self):
        self.assertEqual(self.match("2024-06-07 18:44").first_close_date,
                         pd.Timestamp("2024-06-10"))
        self.assertEqual(self.match("2024-06-07 18:41").first_close_date,
                         pd.Timestamp("2024-06-07"))

    def test_weekend_and_evening(self):
        self.assertEqual(self.match("2024-06-08 12:00").session_phase, "non_trading_date")
        self.assertEqual(self.match("2024-06-07 20:08").first_full_session_date,
                         pd.Timestamp("2024-06-10"))

    def test_utc_timestamp_converted_before_phase(self):
        dates = {pd.Timestamp("2024-06-07").date()}
        self.assertEqual(publication_phase(pd.Timestamp("2024-06-07 07:00", tz="UTC"), dates),
                         "main_continuous")

    def test_naive_time_rejected(self):
        with self.assertRaises(ValueError):
            publication_phase(pd.Timestamp("2024-06-07"), set())

    def test_calendar_does_not_wrap_uncovered_dates(self):
        row = self.match("2024-06-11 20:00")
        self.assertFalse(row.session_mapping_ok)
        self.assertTrue(pd.isna(row.first_full_session_date))
        with self.assertRaises(ValueError):
            self.match("2024-06-06 20:00")

    def test_year_guard(self):
        with self.assertRaises(ValueError):
            make_calendar(["2026-06-01"])


class EventTests(unittest.TestCase):
    def setUp(self):
        self.stock = history("TCSG", [100, 110, 99, 108.9, 108.9, 110, 111, 112])
        self.market = history("IMOEX", [100, 102, 102, 103.02, 103.02, 104, 104, 105])

    def test_known_daily_returns(self):
        result = daily_returns(self.stock, self.market)
        self.assertAlmostEqual(result.iloc[1].AR, 0.08)
        self.assertAlmostEqual(result.iloc[2].AR, -0.1)
        self.assertTrue(pd.isna(result.iloc[0].AR))

    def test_car_sum_differs_from_compound_bhar(self):
        _, events, _ = build_event_study(one_news(), self.stock, self.market)
        event = events.iloc[0]
        self.assertAlmostEqual(event.AR0, 0.08)
        self.assertAlmostEqual(event.CAR_2_sessions, -0.02)
        self.assertAlmostEqual(event.BHAR_2_sessions, -0.03)
        self.assertTrue(event.includes_prepublication_trading)
        self.assertEqual(event.first_full_session_date, pd.Timestamp("2024-06-05"))

    def test_missing_market_date_not_filled_or_compressed(self):
        market = self.market.drop(index=1)
        daily, events, _ = build_event_study(one_news(), self.stock, market)
        self.assertEqual(len(daily), len(self.stock))
        self.assertTrue(pd.isna(daily.iloc[1].AR))
        self.assertTrue(pd.isna(daily.iloc[2].AR))
        self.assertFalse(events.iloc[0].window_complete_2)
        self.assertTrue(pd.isna(events.iloc[0].CAR_2_sessions))

    def test_no_previous_close_is_not_zero_return(self):
        _, events, _ = build_event_study(one_news("2024-06-03 09:42"), self.stock, self.market)
        self.assertTrue(pd.isna(events.iloc[0].AR0))
        self.assertFalse(events.iloc[0].window_complete_1)

    def test_last_window_cannot_use_partial_sum(self):
        _, events, _ = build_event_study(one_news("2024-06-12 09:42"), self.stock, self.market)
        self.assertFalse(events.iloc[0].window_complete_3)
        self.assertTrue(pd.isna(events.iloc[0].CAR_3_sessions))

    def test_groups_and_overlapping_windows(self):
        news = pd.concat([one_news(), one_news("2024-06-04 12:21", news_id="b"),
                          one_news("2024-06-04 15:00", group="second", news_id="c")],
                         ignore_index=True)
        _, events, _ = build_event_study(news, self.stock, self.market)
        self.assertEqual(len(events), 2)
        self.assertEqual(events.iloc[0].publications, 2)
        self.assertEqual(events.iloc[0].other_groups_in_1_session_window, 1)
        self.assertEqual(events.iloc[0].overlapping_event_windows_1, 1)


class MoexTests(unittest.TestCase):
    def response(self, data, offset, total, size=2, include_cursor=True):
        payload = {"history": {"columns": list(data.columns),
                               "data": data.astype(object).values.tolist()}}
        if include_cursor:
            payload["history.cursor"] = {"columns": ["INDEX", "TOTAL", "PAGESIZE"],
                                         "data": [[offset, total, size]]}
        response = unittest.mock.Mock()
        response.json.return_value = payload
        return response

    def test_multiple_pages_and_request_session(self):
        data = history("TCSG", [100, 101, 102])
        data["TRADEDATE"] = data["TRADEDATE"].dt.strftime("%Y-%m-%d")
        session = unittest.mock.Mock()
        session.get.side_effect = [self.response(data.iloc[:2], 0, 3),
                                   self.response(data.iloc[2:], 2, 3)]
        result = load_moex_history("TCSG", session=session)
        self.assertEqual(len(result), 3)
        self.assertEqual(session.get.call_args_list[1].kwargs["params"]["start"], 2)
        self.assertEqual(session.get.call_args.kwargs["params"]["tradingsession"], 1)

    def test_cursorless_pages_continue_until_empty(self):
        data = history("TCSG", [100, 101])
        data["TRADEDATE"] = data["TRADEDATE"].dt.strftime("%Y-%m-%d")
        session = unittest.mock.Mock()
        session.get.side_effect = [self.response(data.iloc[:1], 0, 2, include_cursor=False),
                                   self.response(data.iloc[1:], 1, 2, include_cursor=False),
                                   self.response(data.iloc[:0], 2, 2, include_cursor=False)]
        self.assertEqual(len(load_moex_history("TCSG", session=session)), 2)

    def test_repeated_page_cursor_rejected(self):
        data = history("TCSG", [100, 101])
        data["TRADEDATE"] = data["TRADEDATE"].dt.strftime("%Y-%m-%d")
        session = unittest.mock.Mock()
        session.get.side_effect = [self.response(data, 0, 4), self.response(data, 0, 4)]
        with self.assertRaisesRegex(ValueError, "курсор"):
            load_moex_history("TCSG", session=session)

    def test_wrong_session_or_duplicate_dates_rejected(self):
        bad = history("TCSG", [100, 101]); bad.loc[1, "TRADINGSESSION"] = 3
        with self.assertRaises(ValueError):
            validate_history(bad, "TCSG")
        bad = history("TCSG", [100, 101]); bad.loc[1, "TRADEDATE"] = bad.loc[0, "TRADEDATE"]
        with self.assertRaises(ValueError):
            validate_history(bad, "TCSG")

    def test_missing_stock_session_rejected_but_2024_imoex_allowed(self):
        with self.assertRaises(ValueError):
            validate_history(history("TCSG", [100]).drop(columns="TRADINGSESSION"), "TCSG")
        result = validate_history(history("IMOEX", [100]).drop(columns="TRADINGSESSION"), "IMOEX")
        self.assertEqual(result.attrs["quote_session_status"], "main_by_imoex_definition_2024")

    def test_partial_cache_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(read_market_data(tmp))
            history("TCSG", [100]).to_csv(Path(tmp) / "tcsg_history.csv", index=False)
            with self.assertRaises(ValueError):
                read_market_data(tmp)

    def test_http_error_propagates(self):
        session = unittest.mock.Mock()
        session.get.return_value.raise_for_status.side_effect = RuntimeError("HTTP failure")
        with self.assertRaisesRegex(RuntimeError, "HTTP failure"):
            load_moex_history("TCSG", session=session)


class NlpTests(unittest.TestCase):
    def test_dividend_negation_and_rebranding_neutral(self):
        self.assertEqual(sentiment_by_rules("Решили не выплачивать дивиденды")["sentiment_rule"], "negative")
        self.assertEqual(sentiment_by_rules("Банк сменил название")["sentiment_rule"], "neutral")

    def test_temporal_split_keeps_dates_and_groups_apart(self):
        news = annotate_news(load_news())
        scores, predictions, reports, diagnostics = temporal_topic_baseline(news)
        self.assertGreater(diagnostics["train_n"], 0)
        self.assertEqual(len(predictions), diagnostics["test_n"])
        self.assertTrue(scores["macro_f1_all_topics"].between(0, 1).all())
        self.assertIn("support", reports["tfidf_logreg"])
        cutoff = pd.Timestamp(diagnostics["cutoff_msk"])
        self.assertTrue((predictions["published_at_msk"] >= cutoff).all())
        # Продолжение группы после границы не должно оставлять раннюю часть в train.
        news.loc[0, "information_group"] = news.iloc[-1]["information_group"]
        _, _, _, changed = temporal_topic_baseline(news)
        self.assertIn(news.iloc[-1]["information_group"], changed["purged_information_groups"])
        self.assertEqual(changed["train_n"], diagnostics["train_n"] - 1)

    def test_validation_only_vocabulary_not_fitted(self):
        news = annotate_news(load_news())
        captured = []
        from sklearn.feature_extraction.text import TfidfVectorizer
        original = TfidfVectorizer.fit_transform

        def spy(vectorizer, texts, y=None):
            captured.extend(list(texts))
            return original(vectorizer, texts, y)

        with patch.object(TfidfVectorizer, "fit_transform", spy):
            _, predictions, _, _ = temporal_topic_baseline(news)
        self.assertTrue(set(captured).isdisjoint(set(predictions["headline"])))

    def test_duplicate_news_rejected(self):
        news = load_news()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "news.csv"
            pd.concat([news, news.iloc[:1]]).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_news(path)


class PipelineTests(unittest.TestCase):
    def test_full_snapshot_and_rerun_without_snapshot(self):
        # Полный путь проверяем только во временной папке, без публикации тестовых цен.
        from tbank_news.pipeline import run_analysis
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(PROJECT_ROOT / "data/raw", root / "data/raw",
                            ignore=shutil.ignore_patterns("tcsg.csv", "imoex.csv"))
            dates = pd.to_datetime(pd.read_csv(root / "data/raw/trading_calendar_reference.csv").session_date)
            cache = root / "data/moex"
            cache.mkdir()
            history("TCSG", 100 + np.arange(len(dates)), dates).to_csv(cache / "tcsg_history.csv", index=False)
            history("IMOEX", 1000 + np.arange(len(dates)), dates).to_csv(cache / "imoex_history.csv", index=False)
            result = run_analysis(root)
            self.assertEqual(result["summary"]["market_status"], "official_main_session_history")
            self.assertEqual(len(result["tables"]["event_reactions"]), 12)
            self.assertTrue((root / "data/processed/event_reactions.csv").is_file())
            self.assertTrue((root / "reports/figures/rebranding_paths.png").is_file())
            self.assertFalse(result["tables"]["event_paths"].empty)
            shutil.rmtree(cache)
            offline = run_analysis(root)
            self.assertTrue(offline["summary"]["market_status"].startswith("not_downloaded"))
            self.assertFalse((root / "data/processed/event_reactions.csv").exists())
            self.assertFalse((root / "reports/figures/rebranding_paths.png").exists())

    def test_offline_pilot_covers_all_news(self):
        from tbank_news.pipeline import run_analysis
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(PROJECT_ROOT / "data/raw", root / "data/raw",
                            ignore=shutil.ignore_patterns("tcsg.csv", "imoex.csv"))
            result = run_analysis(root)
            self.assertEqual(result["summary"]["session_mapping_ok"], 15)
            self.assertEqual(result["summary"]["reference_quotes_joined"], 15)
            report = json.loads((root / "reports/summary.json").read_text())
            self.assertEqual(report["nlp"]["test_n"], 5)
            self.assertFalse((root / "data/processed/event_reactions.csv").exists())


if __name__ == "__main__":
    unittest.main()
