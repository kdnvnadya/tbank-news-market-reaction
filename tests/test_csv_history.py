import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tbank_news.csv_history import export_pair, fetch_page
import csv


def page(name, date):
    board = "TQBR" if name == "TCSG" else "SNDX"
    return ("history\r\nBOARDID;SECID;TRADEDATE;OPEN;CLOSE;TRADINGSESSION\r\n"
            f"{board};{name};{date};100;101;1\r\n\r\n").encode()


class CsvTests(unittest.TestCase):
    @patch("tbank_news.csv_history.subprocess.check_output")
    def test_csv_pagination_and_offline_read(self, curl):
        curl.side_effect = [page(name, date) for name in ("TCSG", "IMOEX")
                            for date in ("2024-04-01", "2024-09-06")]
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "trading_calendar_reference.csv").write_text("session_date\n2024-04-01\n")
            export_pair(tmp)
            self.assertIn("start=1&", curl.call_args_list[1].args[0][-1])
            for name in ("TCSG", "IMOEX"):
                with Path(tmp, name.lower() + ".csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual([r["TRADEDATE"] for r in rows], ["2024-04-01", "2024-09-06"])
                self.assertTrue(all(r["SECID"] == name for r in rows))

    @patch("tbank_news.csv_history.subprocess.check_output")
    def test_bad_index_keeps_old_files(self, curl):
        curl.side_effect = [page("TCSG", "2024-04-01"), page("TCSG", "2024-09-06"), b"<html>", b"<html>"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "tcsg.csv")
            path.write_text("old")
            with self.assertRaises(ValueError):
                export_pair(tmp)
            self.assertEqual(path.read_text(), "old")
            self.assertFalse(Path(tmp, "imoex.csv").exists())

    @patch("tbank_news.csv_history.subprocess.check_output")
    def test_numeric_json(self, curl):
        curl.return_value = json.dumps({"history": {
            "columns": ["SECID", "BOARDID", "TRADEDATE", "OPEN", "CLOSE", "TRADINGSESSION"],
            "data": [["TCSG", "TQBR", "2024-04-01", 100.5, 101, 1]]
        }}).encode()
        row, = fetch_page("TCSG", 0)
        self.assertEqual(row["TRADINGSESSION"], "1")
        self.assertEqual(row["OPEN"], "100.5")

    @patch("tbank_news.csv_history.subprocess.check_output")
    def test_fallback_csv(self, curl):
        curl.side_effect = [b"<html>", page("TCSG", "2024-04-01").replace(b";", b",")]
        self.assertEqual(fetch_page("TCSG", 100)[0]["SECID"], "TCSG")
        self.assertIn("TCSG.csv?", curl.call_args.args[0][-1])

    @patch("tbank_news.csv_history.subprocess.check_output")
    def test_html_diagnostic(self, curl):
        curl.return_value = b"<html><title>Unavailable</title></html>"
        with self.assertRaisesRegex(ValueError, "start=100.*Unavailable"):
            fetch_page("TCSG", 100)
