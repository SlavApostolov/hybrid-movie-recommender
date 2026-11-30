"""Tests for src/fetch_plots.py (no network). Run with: python -m unittest discover tests"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.fetch_plots import credentials, fetch_overview, read_api_key


def session(status, body=None):
    response = mock.Mock(status_code=status, headers={"Retry-After": "0"})
    response.json.return_value = body or {}
    return mock.Mock(get=mock.Mock(return_value=response))


class TestKey(unittest.TestCase):
    def test_reads_env_file(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict("os.environ", {}, clear=True):
            env = Path(folder) / ".env"
            env.write_text("""# comment
TMDB_API_KEY="abc123"
""", encoding="utf-8")
            self.assertEqual(read_api_key(env), "abc123")
            env.write_text("TMDB_API_KEY=", encoding="utf-8")
            with self.assertRaises(SystemExit):
                read_api_key(env)

    def test_token_goes_in_a_header_and_short_key_in_params(self):
        self.assertIn("headers", credentials("eyJtoken"))
        self.assertEqual(credentials("abc"), {"params": {"api_key": "abc"}})


class TestFetchOverview(unittest.TestCase):
    def test_outcomes(self):
        self.assertEqual(fetch_overview(session(200, {"overview": "A plot."}), 1, {}), "A plot.")
        self.assertEqual(fetch_overview(session(404), 1, {}), "")
        self.assertIsNone(fetch_overview(session(500), 1, {}, attempts=2))  # retried later
        with self.assertRaises(SystemExit):
            fetch_overview(session(401), 1, {})


if __name__ == "__main__":
    unittest.main()
