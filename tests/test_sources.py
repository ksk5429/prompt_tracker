"""The page counts what the logs hold.

The session journals hold running totals, once for each folder and day. Adding them up
counted the same messages several times, and they do not know the days before 31 March.
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import derived_metrics  # noqa: E402
import etl  # noqa: E402
import generate_interactive as page  # noqa: E402

DATA = page.load_data()
FIGURES = {name: build(DATA) for name, build in vars(page).items() if name.startswith("build_") and name.endswith("_fig")}


def table(name):
    return pd.read_csv(ROOT / "data" / "processed" / name).drop_duplicates()


class Sources(unittest.TestCase):
    def test_days_and_sessions_are_those_of_the_logs(self):
        calls, messages, meta = (table(f"jsonl_{n}.csv") for n in ("tool_calls", "messages", "session_meta"))
        days = DATA["daily"][DATA["daily"]["source"] == "logs"]
        self.assertEqual(days["tool_call_count"].sum(), len(calls))
        self.assertEqual(days["message_count"].sum(), (messages["prompt_length"] > 0).sum())
        self.assertEqual(days["session_count"].sum(), len(meta))
        logged = set(calls["timestamp"].str[:10]) | set(messages["timestamp"].str[:10])
        self.assertLessEqual(logged, set(days["date"].dt.strftime("%Y-%m-%d")))
        sessions = DATA["sessions"]
        self.assertEqual(set(sessions.loc[sessions["source"] == "logs", "session_id"]), set(meta["session_id"]))

    def test_a_session_without_an_answer_is_counted(self):
        """Stopped before the first answer: the log has a prompt, but no time of a last answer."""
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(etl, "OUT_DIR", Path(folder)), \
                mock.patch.object(derived_metrics, "OUT_DIR", Path(folder)):
            (Path(folder) / "jsonl_messages.csv").write_text("session_id,prompt_length\ns1,12\n", encoding="utf-8")
            (Path(folder) / "jsonl_session_meta.csv").write_text(
                "session_id,cwd,first_timestamp,last_timestamp\ns1,,2026-05-01T10:00:00Z,\n", encoding="utf-8")
            etl.merge_sessions()
            session = pd.read_csv(Path(folder) / "sessions.csv").iloc[0]
        self.assertEqual((session["date"], session["duration_min"], session["message_count"]), ("2026-05-01", 0, 1))

    def test_the_tools_tab_shows_calls(self):
        calls = table("jsonl_tool_calls.csv")
        bars, pie, heatmap = FIGURES["build_tools_fig"].data
        self.assertEqual(dict(zip(bars.y, bars.x))["Bash"], (calls["tool_name"] == "Bash").sum())
        self.assertEqual(sum(pie.values), len(calls))
        self.assertNotIn("TREE", heatmap.x)  # the part of a folder name before the first hyphen

    def test_a_project_is_a_folder(self):
        self.assertEqual(
            [etl.folder(path) for path in (rf"x:\{etl.CONTAINER}\A\b\c", rf"x:\{etl.CONTAINER}", r"x:\B\c")],
            ["A", etl.CONTAINER, "B"])
        self.assertNotIn("Users", set(DATA["sessions"]["project"]))

    def test_a_rewritten_commit_counts_once(self):
        """git log --all lists the copies of a commit on other branches, too."""
        commit = ["repo", "commit_timestamp", "commit_subject"]
        self.assertFalse(DATA["git_join"].duplicated(commit).any())

    def test_no_line_runs_over_weeks_without_data(self):
        for name, figure in FIGURES.items():
            for trace in figure.data:
                if trace.type != "scatter" or "lines" not in (trace.mode or "lines"):
                    continue
                line = pd.Series(list(trace.y), index=pd.to_datetime(list(trace.x)), dtype=float)
                known = line.notna()
                steps = line.index.to_series().diff()[known & known.shift(fill_value=False)]
                self.assertLess(steps.max(), pd.Timedelta(days=15), f"{name}: {trace.name}")


if __name__ == "__main__":
    unittest.main()
