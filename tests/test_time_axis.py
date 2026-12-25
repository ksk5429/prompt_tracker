"""Days and weeks without data must show as gaps, not as values.

The record has a gap from 20 February to 17 March 2026.
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import generate_interactive as page  # noqa: E402

DATA = page.load_data()


def average_line(fig):
    trace = next(t for t in fig.data if t.name == "7d avg")
    return pd.Series(list(trace.y), index=pd.to_datetime(list(trace.x)))


class TimeAxis(unittest.TestCase):
    def test_the_calendar_has_a_column_for_every_week(self):
        calendar = page.build_heatmap_fig(DATA).data[0]
        self.assertEqual(sorted(set(calendar.x)), list(range(max(calendar.x) + 1)))

    def test_a_column_of_the_calendar_is_one_week_from_monday_to_sunday(self):
        calendar = page.build_heatmap_fig(DATA).data[0]
        weeks = pd.Series(pd.to_datetime(list(calendar.text))).dt.strftime("%G-%V")
        self.assertEqual(weeks.groupby(list(calendar.x)).nunique().max(), 1)

    def test_no_average_where_nothing_was_recorded(self):
        line = average_line(page.build_timeline_fig(DATA))
        self.assertTrue(line["2026-03-01":"2026-03-16"].isna().all())
        self.assertGreater(line["2026-03-01":"2026-03-16"].size, 0)

    def test_days_without_a_commit_count_in_the_average(self):
        line = average_line(page.build_git_fig(DATA))
        dates = pd.to_datetime(DATA["git_join"]["commit_timestamp"].str[:10])
        last = dates.max()
        self.assertAlmostEqual(line[last], (dates > last - pd.Timedelta(days=7)).sum() / 7)


if __name__ == "__main__":
    unittest.main()
