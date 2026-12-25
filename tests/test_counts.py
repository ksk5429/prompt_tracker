"""Every answer, session and model is counted once, and only the owner's commits count."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import derived_metrics  # noqa: E402
import generate_interactive as page  # noqa: E402

DATA = page.load_data()
CARDS = dict(page.compute_kpis(DATA))

# The first two lines are two parts of one answer
LOG = """session_id,project,timestamp,model,stop_reason,input_tokens,output_tokens,cache_read_tokens,cache_creation_tokens
a,P,2026-03-17T10:00:00Z,claude-opus-4-6,tool_use,3,200,1000,50
a,P,2026-03-17T10:00:02Z,claude-opus-4-6,tool_use,3,200,1000,50
a,P,2026-03-17T10:01:00Z,claude-opus-4-6,end_turn,1,200,1050,20
b,P,2026-03-17T10:02:00Z,claude-opus-4-6,end_turn,3,200,1000,50
"""


class Counts(unittest.TestCase):
    def test_an_answer_on_several_log_lines_counts_once(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "jsonl_tokens.csv").write_text(LOG, encoding="utf-8")
            with mock.patch.object(derived_metrics, "OUT_DIR", out):
                derived_metrics.compute_cache_efficiency()
                derived_metrics.compute_model_routing()
            for table in ("cache_efficiency.csv", "daily_model_detail.csv"):
                with open(out / table, encoding="utf-8") as f:
                    row = next(csv.DictReader(f))
                self.assertEqual((row["requests"], row["output_tokens"]), ("3", "600"), table)

    def test_the_token_card_covers_the_whole_period(self):
        later = DATA["cache_eff"]
        early = DATA["tokens"][DATA["tokens"]["date"] < later["date"].min()]
        total = early["tokens"].sum() + later["input_tokens"].sum() + later["output_tokens"].sum()
        self.assertEqual(CARDS["Tokens In + Out"], f"{total:,}")

    def test_the_cards_are_the_sums_of_the_charts(self):
        messages, _, sessions, calls = page.build_timeline_fig(DATA).data
        self.assertEqual(CARDS["Sessions"], f"{sum(sessions.y):,}")
        self.assertEqual(CARDS["Tool Calls"], f"{sum(calls.y):,}")
        parts = (CARDS["Messages to 20 Feb"], CARDS["Prompts from 17 Mar"])
        self.assertEqual(sum(int(n.replace(",", "")) for n in parts), sum(messages.y))

    def test_every_model_keeps_its_own_name(self):
        self.assertEqual([page.model_label(m) for m in (
            "claude-opus-4-5-20251101", "claude-opus-4-6", "claude-sonnet-4-20250514",
        )], ["Opus 4.5", "Opus 4.6", "Sonnet 4"])
        pie = next(t for t in page.build_models_fig(DATA).data if t.type == "pie")
        self.assertEqual(len(set(pie.labels)), len(DATA["models"]))

    def test_no_model_is_missing_in_the_token_charts(self):
        for figure, table in ((page.build_models_fig, "tokens"), (page.build_costs_fig, "daily_model_detail")):
            shown = {t.name for t in figure(DATA).data}
            self.assertLessEqual({page.model_label(m) for m in DATA[table]["model"]}, shown)

    def test_the_quality_score_counts_own_commits_only(self):
        table = pd.read_csv(ROOT / "data" / "processed" / "session_quality.csv")
        self.assertEqual(table["commits"].sum(), DATA["git_join"]["session_id"].notna().sum())


if __name__ == "__main__":
    unittest.main()
