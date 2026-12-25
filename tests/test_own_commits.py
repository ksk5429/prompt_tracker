"""The commit numbers of the page count the owner's commits only.

One of the scanned folders is a clone of an open-source project, so the commit
table also holds the commits of its many other authors.
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import generate_interactive as page  # noqa: E402


class OwnCommits(unittest.TestCase):
    def test_other_authors_are_not_counted(self):
        table = pd.read_csv(ROOT / "data" / "processed" / "git_session_join.csv")
        own = table[table["commit_author"].isin(page.OWN_AUTHORS)]
        self.assertGreater(len(table), len(own))
        once = own.drop_duplicates(["repo", "commit_timestamp", "commit_subject"])
        self.assertEqual(len(page.load_data()["git_join"]), len(once))

    def test_the_card_shows_commits_that_belong_to_a_session(self):
        data = page.load_data()
        commits = data["git_join"]
        with_session = (commits["session_id"].str.len() > 0).sum()
        self.assertEqual(dict(page.compute_kpis(data))["Commits in Sessions"], str(with_session))


if __name__ == "__main__":
    unittest.main()
