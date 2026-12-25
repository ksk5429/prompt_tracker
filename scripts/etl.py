"""ETL orchestrator: sync raw data from ~/.claude, run all parsers, merge into unified CSVs."""
import shutil
import csv
import re
from datetime import datetime
from pathlib import Path
from collections import Counter, defaultdict

from derived_metrics import _unique

CLAUDE_DIR = Path.home() / ".claude"
PROJECT_DIR = Path(__file__).parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUT_DIR = PROJECT_DIR / "data" / "processed"

CONTAINER = "TREE_OF_THOUGHT"  # this folder holds many projects, each in its own folder


def sync_raw_data():
    """Copy data from ~/.claude to data/raw/ for local processing."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # stats-cache.json
    src = CLAUDE_DIR / "stats-cache.json"
    if src.exists():
        shutil.copy2(src, RAW_DIR / "stats_cache.json")
        print(f"[sync] copied stats-cache.json")

    # costs.jsonl
    src = CLAUDE_DIR / "metrics" / "costs.jsonl"
    if src.exists():
        shutil.copy2(src, RAW_DIR / "costs.jsonl")
        print(f"[sync] copied costs.jsonl")

    # session-data/*.tmp
    session_dir = RAW_DIR / "session_tmp"
    session_dir.mkdir(exist_ok=True)
    src_dir = CLAUDE_DIR / "session-data"
    if src_dir.exists():
        count = 0
        for f in src_dir.glob("*.tmp"):
            shutil.copy2(f, session_dir / f.name)
            count += 1
        print(f"[sync] copied {count} .tmp session files")

    # sessions-index.json from each project
    idx_dir = RAW_DIR / "sessions_index"
    idx_dir.mkdir(exist_ok=True)
    projects_dir = CLAUDE_DIR / "projects"
    if projects_dir.exists():
        count = 0
        for pdir in projects_dir.iterdir():
            if pdir.is_dir():
                idx = pdir / "sessions-index.json"
                if idx.exists():
                    shutil.copy2(idx, idx_dir / f"{pdir.name}.json")
                    count += 1
        print(f"[sync] copied {count} sessions-index.json files")


def folder(path):
    """The project of a session is the top folder it was started in, or the folder below CONTAINER."""
    parts = re.split(r"[\\/]+", path.strip("\\/"))[1:] or [path]
    if parts[0] == CONTAINER and len(parts) > 1:
        return parts[1]
    return "home folder" if parts[0] == "Users" else parts[0]


def merge_daily():
    """One row for each day: Claude Code's own statistics (to 20 February), then the session logs.

    The journals in session-data are not used. They hold running totals, once for each folder
    and day, so adding them up counts the same messages several times.
    """
    daily = {}

    # stats_cache_daily: all messages, sessions started, tool calls
    sc_path = OUT_DIR / "stats_cache_daily.csv"
    if sc_path.exists():
        with open(sc_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                daily[row["date"]] = {
                    "date": row["date"],
                    "message_count": int(row["message_count"]),
                    "session_count": int(row["session_count"]),
                    "tool_call_count": int(row["tool_call_count"]),
                    "source": "stats_cache",
                }

    # logs: prompts with text, sessions on the day they started, tool calls
    logs = defaultdict(lambda: {"message_count": 0, "session_count": 0, "tool_call_count": 0})
    for row in _unique("jsonl_messages.csv"):
        logs[row["timestamp"][:10]]["message_count"] += int(row["prompt_length"]) > 0
    for row in _unique("jsonl_session_meta.csv"):
        logs[row["first_timestamp"][:10]]["session_count"] += 1
    for row in _unique("jsonl_tool_calls.csv"):
        logs[row["timestamp"][:10]]["tool_call_count"] += 1
    for day, counts in logs.items():
        if day:
            daily.setdefault(day, {"date": day, **counts, "source": "logs"})

    rows = [daily[d] for d in sorted(daily)]
    fields = ["date", "message_count", "session_count", "tool_call_count", "source"]
    with open(OUT_DIR / "merged_daily.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[merge] wrote {len(rows)} rows to merged_daily.csv")


def merge_sessions():
    """Merge sessions_index (January, a part of the sessions) and the session logs into sessions.csv."""
    rows = []

    si_path = OUT_DIR / "sessions_index.csv"
    if si_path.exists():
        with open(si_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.append({
                    "session_id": row["session_id"],
                    "project": "home folder" if row["project"] == "Users" else row["project"],
                    "date": row["date"],
                    "duration_min": float(row["duration_min"] or 0),
                    "message_count": int(row["message_count"] or 0),
                    "source": "sessions_index",
                })

    prompts = Counter(row["session_id"] for row in _unique("jsonl_messages.csv") if int(row["prompt_length"]) > 0)
    for row in _unique("jsonl_session_meta.csv"):
        first = datetime.fromisoformat(row["first_timestamp"])
        last = datetime.fromisoformat(row["last_timestamp"] or row["first_timestamp"])  # empty: no answer came
        rows.append({
            "session_id": row["session_id"],
            "project": folder(row["cwd"]),
            "date": row["first_timestamp"][:10],
            "duration_min": round((last - first).total_seconds() / 60, 1),
            "message_count": prompts[row["session_id"]],
            "source": "logs",
        })

    rows.sort(key=lambda x: x["date"])
    fields = ["session_id", "project", "date", "duration_min", "message_count", "source"]
    with open(OUT_DIR / "sessions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[merge] wrote {len(rows)} rows to sessions.csv")


def merge_tokens():
    """Merge stats_cache_tokens + costs_clean into model_tokens.csv."""
    rows = []

    sc_path = OUT_DIR / "stats_cache_tokens.csv"
    if sc_path.exists():
        with open(sc_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.append({
                    "date": row["date"],
                    "model": row["model"],
                    "tokens": int(row["tokens"]),
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "source": "stats_cache",
                })

    cc_path = OUT_DIR / "costs_clean.csv"
    if cc_path.exists():
        with open(cc_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.append({
                    "date": row["date"],
                    "model": row["model"],
                    "tokens": int(row["input_tokens"]) + int(row["output_tokens"]),
                    "input_tokens": int(row["input_tokens"]),
                    "output_tokens": int(row["output_tokens"]),
                    "source": "costs",
                })

    rows.sort(key=lambda x: x["date"])
    fields = ["date", "model", "tokens", "input_tokens", "output_tokens", "source"]
    with open(OUT_DIR / "model_tokens.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[merge] wrote {len(rows)} rows to model_tokens.csv")


def main():
    print("=" * 60)
    print("Prompt Tracker ETL Pipeline")
    print("=" * 60)

    # Step 1: sync raw data
    print("\n--- Syncing raw data from ~/.claude ---")
    sync_raw_data()

    # Step 2: run individual ETL scripts
    print("\n--- Running ETL: stats_cache ---")
    from etl_stats_cache import run as run_stats
    run_stats(RAW_DIR)

    print("\n--- Running ETL: costs ---")
    from etl_costs import run as run_costs
    run_costs(RAW_DIR)

    print("\n--- Running ETL: session_tmp ---")
    from etl_session_tmp import run as run_tmp
    run_tmp(RAW_DIR / "session_tmp")

    print("\n--- Running ETL: sessions_index ---")
    from etl_sessions_index import run as run_idx
    run_idx(RAW_DIR / "sessions_index")

    # Step 3: deep JSONL extraction
    print("\n--- Running ETL: JSONL deep extraction ---")
    from etl_jsonl_deep import run as run_jsonl
    run_jsonl()

    # Step 4: merge
    print("\n--- Merging datasets ---")
    merge_daily()
    merge_sessions()
    merge_tokens()

    # Step 5: git correlation
    print("\n--- Running ETL: git correlation ---")
    from etl_git_correlate import run as run_git
    run_git()

    # Step 6: derived metrics
    print("\n--- Computing derived metrics ---")
    from derived_metrics import run as run_derived
    run_derived()

    print("\n" + "=" * 60)
    print("ETL complete! Processed CSVs in data/processed/")
    print("=" * 60)


if __name__ == "__main__":
    main()
