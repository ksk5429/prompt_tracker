# Prompt Tracker

Interactive dashboard tracking Claude Code usage analytics.

**Live:** [ksk5429.github.io/prompt_tracker](https://ksk5429.github.io/prompt_tracker/)

## Status

| | |
|---|---|
| Stage | Paused. The data covers 6 January to 17 April 2026; nothing has been added since |
| Works today | The dashboard builds from the committed CSV files; 17 tests run before every build (25 Dec 2026, Python 3.12, pandas 3.1, plotly 7.3) |
| Corrected on 25 Dec 2026 | See [below](#corrected-on-25-december-2026). Numbers read from this page before that day should not be used |
| Not run | `etl.py`, because it reads the Claude Code logs of the machine it runs on |
| Last checked | 25 Dec 2026, by an AI agent; no person has checked this |

## Dashboard Tabs

| Tab | Content |
|-----|---------|
| Timeline | Messages, sessions started and tool calls per day |
| Sessions | Time from first to last message and messages per session, with their means over 14 days |
| Projects | Sessions by folder, in total and per week |
| Tools | Calls by tool, by category, and by tool and folder, from 17 March |
| Heatmaps | Tool calls per day and by day of the week; sessions by hour to 20 February |
| Models | Token usage by model and cache efficiency to 20 February, and one entry of 600 tokens from 31 March; later months are under Costs & Cache |
| Intelligence | Running total of tool calls, folders worked in, messages per session, prompts per hour |
| Flows | Most common tool-to-tool transitions, session opening patterns |
| Fingerprints | Sessions grouped by the tools they use |
| Costs & Cache | Cache hit rate, daily output tokens by model, cache reads and writes |
| Git Impact | My commits over time, commits matched to sessions, lines added |
| Quality | Session quality score, its components, prompt length |

## Data Sources

- `~/.claude/stats-cache.json`, the statistics of Claude Code: 6 January to 20 February 2026
- `~/.claude/projects/*/sessions-index.json`, its list of sessions: 7 January to 2 February 2026
- `~/.claude/projects/*/*.jsonl`, the session logs: 17 March to 17 April 2026
- `~/.claude/session-data/*.tmp`, journals written by a hook: kept as a table, not used on the page, because they hold running totals of a session, saved once for each folder and day
- `~/.claude/metrics/costs.jsonl`
- `git log` of the folders listed in `GIT_REPOS` in `scripts/etl_git_correlate.py`; set these to your own. The page counts only the commits of `OWN_AUTHORS` in `scripts/derived_metrics.py`

## How it counts

- **Tokens** are input plus output, without cache. Up to 20 February they come from Claude Code's own statistics, taken as they are; from 17 March to 17 April from the session logs, each answer once.
- **Messages** up to 20 February are all messages, from 17 March only prompts, that is, messages of the user with text; these include text that Claude Code adds itself. The two parts cannot be compared.
- **Tool calls** come from the statistics up to 20 February, and from 17 March on from the logs, each call once.
- **Sessions** are counted on the day they start. The folder is known for 131 of the 202.
- **Days** are UTC in the logs and local time in the statistics.
- **The gap:** messages, sessions, tool calls and tokens were not recorded between 21 February and 16 March; there the lines stop. Commits come from git and have no such gap.
- **Commits** that were rewritten on another branch count once.
- **Quality** is a home-made score (tool use, commits, prompt length). It says nothing about whether the work was right.

## Corrected on 25 December 2026

- Messages, sessions and durations of March and April were sums of running totals: 3,542 messages where the logs hold 1,036 for the same days. The page also left out 17 to 30 March. Both now come from the session logs.
- The Tools tab counted the journals that named a tool, not the calls: 61 for Bash, where the logs hold 7,198.
- The tokens of March and April were 1.9 times too high, because every log line of an answer repeats its token count.
- The cache hit rate was the plain mean of the days (95.4 %). It is now the share of all input tokens that came from the cache (98.6 %).
- 15 of my 120 commits were counted twice, and the quality score counted commits of other people.
- The token and session cards left out part of the period, Opus 4.5 and 4.6 were drawn as one model, and means and areas ran on over weeks without data.

## Local Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Run ETL (syncs from ~/.claude, generates CSVs)
cd scripts && python etl.py

# Recompute the derived tables from the log tables; needs no logs
python derived_metrics.py

# Generate dashboard
python generate_interactive.py

# Run the tests (from the top folder)
cd .. && python -m unittest discover tests
```

## Architecture

```
scripts/etl.py → data/processed/*.csv
scripts/derived_metrics.py → the tables computed from the log tables
scripts/generate_interactive.py → dashboard/interactive/index.html
```

GitHub Actions rebuilds the dashboard and deploys it to Pages when `data/` or `scripts/` changes on `main`.
