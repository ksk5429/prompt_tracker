# Prompt Tracker

Interactive dashboard tracking Claude Code usage analytics.

**Live:** [ksk5429.github.io/prompt_tracker](https://ksk5429.github.io/prompt_tracker/)

## Status

| | |
|---|---|
| Stage | Paused. The data covers 6 January to 18 April 2026; nothing has been added since |
| Works today | The dashboard builds from the committed CSV files (25 Dec 2026, Python 3.12, pandas 3.1, plotly 7.3) |
| Not run | `etl.py`, because it reads the Claude Code logs of the machine it runs on |
| Last checked | 25 Dec 2026, by an AI agent; no person has checked this |

## Dashboard Tabs

| Tab | Content |
|-----|---------|
| Timeline | Daily message volume, session count, duration |
| Sessions | Duration/message histograms, trends over time |
| Projects | Messages by project, stacked area, weekly breakdown |
| Tools | Top tools, category breakdown, tool x project heatmap |
| Heatmaps | Contribution calendar, hour-of-day, day-of-week |
| Models | Token usage by model, cache efficiency |
| Intelligence | Cumulative growth, project diversity, intensity |
| Flows | Most common tool-to-tool transitions, session opening patterns |
| Fingerprints | Sessions grouped by the tools they use |
| Costs & Cache | Cache hit rate, daily output tokens by model, cache reads and writes |
| Git Impact | My commits over time, commits matched to sessions, lines changed |
| Quality | Session quality score, its components, prompt length |

## Data Sources

- `~/.claude/stats-cache.json` (Jan-Feb 2026)
- `~/.claude/session-data/*.tmp` (Mar-Apr 2026)
- `~/.claude/projects/*/sessions-index.json`
- `~/.claude/projects/*/*.jsonl`
- `~/.claude/metrics/costs.jsonl`
- `git log` of the folders listed in `GIT_REPOS` in `scripts/etl_git_correlate.py`; set these to your own. The page counts only the commits of `OWN_AUTHORS` in `scripts/generate_interactive.py`

## Local Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Run ETL (syncs from ~/.claude, generates CSVs)
cd scripts && python etl.py

# Generate dashboard
python generate_interactive.py
```

## Architecture

```
scripts/etl.py          → data/processed/*.csv
scripts/generate_interactive.py → dashboard/interactive/index.html
```

GitHub Actions rebuilds the dashboard and deploys it to Pages when `data/` or `scripts/` changes on `main`.
