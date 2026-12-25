"""
Generate interactive Plotly HTML dashboard for Claude Code usage analytics.
Run: python scripts/generate_interactive.py
Outputs: dashboard/interactive/index.html
"""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio

from derived_metrics import COMMIT, OWN_AUTHORS

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "dashboard" / "interactive"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {
    "bg": "#0d1117", "card": "#161b22", "border": "#30363d",
    "text": "#c9d1d9", "dim": "#8b949e",
    "accent": "#58a6ff", "green": "#3fb950", "red": "#f85149",
    "orange": "#d29922", "purple": "#bc8cff", "pink": "#f778ba", "cyan": "#39d2c0",
}
SEQ = [COLORS["accent"], COLORS["green"], COLORS["red"],
       COLORS["orange"], COLORS["purple"], COLORS["pink"], COLORS["cyan"]]

LAYOUT_DEFAULTS = dict(
    paper_bgcolor=COLORS["bg"], plot_bgcolor=COLORS["card"],
    font=dict(color=COLORS["text"], family="Inter, -apple-system, sans-serif", size=12),
    hovermode="x unified",
    xaxis=dict(gridcolor=COLORS["border"], gridwidth=0.5),
    yaxis=dict(gridcolor=COLORS["border"], gridwidth=0.5),
    margin=dict(l=50, r=30, t=50, b=40),
)

# The grid colours above reach only the first panel of a figure, these reach all of them
pio.templates["dark_grid"] = go.layout.Template(layout=dict(
    xaxis=dict(LAYOUT_DEFAULTS["xaxis"], zerolinecolor=COLORS["border"]),
    yaxis=dict(LAYOUT_DEFAULTS["yaxis"], zerolinecolor=COLORS["border"]),
))
pio.templates.default = "plotly+dark_grid"

MODEL_COLORS = dict(zip(("Opus 4.5", "Sonnet 4.5", "Opus 4.6", "Sonnet 4.6", "Sonnet 4"), SEQ))


def model_label(model_id):
    """claude-opus-4-5-20251101 -> Opus 4.5"""
    family, *version = model_id.removeprefix("claude-").split("-")
    return f"{family.title()} {'.'.join(v for v in version if len(v) < 8)}"


# Messages per session are counted in two ways that cannot be compared
SESSION_SOURCES = {"sessions_index": ("7 Jan to 2 Feb: index of Claude Code", SEQ[0]),
                   "logs": ("From 17 March: prompts in the logs", SEQ[1])}


def named(projects, all_projects):
    """The six folders with the most sessions by name, the rest together."""
    return projects.where(projects.isin(all_projects.value_counts().index[:6]), "other folders")


def mean_14d(sessions, column):
    """Mean of the last 14 days, as a line that stops where the record stops."""
    parts = []
    for _, part in sessions.sort_values("date").groupby("source", sort=False):
        line = part.set_index("date")[column].rolling("14D").mean()
        line = line[~line.index.duplicated(keep="last")]
        line.loc[line.index.max() + pd.Timedelta(days=1)] = np.nan
        parts.append(line)
    return pd.concat(parts)


def fig_to_div(fig, div_id):
    return pio.to_html(fig, full_html=False, include_plotlyjs=False, div_id=div_id,
                       config={"displayModeBar": True, "responsive": True,
                               "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                               "displaylogo": False})


# ── Load data ──────────────────────────────────────────────
def load_data():
    data = {}

    # merged daily
    p = PROCESSED / "merged_daily.csv"
    if p.exists():
        df = pd.read_csv(p, parse_dates=["date"])
        data["daily"] = df
    else:
        data["daily"] = pd.DataFrame()

    # sessions
    p = PROCESSED / "sessions.csv"
    if p.exists():
        df = pd.read_csv(p)
        df["date"] = pd.to_datetime(df["date"])
        data["sessions"] = df
    else:
        data["sessions"] = pd.DataFrame()

    # tool calls, one row for each call in the logs
    p = PROCESSED / "jsonl_tool_calls.csv"
    if p.exists():
        calls = pd.read_csv(p).drop_duplicates()
        folders = data["sessions"].drop_duplicates("session_id").set_index("session_id")["project"]
        data["tools"] = calls.assign(project=named(calls["session_id"].map(folders), folders))
    else:
        data["tools"] = pd.DataFrame()

    # model tokens
    p = PROCESSED / "model_tokens.csv"
    if p.exists():
        df = pd.read_csv(p, parse_dates=["date"])
        data["tokens"] = df
    else:
        data["tokens"] = pd.DataFrame()

    # stats cache hours
    p = PROCESSED / "stats_cache_hours.csv"
    if p.exists():
        data["hours"] = pd.read_csv(p)
    else:
        data["hours"] = pd.DataFrame()

    # stats cache models
    p = PROCESSED / "stats_cache_models.csv"
    if p.exists():
        data["models"] = pd.read_csv(p)
    else:
        data["models"] = pd.DataFrame()

    # ── Tier 2 data ──
    for name, fname in [
        ("fingerprints", "session_fingerprints.csv"),
        ("cache_eff", "cache_efficiency.csv"),
        ("prompt_analysis", "prompt_analysis.csv"),
        ("tool_bigrams", "tool_bigrams.csv"),
        ("session_quality", "session_quality.csv"),
        ("git_join", "git_session_join.csv"),
        ("session_sequences", "session_sequences.csv"),
        ("daily_model_detail", "daily_model_detail.csv"),
    ]:
        p = PROCESSED / fname
        if p.exists():
            df = pd.read_csv(p)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
            if name == "git_join":
                df = df[df["commit_author"].isin(OWN_AUTHORS)].drop_duplicates(list(COMMIT))
            data[name] = df
        else:
            data[name] = pd.DataFrame()

    return data


# ── KPI computation ────────────────────────────────────────
def compute_kpis(data):
    daily = data["daily"]
    sessions = data["sessions"]

    total_sessions = total_calls = total_msgs = total_prompts = 0
    if len(daily):
        total_sessions = int(daily["session_count"].sum())
        total_calls = int(daily["tool_call_count"].sum())
        in_logs = daily["source"] == "logs"
        total_msgs = int(daily.loc[~in_logs, "message_count"].sum())
        total_prompts = int(daily.loc[in_logs, "message_count"].sum())

    # input + output: Claude Code's own statistics first, then the session logs
    tokens_df = data.get("tokens", pd.DataFrame())
    logs = data.get("cache_eff", pd.DataFrame())
    total_tokens = 0
    if len(logs):
        total_tokens = int(logs["input_tokens"].sum() + logs["output_tokens"].sum())
        tokens_df = tokens_df[tokens_df["date"] < logs["date"].min()] if len(tokens_df) else tokens_df
    if len(tokens_df):
        total_tokens += int(tokens_df["tokens"].sum())

    # the median, because a session can stay open for days
    span = sessions["duration_min"].median() if len(sessions) else 0

    # longest streak
    streak = 0
    if len(daily):
        dates = sorted(daily["date"].dropna().dt.date.unique())
        if dates:
            current_streak = 1
            max_streak = 1
            for i in range(1, len(dates)):
                if (dates[i] - dates[i-1]).days == 1:
                    current_streak += 1
                    max_streak = max(max_streak, current_streak)
                else:
                    current_streak = 1
            streak = max_streak

    top_project = sessions["project"].value_counts().idxmax() if len(sessions) else "N/A"

    # share of all input tokens that came from the cache
    cache_eff = data.get("cache_eff", pd.DataFrame())
    cache_hit = "N/A"
    if not cache_eff.empty:
        cache_hit = f"{cache_eff['cache_read_tokens'].sum() / cache_eff['total_input_tokens'].sum():.1%}"

    # git commits matched
    git_join = data.get("git_join", pd.DataFrame())
    commits_matched = 0
    if not git_join.empty:
        commits_matched = int(git_join["session_id"].notna().sum())

    # avg quality
    quality = data.get("session_quality", pd.DataFrame())
    avg_quality = "N/A"
    if not quality.empty:
        avg_quality = f"{quality['quality_score'].mean():.1f}"

    return [
        ("Sessions", f"{total_sessions:,}"),
        ("Tool Calls", f"{total_calls:,}"),
        ("Tokens In + Out", f"{total_tokens:,.0f}"),
        ("Messages to 20 Feb", f"{total_msgs:,}"),
        ("Prompts from 17 Mar", f"{total_prompts:,}"),
        ("Median Session Span", f"{span:.0f} min"),
        ("Longest Streak", f"{streak} days"),
        ("Cache Hit Rate", cache_hit),
        ("Commits in Sessions", f"{commits_matched}"),
        (f"Mean Quality of {len(quality)} Sessions", avg_quality),
        ("Folder with Most Sessions", top_project),
    ]


# ── Tab 1: Timeline ───────────────────────────────────────
def build_timeline_fig(data):
    df = data["daily"]
    if df.empty:
        return go.Figure().update_layout(title="No daily data", **LAYOUT_DEFAULTS)

    fig = make_subplots(rows=3, cols=1,
                        subplot_titles=("Messages per Day (to 20 Feb all messages, from 17 Mar only prompts)",
                                        "Sessions Started per Day", "Tool Calls per Day"),
                        vertical_spacing=0.08, shared_xaxes=True)

    # messages bar + 7d rolling
    fig.add_trace(go.Bar(x=df["date"], y=df["message_count"], name="Messages",
                         marker_color=SEQ[0], opacity=0.4), row=1, col=1)
    # mean of the recorded days among the last 7 calendar days; no line where nothing was recorded
    roll = df.set_index("date")["message_count"].asfreq("D").rolling(7, min_periods=3).mean()
    fig.add_trace(go.Scatter(x=roll.index, y=roll, name="7d avg",
                             line=dict(color=SEQ[0], width=3)), row=1, col=1)

    # sessions bar
    fig.add_trace(go.Bar(x=df["date"], y=df["session_count"], name="Sessions",
                         marker_color=SEQ[1], opacity=0.6), row=2, col=1)

    # tool calls: the one measure that both parts hold
    fig.add_trace(go.Bar(x=df["date"], y=df["tool_call_count"], name="Tool calls",
                         marker_color=SEQ[3], opacity=0.5), row=3, col=1)

    # data source boundary annotation
    sc = df[df["source"] == "stats_cache"]
    st = df[df["source"] == "logs"]
    if len(sc) and len(st):
        boundary = sc["date"].max()
        boundary_str = boundary.strftime("%Y-%m-%d")
        for i in range(1, 4):
            fig.add_shape(type="line", x0=boundary_str, x1=boundary_str,
                          y0=0, y1=1, yref=f"y{'' if i==1 else i} domain",
                          xref=f"x{'' if i==1 else i}",
                          line=dict(dash="dash", color=COLORS["dim"], width=1),
                          row=i, col=1)
        fig.add_annotation(x=boundary_str, y=1, yref="y domain",
                           text="← all messages | only prompts →", showarrow=False,
                           font=dict(color=COLORS["dim"], size=10))

    fig.update_layout(height=800, showlegend=True,
                      legend=dict(orientation="h", y=1.02), **LAYOUT_DEFAULTS)
    return fig


# ── Tab 2: Sessions ───────────────────────────────────────
def add_messages_per_session(fig, sessions, row, col):
    for source, (label, color) in SESSION_SOURCES.items():
        part = sessions[sessions["source"] == source]
        fig.add_trace(go.Scatter(x=part["date"], y=part["message_count"], name=label, showlegend=False,
                                 mode="markers", marker=dict(color=color, size=5, opacity=0.6)),
                      row=row, col=col)
    roll = mean_14d(sessions, "message_count")
    fig.add_trace(go.Scatter(x=roll.index, y=roll.values, name="14d mean", showlegend=False,
                             line=dict(color=SEQ[2], width=3)), row=row, col=col)


def build_sessions_fig(data):
    df = data["sessions"]
    if df.empty:
        return go.Figure().update_layout(title="No session data", **LAYOUT_DEFAULTS)

    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=("Session Span, First to Last Message (minutes)",
                                        "Messages per Session",
                                        "Session Span Over Time (minutes)",
                                        "Messages per Session Over Time"),
                        vertical_spacing=0.12, horizontal_spacing=0.08)

    valid_dur = df[df["duration_min"] > 0]["duration_min"]

    # histogram: duration
    fig.add_trace(go.Histogram(x=valid_dur, nbinsx=30, name="Duration",
                               marker_color=COLORS["dim"], opacity=0.7, showlegend=False), row=1, col=1)

    # histogram: messages
    for source, (label, color) in SESSION_SOURCES.items():
        counts = df.loc[(df["source"] == source) & (df["message_count"] > 0), "message_count"]
        fig.add_trace(go.Histogram(x=counts, xbins=dict(start=0, size=10), name=label,
                                   marker_color=color, opacity=0.7), row=1, col=2)

    # scatter: duration over time
    valid = df[df["duration_min"] > 0].copy()
    if len(valid):
        fig.add_trace(go.Scatter(x=valid["date"], y=valid["duration_min"],
                                 mode="markers", name="Span", showlegend=False,
                                 marker=dict(color=COLORS["dim"], size=5, opacity=0.6)),
                      row=2, col=1)
        roll = mean_14d(valid, "duration_min")
        fig.add_trace(go.Scatter(x=roll.index, y=roll.values, name="14d mean",
                                 line=dict(color=SEQ[2], width=3)), row=2, col=1)

    # scatter: messages over time
    valid = df[df["message_count"] > 0].copy()
    if len(valid):
        add_messages_per_session(fig, valid, row=2, col=2)

    fig.update_layout(height=700, barmode="overlay", legend=dict(orientation="h", y=1.1), **LAYOUT_DEFAULTS)
    return fig


# ── Tab 3: Projects ───────────────────────────────────────
def build_projects_fig(data):
    sessions = data["sessions"]
    if sessions.empty:
        return go.Figure().update_layout(title="No session data", **LAYOUT_DEFAULTS)

    fig = make_subplots(rows=2, cols=1,
                        subplot_titles=(f"Sessions by Folder ({len(sessions)} of "
                                        f"{data['daily']['session_count'].sum()} sessions; "
                                        "the folder of the others is not recorded)",
                                        "Sessions per Week and Folder"),
                        vertical_spacing=0.12)

    # every folder keeps its colour in both charts
    folder = named(sessions["project"], sessions["project"])
    by_folder = folder.value_counts(ascending=True)
    colors = dict(zip(by_folder.index[::-1], SEQ))
    fig.add_trace(go.Bar(x=by_folder.values, y=by_folder.index, orientation="h",
                         name="Sessions", showlegend=False,
                         marker_color=[colors[p] for p in by_folder.index]), row=1, col=1)

    # bars, because an area would fill the weeks without data
    week = sessions["date"].dt.to_period("W").dt.start_time
    weekly = sessions.groupby([week, folder]).size().unstack(fill_value=0)
    for name, color in colors.items():
        fig.add_trace(go.Bar(x=weekly.index, y=weekly[name], name=name, marker_color=color), row=2, col=1)

    fig.update_layout(height=750, barmode="stack", **LAYOUT_DEFAULTS)
    return fig


# ── Tab 4: Tools ──────────────────────────────────────────
def build_tools_fig(data):
    tools = data["tools"]
    if tools.empty:
        return go.Figure().update_layout(title="No tool data", **LAYOUT_DEFAULTS)

    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=("Top 20 Tools by Calls (17 Mar to 17 Apr 2026)",
                                        "Calls by Category",
                                        "Calls by Tool and Folder", ""),
                        specs=[[{}, {"type": "pie"}], [{"colspan": 2}, None]],
                        vertical_spacing=0.12, horizontal_spacing=0.08)

    # top 20 bar
    tool_counts = tools["tool_name"].value_counts().head(20).sort_values()
    colors = [SEQ[i % len(SEQ)] for i in range(len(tool_counts))]
    fig.add_trace(go.Bar(x=tool_counts.values, y=tool_counts.index, orientation="h",
                         name="Calls", marker_color=colors), row=1, col=1)

    # category breakdown
    categories = {
        "Read": "File Ops", "Write": "File Ops", "Edit": "File Ops", "Glob": "File Ops",
        "Grep": "Search", "Agent": "Orchestration", "Bash": "Shell",
        "TodoWrite": "Planning", "ToolSearch": "Planning",
        "WebFetch": "Web", "WebSearch": "Web",
    }
    tools_cat = tools.copy()
    tools_cat["category"] = tools_cat["tool_name"].map(categories).fillna("Other")
    cat_counts = tools_cat["category"].value_counts()
    fig.add_trace(go.Pie(labels=cat_counts.index, values=cat_counts.values,
                         marker=dict(colors=SEQ[:len(cat_counts)]),
                         hole=0.4, textinfo="label+percent"), row=1, col=2)

    # heatmap: tool x project
    top_tools = tools["tool_name"].value_counts().head(10).index.tolist()
    top_projs = tools["project"].value_counts().head(8).index.tolist()
    filt = tools[tools["tool_name"].isin(top_tools) & tools["project"].isin(top_projs)]
    pivot = filt.groupby(["tool_name", "project"]).size().unstack(fill_value=0)
    if not pivot.empty:
        fig.add_trace(go.Heatmap(z=pivot.values, x=pivot.columns.tolist(),
                                 y=pivot.index.tolist(),
                                 colorscale="Blues", showscale=True), row=2, col=1)

    fig.update_layout(height=850, showlegend=False, **LAYOUT_DEFAULTS)
    return fig


# ── Tab 5: Heatmaps ──────────────────────────────────────
def build_heatmap_fig(data):
    daily = data["daily"]
    hours = data.get("hours", pd.DataFrame())

    fig = make_subplots(rows=3, cols=1,
                        subplot_titles=("Tool Calls per Day",
                                        "Sessions Started by Hour (to 20 Feb)",
                                        "Tool Calls by Day of the Week"),
                        vertical_spacing=0.1)

    # GitHub contribution calendar
    if not daily.empty:
        # every day, because a heatmap stretches its cells over missing weeks
        df = daily.set_index("date").asfreq("D").reset_index()
        df["dow"] = df["date"].dt.day_of_week  # 0=Mon
        df["week"] = df["date"].dt.isocalendar().week.astype(int)
        # weeks since the first Monday
        first = df["date"].min()
        df["week_offset"] = (df["date"] - first).dt.days + first.day_of_week
        df["week_offset"] //= 7
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

        fig.add_trace(go.Heatmap(
            x=df["week_offset"], y=df["dow"],
            z=df["tool_call_count"],
            colorscale=[[0, "#161b22"], [0.25, "#0e4429"], [0.5, "#006d32"],
                        [0.75, "#26a641"], [1.0, "#39d353"]],
            showscale=True, colorbar=dict(title="calls", len=0.25, y=0.88),
            hovertemplate="Week %{x}<br>%{text}<br>Tool calls: %{z}<extra></extra>",
            text=[d.strftime("%Y-%m-%d") for d in df["date"]],
        ), row=1, col=1)
        fig.update_yaxes(tickvals=list(range(7)), ticktext=day_names, row=1, col=1)

    # hour of day
    if not hours.empty:
        all_hours = pd.DataFrame({"hour": range(24)})
        hours_full = all_hours.merge(hours, on="hour", how="left").fillna(0)
        fig.add_trace(go.Bar(x=hours_full["hour"], y=hours_full["count"],
                             name="Sessions started",
                             marker_color=[SEQ[0] if 9 <= h <= 22 else COLORS["dim"]
                                          for h in hours_full["hour"]]),
                      row=2, col=1)
        fig.update_xaxes(tickvals=list(range(24)),
                         ticktext=[f"{h:02d}" for h in range(24)], row=2, col=1)

    # day of week
    if not daily.empty:
        df = daily.copy()
        df["dow"] = df["date"].dt.day_of_week
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        dow_calls = df.groupby("dow")["tool_call_count"].sum()
        dow_full = pd.Series(0, index=range(7))
        dow_full.update(dow_calls)
        fig.add_trace(go.Bar(x=[day_names[i] for i in range(7)],
                             y=dow_full.values,
                             name="Tool calls",
                             marker_color=[SEQ[1] if i < 5 else SEQ[2] for i in range(7)]),
                      row=3, col=1)

    fig.update_layout(height=900, showlegend=False, **LAYOUT_DEFAULTS)
    return fig


# ── Tab 6: Models ─────────────────────────────────────────
def build_models_fig(data):
    tokens = data.get("tokens", pd.DataFrame())
    models = data.get("models", pd.DataFrame())
    # the table of models comes from Claude Code's own statistics, which end earlier than the logs
    until = ""
    if not tokens.empty:
        until = f" (to {tokens.loc[tokens['source'] == 'stats_cache', 'date'].max():%d %b %Y})"

    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=("Tokens by Model Over Time",
                                        f"Total Tokens by Model{until}",
                                        f"Cache Efficiency by Model{until}", ""),
                        specs=[[{}, {"type": "pie"}], [{"colspan": 2}, None]],
                        vertical_spacing=0.12, horizontal_spacing=0.08)

    # tokens over time
    if not tokens.empty:
        for model_id, subset in tokens.groupby("model"):
            label = model_label(model_id)
            fig.add_trace(go.Bar(x=subset["date"], y=subset["tokens"], name=label,
                                 marker_color=MODEL_COLORS.get(label, COLORS["dim"]), opacity=0.7),
                          row=1, col=1)
        fig.update_layout(barmode="stack")

    # pie: total tokens by model
    if not models.empty:
        totals = models["input_tokens"] + models["output_tokens"]
        labels = models["model"].map(model_label).tolist()
        fig.add_trace(go.Pie(labels=labels, values=totals.values,
                             marker=dict(colors=[MODEL_COLORS.get(m, COLORS["dim"]) for m in labels]),
                             hole=0.4, textinfo="label+percent"), row=1, col=2)

    # cache efficiency
    if not models.empty:
        fig.add_trace(go.Bar(
            x=models["model"].map(model_label),
            y=models["cache_read_tokens"],
            name="Cache Read", marker_color=SEQ[1], opacity=0.7,
        ), row=2, col=1)
        fig.add_trace(go.Bar(
            x=models["model"].map(model_label),
            y=models["cache_creation_tokens"],
            name="Cache Write", marker_color=SEQ[3], opacity=0.7,
        ), row=2, col=1)

    fig.update_layout(height=700, **LAYOUT_DEFAULTS)
    return fig


# ── Tab 7: Intelligence ───────────────────────────────────
def build_intelligence_fig(data):
    daily = data["daily"]
    sessions = data["sessions"]

    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=("Tool Calls, Running Total",
                                        "Folders Worked In (last 14 days)",
                                        "Messages per Session Over Time",
                                        "Prompts per Hour of Session Span (from 17 Mar)"),
                        vertical_spacing=0.12, horizontal_spacing=0.08)

    # cumulative
    if not daily.empty:
        calls = daily.set_index("date")["tool_call_count"].asfreq("D")
        # no line where nothing was recorded for more than a week
        total = calls.fillna(0).cumsum().where(calls.ffill(limit=7).notna())
        fig.add_trace(go.Scatter(x=total.index, y=total, name="Running total",
                                 line=dict(color=SEQ[0], width=2)), row=1, col=1)

    # project diversity
    if not sessions.empty:
        days = pd.date_range(sessions["date"].min(), sessions["date"].max())
        folders = [sessions.loc[sessions["date"].between(d - pd.Timedelta(days=13), d), "project"].nunique()
                   for d in days]
        fig.add_trace(go.Scatter(x=days, y=[n or None for n in folders],
                                 name="Folders (14d)",
                                 line=dict(color=SEQ[4], width=2)),
                      row=1, col=2)

    # messages per session trend
    if not sessions.empty:
        valid = sessions[sessions["message_count"] > 0]
        if len(valid):
            add_messages_per_session(fig, valid, row=2, col=1)

    # session intensity
    if not sessions.empty:
        valid = sessions[(sessions["source"] == "logs") & (sessions["duration_min"] > 0)
                         & (sessions["message_count"] > 0)].copy()
        if len(valid):
            valid["intensity"] = valid["message_count"] / valid["duration_min"] * 60
            fig.add_trace(go.Histogram(x=valid["intensity"], nbinsx=25,
                                       name="prompts/h",
                                       marker_color=SEQ[3], opacity=0.7),
                          row=2, col=2)

    fig.update_layout(height=700, showlegend=False, **LAYOUT_DEFAULTS)
    return fig


# ── Tab 8: Flows (Sankey + tool bigrams) ──────────────────
def build_flows_fig(data):
    bigrams = data.get("tool_bigrams", pd.DataFrame())
    sequences = data.get("session_sequences", pd.DataFrame())

    fig = make_subplots(rows=2, cols=1,
                        subplot_titles=("Top Tool Transitions (Sankey)",
                                        "Session Opening Patterns"),
                        vertical_spacing=0.12,
                        specs=[[{"type": "sankey"}], [{"type": "xy"}]])

    if not bigrams.empty:
        top = bigrams.head(40)
        all_tools = list(set(top["from_tool"].tolist() + top["to_tool"].tolist()))
        tool_idx = {t: i for i, t in enumerate(all_tools)}
        fig.add_trace(go.Sankey(
            node=dict(label=all_tools,
                      color=[SEQ[i % len(SEQ)] for i in range(len(all_tools))],
                      pad=15, thickness=20),
            link=dict(source=[tool_idx[t] for t in top["from_tool"]],
                      target=[tool_idx[t] for t in top["to_tool"]],
                      value=top["count"].tolist(),
                      color="rgba(88,166,255,0.2)"),
        ), row=1, col=1)

    # opener patterns
    if not sequences.empty:
        openers = sequences["opener_pattern"].value_counts().head(15).sort_values()
        fig.add_trace(go.Bar(x=openers.values, y=openers.index, orientation="h",
                             marker_color=SEQ[1], name="Frequency"), row=2, col=1)

    fig.update_layout(height=900, showlegend=False, **LAYOUT_DEFAULTS)
    return fig


# ── Tab 9: Fingerprints ───────────────────────────────────
def build_fingerprints_fig(data):
    fp = data.get("fingerprints", pd.DataFrame())
    if fp.empty:
        return go.Figure().update_layout(title="No fingerprint data", **LAYOUT_DEFAULTS)

    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=("Session Types Distribution",
                                        "Tool Calls of a Session by Kind (mean share, %)",
                                        "Tool Calls vs Unique Tools",
                                        "Session Type Over Time"),
                        specs=[[{"type": "pie"}, {}], [{}, {}]],
                        vertical_spacing=0.12, horizontal_spacing=0.08)

    # pie: session types
    type_counts = fp["session_type"].value_counts()
    type_colors = {"coding": SEQ[0], "research": SEQ[1], "devops": SEQ[2],
                   "orchestration": SEQ[3], "mixed": SEQ[4], "web_research": SEQ[5]}
    colors = [type_colors.get(t, COLORS["dim"]) for t in type_counts.index]
    fig.add_trace(go.Pie(labels=type_counts.index, values=type_counts.values,
                         marker=dict(colors=colors), hole=0.4,
                         textinfo="label+percent"), row=1, col=1)

    # one bar for each type: the shares of one type add up, those of different types do not
    pct_cols = ["read_pct", "write_pct", "shell_pct", "orchestrate_pct", "web_pct"]
    type_means = fp.groupby("session_type")[pct_cols].mean()
    for col, color in zip(pct_cols, SEQ):
        name = col.removesuffix("_pct")
        fig.add_trace(go.Bar(x=type_means.index, y=type_means[col], name=name, text=name, showlegend=False,
                             textposition="inside", marker_color=color), row=1, col=2)

    # scatter: total_tool_calls vs unique_tools
    for stype in fp["session_type"].unique():
        subset = fp[fp["session_type"] == stype]
        fig.add_trace(go.Scatter(x=subset["total_tool_calls"], y=subset["unique_tools"],
                                 mode="markers", name=stype,
                                 marker=dict(color=type_colors.get(stype, COLORS["dim"]),
                                           size=8, opacity=0.6)),
                      row=2, col=1)

    # session type over time (needs quality data for dates)
    quality = data.get("session_quality", pd.DataFrame())
    if not quality.empty and "session_type" in quality.columns:
        qdf = quality.dropna(subset=["date"]).copy()
        qdf["week"] = qdf["date"].dt.to_period("W").dt.start_time
        weekly_types = qdf.groupby(["week", "session_type"]).size().unstack(fill_value=0)
        for i, col in enumerate(weekly_types.columns):
            fig.add_trace(go.Bar(x=weekly_types.index, y=weekly_types[col],
                                 name=col, marker_color=type_colors.get(col, SEQ[i]),
                                 showlegend=False), row=2, col=2)
        fig.update_layout(barmode="stack")

    fig.update_layout(height=800, **LAYOUT_DEFAULTS)
    return fig


# ── Tab 10: Costs & Cache ─────────────────────────────────
def build_costs_fig(data):
    cache_eff = data.get("cache_eff", pd.DataFrame())
    daily_model = data.get("daily_model_detail", pd.DataFrame())

    fig = make_subplots(rows=3, cols=1,
                        subplot_titles=("Cache Hit Rate Over Time",
                                        "Daily Output Tokens by Model",
                                        "Cache Read vs Creation Tokens"),
                        vertical_spacing=0.08, shared_xaxes=True)

    # cache hit rate
    if not cache_eff.empty:
        fig.add_trace(go.Scatter(x=cache_eff["date"], y=cache_eff["cache_hit_rate"],
                                 name="Hit Rate %", fill="tozeroy",
                                 fillcolor="rgba(63,185,80,0.15)",
                                 line=dict(color=SEQ[1], width=2)), row=1, col=1)
        fig.add_hline(y=90, line_dash="dash", line_color=COLORS["dim"],
                      annotation_text="90% target", row=1, col=1)

    # daily output tokens by model
    if not daily_model.empty:
        for model_id, subset in daily_model.groupby("model"):
            label = model_label(model_id)
            fig.add_trace(go.Bar(x=subset["date"], y=subset["output_tokens"], name=label,
                                 marker_color=MODEL_COLORS.get(label, COLORS["dim"]), opacity=0.7),
                          row=2, col=1)

    # cache read vs creation
    if not cache_eff.empty:
        fig.add_trace(go.Bar(x=cache_eff["date"], y=cache_eff["cache_read_tokens"],
                             name="Cache Read", marker_color=SEQ[1], opacity=0.6), row=3, col=1)
        fig.add_trace(go.Bar(x=cache_eff["date"], y=cache_eff["cache_creation_tokens"],
                             name="Cache Write", marker_color=SEQ[3], opacity=0.6), row=3, col=1)

    fig.update_layout(height=900, barmode="stack", **LAYOUT_DEFAULTS)
    return fig


# ── Tab 11: Git Impact ────────────────────────────────────
def build_git_fig(data):
    git = data.get("git_join", pd.DataFrame())
    quality = data.get("session_quality", pd.DataFrame())

    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=("Commits Over Time",
                                        "Session-Matched vs Unmatched Commits",
                                        "Lines Added per Session (matched only)",
                                        "Lines Added by Repository (generated files included)"),
                        vertical_spacing=0.12, horizontal_spacing=0.08)

    if not git.empty:
        git_dated = git.copy()
        git_dated["date"] = pd.to_datetime(git_dated["commit_timestamp"].str[:10], errors="coerce")

        # commits over time
        daily_commits = git_dated.groupby("date").size()
        fig.add_trace(go.Bar(x=daily_commits.index, y=daily_commits.values,
                             name="Commits", marker_color=SEQ[0], opacity=0.6), row=1, col=1)
        if len(daily_commits) > 7:
            roll = daily_commits.asfreq("D", fill_value=0).rolling(7, min_periods=3).mean()
            fig.add_trace(go.Scatter(x=roll.index, y=roll.values, name="7d avg",
                                     line=dict(color=SEQ[0], width=3)), row=1, col=1)

        # matched vs unmatched
        matched = git["session_id"].notna().sum()
        unmatched = git["session_id"].isna().sum()
        fig.add_trace(go.Bar(x=["Matched to Session", "No Session"],
                             y=[matched, unmatched],
                             marker_color=[SEQ[1], SEQ[2]]), row=1, col=2)

        # lines changed per matched session
        matched_df = git[git["session_id"].notna()].copy()
        if not matched_df.empty:
            session_lines = matched_df.groupby("session_id").agg(
                additions=("additions", "sum"),
                deletions=("deletions", "sum"),
            ).reset_index()
            fig.add_trace(go.Histogram(x=session_lines["additions"], nbinsx=25,
                                       name="Additions", marker_color=SEQ[1], opacity=0.7),
                          row=2, col=1)

        # additions by repo
        repo_adds = git.groupby("repo")["additions"].sum().sort_values()
        fig.add_trace(go.Bar(x=repo_adds.values, y=repo_adds.index, orientation="h",
                             marker_color=SEQ[4], name="Additions"), row=2, col=2)

    fig.update_layout(height=750, showlegend=False, **LAYOUT_DEFAULTS)
    return fig


# ── Tab 12: Quality & Prompts ─────────────────────────────
def build_quality_fig(data):
    quality = data.get("session_quality", pd.DataFrame())
    prompts = data.get("prompt_analysis", pd.DataFrame())

    fig = make_subplots(rows=3, cols=2,
                        subplot_titles=("Session Quality Score Over Time",
                                        "Quality Score Distribution",
                                        "Quality by Component (the 20 best sessions)",
                                        "Quality by Session Type",
                                        "Characters per Prompt (daily mean)",
                                        "Words per Prompt (daily mean)"),
                        vertical_spacing=0.08, horizontal_spacing=0.08)

    if not quality.empty:
        qdf = quality.dropna(subset=["date"]).sort_values("date")

        # quality over time
        fig.add_trace(go.Scatter(x=qdf["date"], y=qdf["quality_score"],
                                 mode="markers", name="Quality",
                                 marker=dict(color=qdf["quality_score"],
                                           colorscale="RdYlGn", size=8,
                                           cmin=0, cmax=80, opacity=0.7)),
                      row=1, col=1)
        if len(qdf) >= 5:
            roll = qdf.set_index("date")["quality_score"].rolling("14D").mean()
            fig.add_trace(go.Scatter(x=roll.index, y=roll.values, name="14d avg",
                                     line=dict(color=COLORS["accent"], width=3)),
                          row=1, col=1)

        # histogram
        fig.add_trace(go.Histogram(x=qdf["quality_score"], nbinsx=20,
                                   marker_color=SEQ[0], opacity=0.7, name="Score"),
                      row=1, col=2)

        # breakdown stacked bar (sample top 20 sessions)
        top20 = qdf.nlargest(20, "quality_score")
        for col_name, color, label in [
            ("output_score", SEQ[0], "Output"),
            ("impact_score", SEQ[1], "Impact"),
            ("focus_score", SEQ[6], "Focus"),
            ("craft_score", SEQ[3], "Craft"),
            ("depth_score", SEQ[4], "Depth"),
            ("prompt_score", SEQ[5], "Prompt"),
        ]:
            fig.add_trace(go.Bar(x=top20["session_id"].str[:8], y=top20[col_name],
                                 name=label, marker_color=color), row=2, col=1)
        fig.update_layout(barmode="stack")
        fig.update_xaxes(showticklabels=False, row=2, col=1)  # session ids: only on hover

        # by session type
        if "session_type" in qdf.columns:
            type_quality = qdf.groupby("session_type")["quality_score"].mean().sort_values()
            type_colors = {"coding": SEQ[0], "research": SEQ[1], "devops": SEQ[2],
                           "orchestration": SEQ[3], "mixed": SEQ[4]}
            colors = [type_colors.get(t, COLORS["dim"]) for t in type_quality.index]
            fig.add_trace(go.Bar(x=type_quality.index, y=type_quality.values,
                                 marker_color=colors, name="Avg Quality"),
                          row=2, col=2)

    # prompt analysis
    if not prompts.empty:
        pdf = prompts.sort_values("date")
        fig.add_trace(go.Scatter(x=pdf["date"], y=pdf["avg_prompt_length"],
                                 name="Avg Length (chars)",
                                 line=dict(color=SEQ[5], width=2)), row=3, col=1)
        fig.add_trace(go.Bar(x=pdf["date"], y=pdf["avg_prompt_words"],
                             name="Avg Words", marker_color=SEQ[6], opacity=0.6), row=3, col=2)

    fig.update_layout(height=1000, **LAYOUT_DEFAULTS)
    return fig


# ── Assemble page ─────────────────────────────────────────
def build_single_page():
    data = load_data()
    kpis = compute_kpis(data)

    # build all figures
    print("  Building figures...")
    divs = {
        "timeline": fig_to_div(build_timeline_fig(data), "fig-timeline"),
        "sessions": fig_to_div(build_sessions_fig(data), "fig-sessions"),
        "projects": fig_to_div(build_projects_fig(data), "fig-projects"),
        "tools": fig_to_div(build_tools_fig(data), "fig-tools"),
        "heatmaps": fig_to_div(build_heatmap_fig(data), "fig-heatmaps"),
        "models": fig_to_div(build_models_fig(data), "fig-models"),
        "intelligence": fig_to_div(build_intelligence_fig(data), "fig-intelligence"),
        "flows": fig_to_div(build_flows_fig(data), "fig-flows"),
        "fingerprints": fig_to_div(build_fingerprints_fig(data), "fig-fingerprints"),
        "costs": fig_to_div(build_costs_fig(data), "fig-costs"),
        "git": fig_to_div(build_git_fig(data), "fig-git"),
        "quality": fig_to_div(build_quality_fig(data), "fig-quality"),
    }

    # KPI HTML
    kpi_html = ""
    for label, value in kpis:
        kpi_html += f'<div class="kpi"><div class="kpi-value">{value.replace("_", "_<wbr>")}</div><div class="kpi-label">{label}</div></div>\n'

    daily = data["daily"]
    sessions = data["sessions"]
    date_min = daily["date"].min().strftime("%b %Y") if len(daily) else "N/A"
    date_max = daily["date"].max().strftime("%b %Y") if len(daily) else "N/A"
    n_days = int(daily["date"].nunique()) if len(daily) else 0
    n_sessions = dict(kpis)["Sessions"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Claude Code Usage Tracker</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
:root {{ --bg:{COLORS["bg"]}; --card:{COLORS["card"]}; --border:{COLORS["border"]};
         --text:{COLORS["text"]}; --dim:{COLORS["dim"]}; --accent:{COLORS["accent"]}; }}
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:var(--bg); color:var(--text); font-family:Inter,-apple-system,sans-serif; }}
.container {{ max-width:1400px; margin:0 auto; padding:1rem; }}
header {{ display:flex; align-items:baseline; gap:1rem; margin-bottom:1rem; flex-wrap:wrap; }}
header h1 {{ font-size:1.5rem; font-weight:700; }}
.date-range {{ color:var(--dim); font-size:0.85rem; }}

/* KPI grid */
.kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(140px, 1fr)); gap:0.75rem; margin-bottom:1.25rem; }}
.kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:0.75rem; text-align:center; }}
.kpi-value {{ font-size:1.3rem; font-weight:700; color:var(--accent); overflow-wrap:anywhere; }}
.kpi-label {{ font-size:0.7rem; color:var(--dim); margin-top:0.2rem; text-transform:uppercase; letter-spacing:0.05em; }}

/* Tabs */
.tabs {{ display:flex; gap:0.5rem; margin-bottom:1rem; overflow-x:auto; padding-bottom:0.25rem; }}
.tab {{ padding:0.4rem 1rem; border-radius:8px; cursor:pointer; font-size:0.85rem; color:var(--dim);
        border:1px solid var(--border); background:transparent; white-space:nowrap; transition:all 0.15s; }}
.tab:hover {{ border-color:var(--accent); color:var(--text); }}
.tab.active {{ background:var(--accent); color:var(--bg); border-color:var(--accent); font-weight:600; }}

/* Panels */
.panel {{ display:none; }}
.panel.active {{ display:block; }}
.chart-card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:0.5rem; margin-bottom:1rem; }}

footer {{ text-align:center; color:var(--dim); font-size:0.75rem; margin-top:2rem; padding:1rem 0; border-top:1px solid var(--border); }}
footer a {{ color:var(--accent); }}
</style>
</head>
<body>
<div class="container">
    <header>
        <h1>Claude Code Usage Tracker</h1>
        <span class="date-range">{date_min} &ndash; {date_max} | page built {pd.Timestamp.now().strftime('%Y-%m-%d')}</span>
    </header>

    <div class="kpi-grid">{kpi_html}</div>

    <div class="tabs">
        <div class="tab active" data-tab="timeline">Timeline</div>
        <div class="tab" data-tab="sessions">Sessions</div>
        <div class="tab" data-tab="projects">Projects</div>
        <div class="tab" data-tab="tools">Tools</div>
        <div class="tab" data-tab="heatmaps">Heatmaps</div>
        <div class="tab" data-tab="models">Models</div>
        <div class="tab" data-tab="intelligence">Intelligence</div>
        <div class="tab" data-tab="flows">Flows</div>
        <div class="tab" data-tab="fingerprints">Fingerprints</div>
        <div class="tab" data-tab="costs">Costs &amp; Cache</div>
        <div class="tab" data-tab="git">Git Impact</div>
        <div class="tab" data-tab="quality">Quality</div>
    </div>

    <div class="panel active" id="panel-timeline">
        <div class="chart-card">{divs["timeline"]}</div>
    </div>
    <div class="panel" id="panel-sessions">
        <div class="chart-card">{divs["sessions"]}</div>
    </div>
    <div class="panel" id="panel-projects">
        <div class="chart-card">{divs["projects"]}</div>
    </div>
    <div class="panel" id="panel-tools">
        <div class="chart-card">{divs["tools"]}</div>
    </div>
    <div class="panel" id="panel-heatmaps">
        <div class="chart-card">{divs["heatmaps"]}</div>
    </div>
    <div class="panel" id="panel-models">
        <div class="chart-card">{divs["models"]}</div>
    </div>
    <div class="panel" id="panel-intelligence">
        <div class="chart-card">{divs["intelligence"]}</div>
    </div>
    <div class="panel" id="panel-flows">
        <div class="chart-card">{divs["flows"]}</div>
    </div>
    <div class="panel" id="panel-fingerprints">
        <div class="chart-card">{divs["fingerprints"]}</div>
    </div>
    <div class="panel" id="panel-costs">
        <div class="chart-card">{divs["costs"]}</div>
    </div>
    <div class="panel" id="panel-git">
        <div class="chart-card">{divs["git"]}</div>
    </div>
    <div class="panel" id="panel-quality">
        <div class="chart-card">{divs["quality"]}</div>
    </div>

    <footer>
        {n_days} active days &middot; {n_sessions} sessions &middot;
        Auto-generated by <a href="https://github.com/ksk5429/prompt_tracker">prompt_tracker</a>
    </footer>
</div>

<script>
document.querySelectorAll('.tab').forEach(tab => {{
    tab.addEventListener('click', () => {{
        document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
        document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
        tab.classList.add('active');
        document.getElementById('panel-' + tab.dataset.tab).classList.add('active');
        window.dispatchEvent(new Event('resize'));
    }});
}});
</script>
</body>
</html>"""

    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(f"  Written: {OUT / 'index.html'}")


def main():
    print("=== Generating Interactive Dashboard ===")
    build_single_page()
    print("=== Done ===")


if __name__ == "__main__":
    main()
