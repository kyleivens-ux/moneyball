"""
Ball Insight — a baseball salary predictor.

Loads a pre-trained scikit-learn LinearRegression model (salary_model.joblib)
that predicts a player's NEXT-season salary from a MinMax-scaled set of
23 season stats (feature_columns.json / scaler.joblib). Follows the
predict pipeline in helpers.predict_salary: scale -> predict log10(salary)
-> 10**prediction.

All model/data files are loaded through model_setup.paths so the app also
works if large files are ever moved to the Hugging Face Hub.
"""
import os
import json

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from joblib import load

import model_setup
import helpers

# ---------------------------------------------------------------------------
# Load model bundle
# ---------------------------------------------------------------------------
MODEL = load(model_setup.paths["salary_model.joblib"])
SCALER = load(model_setup.paths["scaler.joblib"])
FEATURE_COLUMNS = json.load(open(model_setup.paths["feature_columns.json"]))
PLAYER_DATA = pd.read_csv(model_setup.paths["player_data.csv"])

# Ordered (not a set!) so iteration order is deterministic across runs and
# always matches the boolean columns' position in FEATURE_COLUMNS.
BOOL_COLUMNS = [c for c in FEATURE_COLUMNS if c in ("isArbitrationEligible", "isFreeAgent")]
NUMERIC_COLUMNS = [c for c in FEATURE_COLUMNS if c not in BOOL_COLUMNS]

# Slider bounds straight from the scaler the model was trained with.
FEATURE_MIN = dict(zip(FEATURE_COLUMNS, SCALER.data_min_))
FEATURE_MAX = dict(zip(FEATURE_COLUMNS, SCALER.data_max_))

# Precompute residual spread (in log10 salary space) so we can show an
# honest confidence range around each point prediction, based on how well
# the model actually fits the real historical data.
_X_all = PLAYER_DATA[FEATURE_COLUMNS].astype(float)
_X_all_scaled = pd.DataFrame(SCALER.transform(_X_all), columns=FEATURE_COLUMNS)
_pred_log_all = MODEL.predict(_X_all_scaled)
_actual_log_all = PLAYER_DATA["LogSalary"].values
_RESID_STD = float(np.std(_actual_log_all - _pred_log_all))
_R2 = float(np.corrcoef(_pred_log_all, _actual_log_all)[0, 1] ** 2)

# Friendly labels for the stat inputs.
FEATURE_LABELS = {
    "SeasonsPlayed": "Seasons Played (prior MLB experience)",
    "Games": "Games",
    "AtBats": "At Bats",
    "Runs": "Runs",
    "Hits": "Hits",
    "Doubles": "Doubles",
    "Triples": "Triples",
    "HomeRuns": "Home Runs",
    "RunsBattedIn": "Runs Batted In (RBI)",
    "StolenBases": "Stolen Bases",
    "CaughtStealing": "Caught Stealing",
    "Walks": "Walks",
    "Strikeouts": "Strikeouts",
    "IntentionalWalks": "Intentional Walks",
    "HitsByPitch": "Hit By Pitch",
    "SacrificeHits": "Sacrifice Hits",
    "SacrificeFlies": "Sacrifice Flies",
    "GroundedIntoDoublePlays": "Grounded Into Double Plays",
    "BattingAverage": "Batting Average",
    "OnBasePercentage": "On-Base Percentage (OBP)",
    "SluggingPercentage": "Slugging Percentage (SLG)",
    "isArbitrationEligible": "Arbitration Eligible",
    "isFreeAgent": "Free Agent",
}

PLAYER_DATA["display_label"] = (
    PLAYER_DATA["playerID"] + " — " + PLAYER_DATA["year"].astype(str) + " season"
)
PLAYER_IDS = sorted(PLAYER_DATA["playerID"].unique().tolist())

# A handful of recognizable / varied real examples to headline as quick-try cards.
_FEATURED_IDS = ["rodrial01", "bondsba01", "griffke02", "abbotje01", "vizquom01"]
FEATURED_EXAMPLES = []
for pid in _FEATURED_IDS:
    rows = PLAYER_DATA[PLAYER_DATA["playerID"] == pid]
    if rows.empty:
        continue
    row = rows.sort_values("salary", ascending=False).iloc[0]
    FEATURED_EXAMPLES.append(row["display_label"])


def _row_for_label(label):
    row = PLAYER_DATA[PLAYER_DATA["display_label"] == label]
    if row.empty:
        return None
    return row.iloc[0]


def _seasons_for_player(player_id):
    seasons = PLAYER_DATA.loc[PLAYER_DATA["playerID"] == player_id, "year"]
    return sorted(seasons.astype(int).unique().tolist())


def _row_for_player_season(player_id, year):
    if player_id is None or year is None:
        return None
    row = PLAYER_DATA[
        (PLAYER_DATA["playerID"] == player_id)
        & (PLAYER_DATA["year"] == year)
    ]
    if row.empty:
        return None
    return row.iloc[0]


def _stat_values_from_row(row):
    values = []
    for col in FEATURE_COLUMNS:
        if col in BOOL_COLUMNS:
            values.append(bool(row[col]))
        else:
            values.append(float(row[col]))
    return values


def load_example(label):
    """Fill every input control from a real historical player-season."""
    row = _row_for_label(label)
    if row is None:
        return [gr.update() for _ in FEATURE_COLUMNS]
    return _stat_values_from_row(row)


def load_player_id(player_id):
    """Update available seasons and load the player's most recent season."""
    seasons = _seasons_for_player(player_id)
    if not seasons:
        return [gr.update(choices=[], value=None)] + [gr.update() for _ in FEATURE_COLUMNS]
    year = seasons[-1]
    row = _row_for_player_season(player_id, year)
    return [gr.update(choices=seasons, value=year)] + _stat_values_from_row(row)


def load_player_season(player_id, year):
    """Fill every input control from the selected player-season."""
    row = _row_for_player_season(player_id, year)
    if row is None:
        return [gr.update() for _ in FEATURE_COLUMNS]
    return _stat_values_from_row(row)


def predict_salary_range(*stat_values):
    stats = dict(zip(FEATURE_COLUMNS, stat_values))
    for col in BOOL_COLUMNS:
        stats[col] = 1.0 if stats[col] else 0.0

    dollars = helpers.predict_salary(MODEL, SCALER, FEATURE_COLUMNS, stats)
    log_dollars = np.log10(dollars)

    low = float(10 ** (log_dollars - _RESID_STD))
    high = float(10 ** (log_dollars + _RESID_STD))

    value_card = f"""
    <div class="result-card">
      <div class="result-label">Projected Next-Season Salary</div>
      <div class="result-value">${dollars:,.0f}</div>
      <div class="result-range">Likely range: ${low:,.0f} – ${high:,.0f}</div>
    </div>
    """

    confidence_fig = _confidence_gauge(dollars, low, high)
    return value_card, confidence_fig


def _confidence_gauge(mid, low, high):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=mid,
        number={"prefix": "$", "valueformat": ",.0f", "font": {"color": "#0b3d91", "size": 30}},
        gauge={
            "axis": {"range": [low * 0.6, high * 1.4], "tickprefix": "$", "tickformat": ",.0f"},
            "bar": {"color": "#0b3d91"},
            "steps": [
                {"range": [low, high], "color": "#cfe0fb"},
            ],
            "threshold": {
                "line": {"color": "#d62728", "width": 3},
                "thickness": 0.85,
                "value": mid,
            },
        },
        title={"text": f"Confidence band (model fit R\u00b2 \u2248 {_R2:.2f})", "font": {"size": 14}},
    ))
    fig.update_layout(
        height=260,
        margin=dict(l=30, r=30, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif"},
    )
    return fig


def compare_actual_vs_predicted(player_id, year):
    row = _row_for_player_season(player_id, year)
    if row is None:
        return None, "Pick a player-season to compare."

    stats = {col: (bool(row[col]) if col in BOOL_COLUMNS else float(row[col])) for col in FEATURE_COLUMNS}
    predicted = helpers.predict_salary(MODEL, SCALER, FEATURE_COLUMNS, stats)
    actual = float(row["salary"])

    fig = go.Figure(data=[
        go.Bar(
            x=["Actual salary", "Model prediction"],
            y=[actual, predicted],
            marker_color=["#0b3d91", "#c8102e"],
            text=[f"${actual:,.0f}", f"${predicted:,.0f}"],
            textposition="outside",
        )
    ])
    fig.update_layout(
        title=f"{row['playerID']} — {row['year']} season → {int(row['year_salary'])} salary",
        yaxis_title="Salary ($)",
        height=380,
        margin=dict(l=40, r=20, t=60, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif"},
    )

    pct_diff = (predicted - actual) / actual * 100
    caption = (
        f"Team: {row['teamID']} · Batting avg {row['BattingAverage']:.3f} · "
        f"OBP {row['OnBasePercentage']:.3f} · SLG {row['SluggingPercentage']:.3f}  |  "
        f"Model prediction is {pct_diff:+.1f}% vs. the actual signed salary."
    )
    return fig, caption


def update_compare_player(player_id):
    seasons = _seasons_for_player(player_id)
    year = seasons[-1] if seasons else None
    return (
        gr.update(choices=seasons, value=year),
        *compare_actual_vs_predicted(player_id, year),
    )


def career_trend(player_id_query):
    if not player_id_query:
        return None, "Type part of a player ID to see their career salary & performance trend."
    matches = PLAYER_DATA[PLAYER_DATA["playerID"].str.contains(player_id_query.strip(), case=False, na=False)]
    if matches.empty:
        return None, f"No players found matching '{player_id_query}'."

    pid = matches.iloc[0]["playerID"]
    career = PLAYER_DATA[PLAYER_DATA["playerID"] == pid].sort_values("year")

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=career["year"], y=career["salary"], name="Salary ($)",
        marker_color="#0b3d91", yaxis="y1", opacity=0.85,
    ))
    fig.add_trace(go.Scatter(
        x=career["year"], y=career["SluggingPercentage"], name="Slugging %",
        mode="lines+markers", marker_color="#c8102e", yaxis="y2",
    ))
    fig.update_layout(
        title=f"{pid} — career salary vs. slugging percentage",
        xaxis_title="Season",
        yaxis=dict(title="Salary ($)"),
        yaxis2=dict(title="Slugging %", overlaying="y", side="right"),
        height=400,
        margin=dict(l=40, r=40, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif"},
    )
    seasons = len(career)
    return fig, f"Showing {seasons} seasons for **{pid}**. Bars = signed salary, line = slugging percentage."


CUSTOM_CSS = """
:root {
    --bi-navy: #0b3d91;
    --bi-red: #c8102e;
    --glass-bg: rgba(18, 24, 54, 0.45);
    --glass-bg-strong: rgba(18, 24, 54, 0.55);
    --glass-border: rgba(255, 255, 255, 0.28);
}

/* Override Gradio's theme variables globally so every built-in component
   (dropdowns, checkboxes, code boxes, etc.) picks up the glass palette
   automatically instead of needing per-component overrides. */
.gradio-container {
    --body-background-fill: transparent;
    --background-fill-primary: rgba(18, 24, 54, 0.35);
    --background-fill-secondary: rgba(18, 24, 54, 0.28);
    --block-background-fill: rgba(18, 24, 54, 0.45);
    --block-border-color: rgba(255, 255, 255, 0.28);
    --panel-background-fill: rgba(18, 24, 54, 0.35);
    --input-background-fill: rgba(18, 24, 54, 0.35);
    --input-background-fill-focus: rgba(18, 24, 54, 0.5);
    --input-border-color: rgba(255, 255, 255, 0.28);
    --border-color-primary: rgba(255, 255, 255, 0.28);
    --border-color-accent: rgba(255, 255, 255, 0.35);
    --body-text-color: #f3f5fb;
    --body-text-color-subdued: #cfd6ec;
    --block-title-text-color: #f3f5fb;
    --block-label-text-color: #f3f5fb;
    --checkbox-background-color: rgba(18, 24, 54, 0.35);
    --checkbox-border-color: rgba(255, 255, 255, 0.4);
    --neutral-50: rgba(18, 24, 54, 0.35);
    --neutral-100: rgba(18, 24, 54, 0.35);
    --neutral-200: rgba(255, 255, 255, 0.28);
    --block-label-background-fill: rgba(18, 24, 54, 0.55);
    --block-label-border-color: rgba(255, 255, 255, 0.28);
    --block-label-text-color: #f3f5fb;
    --section-header-text-color: #f3f5fb;
    --table-even-background-fill: rgba(18, 24, 54, 0.2);
    --table-odd-background-fill: rgba(18, 24, 54, 0.3);
    --table-border-color: rgba(255, 255, 255, 0.2);
}

/* Vibrant fixed backdrop so the frosted-glass panels have something to blur */
body, .gradio-container {
    background: radial-gradient(circle at 15% 15%, #6ea8ff 0%, transparent 45%),
                radial-gradient(circle at 85% 10%, #ff7aa8 0%, transparent 40%),
                radial-gradient(circle at 50% 90%, #7af0c8 0%, transparent 45%),
                linear-gradient(135deg, #10193a 0%, #1c2b5e 45%, #3a2464 100%) !important;
    background-attachment: fixed !important;
    font-family: 'Inter', sans-serif;
    color: #f3f5fb;
}

/* Make every Gradio panel/block a frosted glass pane */
.gradio-container .block,
.gradio-container .form,
.gr-panel,
.tabs,
.tabitem {
    background: var(--glass-bg) !important;
    -webkit-backdrop-filter: blur(18px) saturate(160%);
    backdrop-filter: blur(18px) saturate(160%);
    border: 1px solid var(--glass-border) !important;
    border-radius: 18px !important;
    box-shadow: 0 8px 32px rgba(10, 15, 40, 0.25);
}

.gradio-container label span,
.gradio-container .label-wrap span,
.gradio-container .prose,
.gradio-container h1, .gradio-container h2, .gradio-container h3,
.gradio-container p, .gradio-container span {
    color: #f3f5fb !important;
}

#header-banner {
    background: linear-gradient(120deg, rgba(11,61,145,0.55) 0%, rgba(22,63,143,0.45) 60%, rgba(200,16,46,0.5) 130%);
    -webkit-backdrop-filter: blur(20px) saturate(180%);
    backdrop-filter: blur(20px) saturate(180%);
    border: 1px solid var(--glass-border);
    border-radius: 20px;
    padding: 28px 32px;
    color: white;
    margin-bottom: 18px;
    box-shadow: 0 8px 32px rgba(10, 15, 40, 0.35);
}
#header-banner h1 {
    margin: 0;
    font-size: 2rem;
    letter-spacing: 0.5px;
    color: white !important;
}
#header-banner p {
    margin: 6px 0 0 0;
    opacity: 0.92;
    color: white !important;
}

/* Accordions as nested glass panes */
.gradio-container .accordion {
    background: rgba(18, 24, 54, 0.28) !important;
    -webkit-backdrop-filter: blur(12px);
    backdrop-filter: blur(12px);
    border: 1px solid var(--glass-border) !important;
    border-radius: 14px !important;
}

/* Inputs: translucent frosted fields, not opaque white boxes */
.gradio-container input,
.gradio-container textarea,
.gradio-container select,
.gr-box {
    background: rgba(18, 24, 54, 0.35) !important;
    -webkit-backdrop-filter: blur(10px);
    backdrop-filter: blur(10px);
    border: 1px solid var(--glass-border) !important;
    border-radius: 10px !important;
    color: #f3f5fb !important;
}

.gradio-container input::placeholder,
.gradio-container textarea::placeholder {
    color: rgba(243, 245, 251, 0.6) !important;
}

/* Sliders */
input[type="range"]::-webkit-slider-thumb {
    background: var(--bi-red) !important;
    box-shadow: 0 0 0 4px rgba(255,255,255,0.25);
}
.gradio-container .noUi-connect, .gradio-container .range-slider {
    background: rgba(255,255,255,0.4) !important;
}

/* Tabs */
.tab-nav {
    background: rgba(18, 24, 54, 0.32) !important;
    -webkit-backdrop-filter: blur(14px);
    backdrop-filter: blur(14px);
    border-radius: 14px !important;
    border: 1px solid var(--glass-border) !important;
    padding: 4px !important;
}
.tab-nav button {
    color: #f3f5fb !important;
    border-radius: 10px !important;
}
.tab-nav button.selected {
    background: rgba(255, 255, 255, 0.35) !important;
    color: white !important;
    font-weight: 700;
}

.result-card {
    background: var(--glass-bg-strong);
    -webkit-backdrop-filter: blur(20px) saturate(180%);
    backdrop-filter: blur(20px) saturate(180%);
    border: 1px solid var(--glass-border);
    border-radius: 20px;
    padding: 22px 24px;
    text-align: center;
    box-shadow: 0 8px 32px rgba(10, 15, 40, 0.3);
}
.result-label {
    color: #dfe7ff;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    font-size: 0.85rem;
}
.result-value {
    color: #ff5c7d;
    font-size: 2.6rem;
    font-weight: 800;
    margin: 6px 0;
    text-shadow: 0 2px 12px rgba(255, 92, 125, 0.4);
}
.result-range {
    color: #eef1fb;
    font-size: 0.95rem;
}

/* Buttons: glassy pill with a soft glow */
.gr-button-primary, button.primary {
    background: linear-gradient(120deg, rgba(11,61,145,0.75), rgba(200,16,46,0.75)) !important;
    -webkit-backdrop-filter: blur(10px);
    backdrop-filter: blur(10px);
    border: 1px solid var(--glass-border) !important;
    color: white !important;
    box-shadow: 0 6px 20px rgba(11,61,145,0.35);
}
button.secondary {
    background: rgba(255, 255, 255, 0.2) !important;
    -webkit-backdrop-filter: blur(10px);
    backdrop-filter: blur(10px);
    border: 1px solid var(--glass-border) !important;
    color: #f3f5fb !important;
}

/* Plot component header chip (e.g. "Confidence band") should match glass look */
.gradio-container .label-wrap,
.gradio-container .block > .label {
    background: rgba(18, 24, 54, 0.5) !important;
    color: #f3f5fb !important;
}

/* Dropdown option list should stay readable when it pops open */
.gradio-container ul.options {
    background: rgba(20, 26, 55, 0.85) !important;
    -webkit-backdrop-filter: blur(16px);
    backdrop-filter: blur(16px);
    border: 1px solid var(--glass-border) !important;
}
.gradio-container ul.options li {
    color: #f3f5fb !important;
}
"""

with gr.Blocks(title="Ball Insight") as demo:
    gr.HTML(
        """
        <div id="header-banner">
          <h1>\u26be Ball Insight</h1>
          <p>Predict a Major League Baseball player's next-season salary from their current-season stats,
          powered by a linear regression model trained on real MLB salary data.</p>
        </div>
        """
    )

    with gr.Tab("Predict Salary"):
        gr.Markdown(
            "Start from a real player-season example, or dial in your own stat line. "
            "Then hit **Predict** to get a projected salary and confidence range."
        )
        example_picker = gr.Dropdown(
            choices=FEATURED_EXAMPLES + ["— pick from all seasons below —"],
            label="Quick-try example",
            value=FEATURED_EXAMPLES[0] if FEATURED_EXAMPLES else None,
        )
        player_picker = gr.Dropdown(
            choices=PLAYER_IDS,
            label="Player ID",
            value=None,
            filterable=True,
        )
        season_picker = gr.Dropdown(
            choices=[],
            label="Season",
            value=None,
            filterable=False,
            interactive=True,
        )

        stat_inputs = []
        with gr.Row():
            with gr.Column(scale=2):
                with gr.Accordion("Batting & counting stats", open=True):
                    with gr.Row():
                        for col in NUMERIC_COLUMNS[:12]:
                            comp = gr.Slider(
                                minimum=float(FEATURE_MIN[col]),
                                maximum=float(FEATURE_MAX[col]),
                                value=float((FEATURE_MIN[col] + FEATURE_MAX[col]) / 2),
                                step=1 if col not in ("BattingAverage", "OnBasePercentage", "SluggingPercentage") else 0.001,
                                label=FEATURE_LABELS[col],
                            )
                            stat_inputs.append(comp)
                with gr.Accordion("Rate stats & contract status", open=True):
                    with gr.Row():
                        for col in NUMERIC_COLUMNS[12:]:
                            comp = gr.Slider(
                                minimum=float(FEATURE_MIN[col]),
                                maximum=float(FEATURE_MAX[col]),
                                value=float((FEATURE_MIN[col] + FEATURE_MAX[col]) / 2),
                                step=1 if col not in ("BattingAverage", "OnBasePercentage", "SluggingPercentage") else 0.001,
                                label=FEATURE_LABELS[col],
                            )
                            stat_inputs.append(comp)
                    with gr.Row():
                        for col in BOOL_COLUMNS:
                            comp = gr.Checkbox(label=FEATURE_LABELS[col], value=False)
                            stat_inputs.append(comp)

                predict_btn = gr.Button("\u26be Predict Salary", variant="primary", size="lg")

            with gr.Column(scale=1):
                result_html = gr.HTML(
                    '<div class="result-card"><div class="result-label">Projected Next-Season Salary</div>'
                    '<div class="result-value">—</div>'
                    '<div class="result-range">Pick an example or set stats, then Predict.</div></div>'
                )
                confidence_plot = gr.Plot(label="Confidence band")

        # Column order must match FEATURE_COLUMNS: numeric first (already in that
        # order), then the two boolean checkboxes.
        all_input_cols = NUMERIC_COLUMNS + list(BOOL_COLUMNS)

        example_picker.change(
            fn=lambda label: load_example(label) if label in FEATURED_EXAMPLES else [gr.update() for _ in all_input_cols],
            inputs=example_picker,
            outputs=stat_inputs,
        )
        player_picker.change(
            fn=load_player_id,
            inputs=player_picker,
            outputs=[season_picker, *stat_inputs],
        )
        season_picker.change(
            fn=load_player_season,
            inputs=[player_picker, season_picker],
            outputs=stat_inputs,
        )
        predict_btn.click(fn=predict_salary_range, inputs=stat_inputs, outputs=[result_html, confidence_plot])
        demo.load(fn=lambda: load_example(FEATURED_EXAMPLES[0]) if FEATURED_EXAMPLES else None,
                   inputs=None, outputs=stat_inputs)

    with gr.Tab("Model Accuracy Check"):
        gr.Markdown(
            "See how the model's prediction stacks up against a real player's actual signed salary "
            f"for that season. Across all {len(PLAYER_DATA):,} historical player-seasons, the model explains "
            f"about **{_R2*100:.0f}%** of salary variance (R²)."
        )
        initial_compare_player = PLAYER_IDS[0] if PLAYER_IDS else None
        initial_compare_seasons = _seasons_for_player(initial_compare_player)
        compare_picker = gr.Dropdown(
            choices=PLAYER_IDS,
            label="Player ID",
            filterable=True,
            value=initial_compare_player,
        )
        compare_season_picker = gr.Dropdown(
            choices=initial_compare_seasons,
            label="Season",
            filterable=False,
            value=initial_compare_seasons[-1] if initial_compare_seasons else None,
            interactive=True,
        )
        compare_plot = gr.Plot()
        compare_caption = gr.Markdown()
        compare_picker.change(
            fn=update_compare_player,
            inputs=compare_picker,
            outputs=[compare_season_picker, compare_plot, compare_caption],
        )
        compare_season_picker.change(
            fn=compare_actual_vs_predicted,
            inputs=[compare_picker, compare_season_picker],
            outputs=[compare_plot, compare_caption],
        )
        demo.load(
            fn=compare_actual_vs_predicted,
            inputs=[compare_picker, compare_season_picker],
            outputs=[compare_plot, compare_caption],
        )

    with gr.Tab("Career Trend"):
        gr.Markdown("Search a player ID (e.g. `bondsba01`, `griffke02`, `rodrial01`) to see how their salary tracked their on-field performance across their career.")
        trend_search = gr.Textbox(label="Player ID search", placeholder="e.g. griffke02")
        trend_plot = gr.Plot()
        trend_caption = gr.Markdown()
        trend_search.submit(fn=career_trend, inputs=trend_search, outputs=[trend_plot, trend_caption])

    gr.Markdown(
        "<p style='text-align:center; color:#888; font-size:0.85rem; margin-top:24px;'>"
        "Ball Insight — linear regression salary model trained on historical MLB stats. "
        "Predictions are estimates, not financial advice.</p>"
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        theme=gr.themes.Base(primary_hue="blue"),
        css=CUSTOM_CSS,
        share =True
    )
