"""Write the standalone assignment walkthrough and experiment report."""

from html import escape
import json
from pathlib import Path
from statistics import mean

from .contracts import ACTION_NAMES, ALGORITHMS
from .model import grids
from .shaping import SCENARIOS
from .value_scale import DELIVERY_LIMIT, NEGATIVE, NEUTRAL, POSITIVE, STOPS


HERE = Path(__file__).resolve().parent


def read_report_data(path: Path) -> dict:
    marker = '<script id="data" type="application/json">'
    header, separator, rest = path.read_text(encoding="utf-8").partition(marker)
    if not separator or 'data-assignment="delivery-maze"' not in header:
        raise ValueError("Choose a report generated for the delivery maze.")
    return json.loads(rest.split("</script>", 1)[0])


def write_report(destination: Path, *, runs: list | None = None, episodes: int = 0,
                 count: int = 0, tracking: str = "", quick: bool = False,
                 plans: dict[str, list[dict]] | None = None, shaping: list[dict] | None = None) -> None:
    walkthrough = runs is None and plans is None
    examples = (json.loads((HERE / "maze_examples.json").read_text(encoding="utf-8"))
                if walkthrough else {"plans": {}, "replays": []})
    runs = [] if runs is None else runs
    origin = "Example planner" if walkthrough else "Your planner"
    data = {"runs": runs, "plans": plans or examples["plans"], "replays": examples["replays"],
            "grids": grids(), "scenarios": SCENARIOS, "shaping": shaping or [], "actions": ACTION_NAMES,
            "origin": origin,
            "scale": dict(stops=STOPS, negative=NEGATIVE, positive=POSITIVE, neutral=NEUTRAL, limit=DELIVERY_LIMIT)}
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    kind = ("walkthrough" if walkthrough else "planning") if not runs else "quick" if quick else "full"
    heading = {"walkthrough": "Delivery lab walkthrough", "planning": "Planning and shaping results",
               "quick": "Quick comparison report", "full": "Full comparison report"}[kind]
    if runs:
        overview = f"{episodes} episodes per training run · {count} evaluations per policy · {escape(tracking)}"
    elif walkthrough:
        overview = "Explore two recorded routes, an example policy, and the shaping sandbox before you code."
    else:
        overview = "Policy sweeps and shaping results from your current submission files."
    rows = []
    for run in runs:
        stats = run["stats"]
        name = "Q-learning" if run["algorithm"] == "q-learning" else "SARSA"
        rows.append(f"<tr><td>{name}</td><td>{run['seed']}</td>"
                    f"<td>{stats['evaluation_success_rate']:.1%}</td><td>{stats['evaluation_hazard_rate']:.1%}</td>"
                    f"<td>{stats['evaluation_timeout_rate']:.1%}</td><td>{stats['evaluation_mean_return']:.2f}</td></tr>")
    summary = []
    if runs:
        for algorithm in ALGORITHMS:
            stats = [run["stats"] for run in runs if run["algorithm"] == algorithm]
            name = "Q-learning" if algorithm == "q-learning" else "SARSA"
            summary.append(f"<tr><th scope=\"row\">{name}</th>"
                           f"<td>{mean(row['evaluation_success_rate'] for row in stats):.1%}</td>"
                           f"<td>{mean(row['evaluation_mean_return'] for row in stats):+.2f}</td></tr>")
    attempts_link = ('<p class="result-action"><a href="#attempts">Watch training attempts</a></p>'
                     if any(run.get("attempts") for run in runs) else "")
    learning = f"""
<section class="workspace" id="results" hidden><h2>Training results</h2>
<div class="results-layout">
<article class="plot"><h3>Training return</h3><p class="muted">20-episode rolling mean across training seeds</p>
<canvas id="returns" aria-label="Training return by episode"></canvas></article>
<article class="scorecard"><h3>Greedy evaluation</h3><p class="muted">Same evaluation seeds for both agents</p>
<table><thead><tr><th>Agent</th><th>Delivered</th><th>Mean return</th></tr></thead><tbody>{''.join(summary)}</tbody></table>
{attempts_link}</article>
</div>
<details class="result-details"><summary>Results by seed</summary>
<div class="scroll"><table><thead><tr><th>Agent</th><th>Seed</th><th>Delivered</th><th>Hit cliff</th>
<th>Timed out</th><th>Mean return</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></details></section>""" if runs else ""
    submitted_rows = "".join(f"<tr><td>{escape(item['title'])}</td><td>{escape(item['status'])}</td>"
                             f"<td>{escape(item.get('detail', SCENARIOS.get(item.get('actual'), item.get('actual', '')).replace('_', ' ')))}</td></tr>"
                             for item in data["shaping"])
    submitted = (f'<div class="result-details scroll"><table aria-label="Results by shaping scenario"><thead>'
                 f'<tr><th>Scenario</th><th>Result</th><th>Observed route or issue</th></tr></thead>'
                 f'<tbody>{submitted_rows}</tbody></table></div>' if submitted_rows else "")
    nav_delivery = "Worked delivery" if walkthrough else "Delivery policies"
    nav_shaping = "Shaping sandbox" if walkthrough else "Shaping results"
    nav_results = '<a href="#results">Training results</a>' if runs else ""
    shaping_preview_hidden = "" if walkthrough or any("policy" in row for row in data["shaping"]) else " hidden"
    shaping_sliders = """
<div class="range-control"><label for="shape-slip">Slip</label><output id="slip-label" for="shape-slip"></output>
<input id="shape-slip" type="range" min="0" max="1" step=".01" value=".2"></div>
<div class="range-control"><label for="shape-gamma">Discount γ</label><output id="gamma-label" for="shape-gamma"></output>
<input id="shape-gamma" type="range" min="0" max=".99" step=".01" value=".9"></div>
<div class="range-control"><label for="step-reward">Step reward</label><output id="reward-label" for="step-reward"></output>
<input id="step-reward" type="range" min="-10" max="10" step=".01" value="0"></div>""" if walkthrough else ""
    shaping_hint = ("Change a setting and watch the intended route change. The outline follows the policy from S."
                    if walkthrough else "Select a scenario to see the route produced by your settings.")
    style = (HERE / "report.css").read_text(encoding="utf-8")
    script = (HERE / "report.js").read_text(encoding="utf-8")
    destination.write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CMPS402 · Delivery maze</title><style>{style}</style></head>
<body data-report-kind="{kind}" data-assignment="delivery-maze"><main>
<header class="masthead"><p class="eyebrow">CMPS402 · Assignment 4</p><h1>{heading}</h1><p class="meta">{overview}</p></header>
<nav class="tabs" aria-label="Sections">{nav_results}<a href="#delivery">{nav_delivery}</a>
<a href="#shaping">{nav_shaping}</a></nav>
<section class="workspace" id="delivery" aria-label="{nav_delivery}" hidden>
<div class="workspace-header"><div class="segments" id="views" aria-label="Maze view"></div>
<div class="view-context">
<label id="route-controls">Route <select id="route"></select></label>
<label id="plan-controls" hidden>Slip probability <select id="slip"></select></label>
<label id="learn-controls" hidden>Training seed <select id="seed"></select></label></div></div>
<div id="attempt-controls" class="checkpoint-controls" hidden>
<div id="attempt-agents" class="segments" role="group" aria-label="Replay agent"></div>
<div class="checkpoint-range">
<label for="checkpoint">Training episode</label><output id="checkpoint-episode" for="checkpoint"></output>
<input id="checkpoint" type="range" min="0" value="0" aria-describedby="attempt-note">
<div id="checkpoint-ticks" class="checkpoint-ticks" aria-hidden="true"></div></div></div>
<div class="board-layout"><div class="board-column">
<div class="board-stage scroll"><table id="delivery-grid" class="maze" aria-label="Delivery maze values"></table></div>
<div id="delivery-legend" class="value-legend" hidden></div>
<p class="key">S Start · G Goal +20 · X Cliff −25</p></div>
<aside id="delivery-details" class="details" aria-live="polite"></aside></div>
<p id="attempt-note" class="muted" hidden>Both agents replay greedily from the same starting seed. Press Play to watch the selected route from the start.</p>
<div id="route-timeline" class="timeline"><button class="primary" type="button" id="play-route">Play</button>
<input id="frame" type="range" min="0" value="0" aria-label="Replay step"><output id="step-status"></output></div>
<div id="plan-timeline" class="timeline" hidden><button class="primary" type="button" id="play-sweep">Play</button>
<input id="sweep" type="range" min="0" value="0" aria-label="Value iteration sweep"><output id="sweep-status"></output></div>
<div id="learn-timeline" class="timeline" hidden><input id="milestone" type="range" min="0" value="0" aria-label="Training milestone">
<output id="episode"></output></div>
</section>
<section class="workspace" id="shaping" hidden><h2>{nav_shaping}</h2>
<div class="board-layout"{shaping_preview_hidden}><div class="board-column">
<div class="board-stage scroll"><table id="shaping-grid" class="maze" aria-label="Reward shaping maze"></table></div>
<div id="shape-legend" class="value-legend"></div><p class="key">g Near goal +1 · G Far goal +10 · X Cliff −10</p></div>
<aside class="shape-settings"><label>Scenario <select id="scenario"></select></label>{shaping_sliders}
<div id="shape-details" class="details" aria-live="polite"></div></aside></div>
<p class="muted"{shaping_preview_hidden}>{shaping_hint}</p>{submitted}</section>
{learning}
</main><script id="data" type="application/json">{payload}</script><script>{script}</script></body></html>""", encoding="utf-8")
