"use strict";
const data = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const number = id => Number($(id).value);
const arrows = ["↑", "→", "↓", "←"];
const colors = ["#126773", "#995124"];
const label = {"q-learning": "Q-learning", sarsa: "SARSA", goal: "Delivered", hazard: "Hit cliff", limit: "Timed out"};
const terrain = {S: "Start", G: "Goal", g: "Near goal", X: "Cliff", "#": "Wall", ".": "Open"};
const delivery = data.grids.delivery, shaping = data.grids.shaping;
const routes = [...data.replays, ...data.runs.flatMap(run => run.replays.map(replay => ({
  ...replay, name: label[run.algorithm] + " · seed " + run.seed + " · evaluation " + replay.seed,
})))];
const attempts = new Map(data.runs.filter(run => run.attempts?.length).map(run => [run.algorithm, run.attempts]));
const walkthrough = document.body.dataset.reportKind === "walkthrough";
const slips = Object.keys(data.plans);
let attemptAgent = attempts.keys().next().value;
let selected = delivery.start;
let view = routes.length ? "replay" : "plan";

function options(id, items) {
  $(id).replaceChildren(...items.map(([value, text]) => new Option(text, value)));
}

function heading(row, title, scope) {
  const cell = document.createElement("th");
  cell.textContent = title; cell.scope = scope; row.append(cell);
}
function bestAction(row) {
  return row.reduce((best, value, i) => value > row[best] ? i : best, 0);
}
function valueColor(value, limit) {
  const scale = data.scale;
  const band = scale.stops.filter(stop => Math.abs(value) / limit >= stop).length;
  if (!band) return [scale.neutral, "#162a35"];
  return [(value < 0 ? scale.negative : scale.positive)[band - 1], band >= 3 ? "#ffffff" : "#162a35"];
}
function signed(value, precision = 1) {
  const fixed = Number(value.toFixed(precision));
  return (fixed > 0 ? "+" : "") + fixed.toFixed(precision);
}
function legend(id, limit) {
  const scale = data.scale;
  const strip = document.createElement("div");
  strip.className = "scale-strip";
  strip.style.background = "linear-gradient(90deg," + [...scale.negative].reverse().concat(scale.neutral, scale.positive).join(",") + ")";
  strip.setAttribute("aria-hidden", "true");
  const ticks = document.createElement("div");
  ticks.className = "scale-ticks";
  for (const value of [-limit, 0, limit]) {
    const tick = document.createElement("span");
    tick.textContent = signed(value, Number.isInteger(value) ? 0 : 1);
    ticks.append(tick);
  }
  $(id).replaceChildren(strip, ticks);
}
function grid(id, spec, {path = [], current = -1, policy, values, chosen = -1, onSelect, limit = data.scale.limit} = {}) {
  const table = $(id);
  table.replaceChildren();
  const columns = spec.map[0].length;
  const header = table.createTHead().insertRow();
  heading(header, "", "col");
  for (let c = 0; c < columns; c++) heading(header, c, "col");
  const body = table.createTBody();
  spec.map.forEach((line, r) => {
    const row = body.insertRow();
    heading(row, r, "row");
    Array.from(line).forEach((tile, c) => {
      const state = r * columns + c;
      const cell = row.insertCell();
      const action = policy?.[state];
      const blocked = tile === "#";
      const terminal = tile in spec.rewards;
      const item = document.createElement(blocked || !onSelect ? "div" : "button");
      if (item.tagName === "BUTTON") {
        item.type = "button";
        item.setAttribute("aria-pressed", String(state === chosen));
        item.addEventListener("click", () => {
          onSelect(state);
          table.querySelector('[aria-pressed="true"]')?.focus({preventScroll:true});
        });
      }
      item.className = "tile";
      item.dataset.terrain = tile;
      if (path.includes(state)) item.classList.add("on-path");
      if (state === current && !values) item.classList.add("robot");
      if (values && !blocked && !terminal) {
        const [fill, foreground] = valueColor(values[state], limit);
        item.dataset.value = values[state];
        item.style.setProperty("--tile-fill", fill);
        item.style.setProperty("--tile-text", foreground);
      }
      const title = blocked ? "■" : state === current && !values ? "●" : terminal ? tile :
        action !== null && action !== undefined ? arrows[action] : tile === "S" ? "S" : "·";
      const big = document.createElement("b"); big.textContent = title;
      if (values && !blocked) {
        const value = document.createElement("small");
        value.textContent = terminal ? String(spec.rewards[tile]) : signed(values[state]);
        item.append(value);
      }
      item.append(big);
      if (tile === "S" && title !== "S") {
        const marker = document.createElement("span");
        marker.className = "start-label";
        marker.textContent = "S";
        item.append(marker);
      }
      const description = "Row " + r + ", column " + c + ", " + terrain[tile] +
        (action !== null && action !== undefined ? ", " + data.actions[action] : "") +
        (values && !blocked && !terminal ? ", value " + values[state].toFixed(1) : "");
      item.title = description;
      if (item.tagName === "BUTTON") item.setAttribute("aria-label", description);
      cell.append(item);
    });
  });
}

function details(id, rows, title) {
  const list = document.createElement("dl");
  for (const [key, value] of rows) {
    const term = document.createElement("dt"), description = document.createElement("dd");
    term.textContent = key; description.textContent = value; list.append(term, description);
  }
  if (title) {
    const heading = document.createElement("h3");
    heading.textContent = title;
    $(id).replaceChildren(heading, list);
  } else $(id).replaceChildren(list);
}

const views = [...(routes.length ? [["replay", walkthrough ? "Worked routes" : "Evaluation replay"]] : []),
  ...(attempts.size ? [["attempts", "Training attempts"]] : []),
  ...(slips.length ? [["plan", walkthrough ? "Example policy" : "Value iteration"]] : []),
  ...(data.runs.length ? [["q-learning", "Q-learning"], ["sarsa", "SARSA"]] : [])];
for (const [key, text] of views) {
  const button = document.createElement("button");
  button.type = "button";
  button.dataset.view = key;
  button.textContent = text;
  button.addEventListener("click", () => {
    if (key !== "attempts" && location.hash === "#attempts") history.replaceState(null, "", "#delivery");
    setView(key);
  });
  $("views").append(button);
}
options("slip", slips.map(key => [key, Math.round(Number(key) * 100) + "%"]));
if (data.runs.length) options("seed", [...new Set(data.runs.map(run => run.seed))].map(seed => [seed, seed]));
options("route", routes.map((route, index) => [index, route.name + " · " + label[route.outcome]]));
for (const algorithm of attempts.keys()) {
  const button = document.createElement("button");
  button.type = "button";
  button.dataset.agent = algorithm;
  button.textContent = label[algorithm];
  button.addEventListener("click", () => { attemptAgent = algorithm; chooseCheckpoint(); });
  $("attempt-agents").append(button);
}

function showDelivery() {
  const trainingAttempt = view === "attempts";
  const replay = view === "replay" || trainingAttempt, planning = view === "plan";
  for (const button of $("views").children) button.setAttribute("aria-pressed", String(button.dataset.view === view));
  $("route-controls").hidden = view !== "replay";
  $("attempt-controls").hidden = !trainingAttempt;
  $("plan-controls").hidden = !planning;
  $("learn-controls").hidden = replay || planning;
  $("route-timeline").hidden = !replay;
  $("attempt-note").hidden = !trainingAttempt;
  $("plan-timeline").hidden = !planning;
  $("learn-timeline").hidden = replay || planning;
  $("delivery-legend").hidden = replay;
  if (replay) {
    const route = currentRoute(), index = number("frame");
    const point = route.frames[index];
    grid("delivery-grid", delivery, {path: route.frames.slice(0, index + 1).map(p => p.state), current: point.state});
    $("step-status").textContent = "Step " + index + " / " + (route.frames.length - 1);
    const final = index === route.frames.length - 1;
    details("delivery-details", [["Move", point.action], ["Reward", point.reward],
      ["Outcome", final ? label[route.outcome] : "In progress"],
      ...(trainingAttempt ? [["Total return", final ? signed(route.total_reward, 2) : "—"]] : [])], "Current step");
    return;
  }

  let frame;
  if (planning) {
    frame = data.plans[$("slip").value][number("sweep")];
    $("sweep-status").textContent = "Sweep " + number("sweep") + " · max change " + frame.delta.toFixed(3);
  } else {
    const run = data.runs.find(item => item.seed === number("seed") && item.algorithm === view);
    const snapshot = run.snapshots[number("milestone")];
    $("episode").textContent = "Episode " + snapshot.episode;
    frame = {q: snapshot.q, values: snapshot.q.map(q => Math.max(...q)),
      policy: snapshot.q.map(q => q.filter(v => v === Math.max(...q)).length === 1 ? bestAction(q) : null)};
  }
  const tile = delivery.map.join("")[selected];
  const terminal = tile in delivery.rewards;
  grid("delivery-grid", delivery, {chosen:selected, policy:frame.policy, values:frame.values,
    onSelect: state => {selected = state; showDelivery();}});
  legend("delivery-legend", data.scale.limit);
  const title = "State " + selected + " · " + terrain[tile];
  if (terminal) details("delivery-details", [["Entry reward", delivery.rewards[tile]]], title);
  else details("delivery-details", [...frame.q[selected].map((value, action) =>
    [data.actions[action], signed(value, 2)]), ["Preferred", frame.policy[selected] === null ? "Tie" : data.actions[frame.policy[selected]]],
    ...(planning ? [["Source", data.origin]] : [])], title);
}

let timer = null, active = null;
function stop() {
  clearInterval(timer); timer = null;
  if (active) $(active).textContent = "Play";
  active = null;
}
function play(button, slider, delay) {
  if (active === button) { stop(); return; }
  stop();
  if (number(slider) >= Number($(slider).max)) $(slider).value = 0;
  showDelivery();
  active = button; $(button).textContent = "Pause";
  timer = setInterval(() => {
    $(slider).value = number(slider) + 1;
    showDelivery();
    if (number(slider) >= Number($(slider).max)) stop();
  }, delay);
}
function currentRoute() {
  return view === "attempts" ? attempts.get(attemptAgent)[number("checkpoint")] : routes[number("route")];
}
function chooseRoute() {
  stop();
  $("frame").max = currentRoute().frames.length - 1;
  $("frame").value = view === "attempts" ? $("frame").max : 0;
  showDelivery();
}
function chooseCheckpoint() {
  const checkpoints = attempts.get(attemptAgent), slider = $("checkpoint");
  slider.max = checkpoints.length - 1;
  const episode = "Episode " + checkpoints[number("checkpoint")].episode;
  $("checkpoint-episode").textContent = episode;
  slider.setAttribute("aria-valuetext", episode);
  $("checkpoint-ticks").replaceChildren(...checkpoints.map(checkpoint => {
    const tick = document.createElement("span");
    tick.textContent = checkpoint.episode;
    return tick;
  }));
  for (const button of $("attempt-agents").children) {
    button.setAttribute("aria-pressed", String(button.dataset.agent === attemptAgent));
  }
  chooseRoute();
}
function setView(key) {
  stop();
  view = key;
  if (view === "attempts") chooseCheckpoint();
  else if (view === "replay") chooseRoute();
  else showDelivery();
}
function chooseSlip() {
  stop(); $("sweep").max = data.plans[$("slip").value].length - 1; $("sweep").value = 0; showDelivery();
}
function chooseSeed() {
  if (!data.runs.length) return;
  $("milestone").max = data.runs.find(run => run.seed === number("seed")).snapshots.length - 1;
  $("milestone").value = $("milestone").max; showDelivery();
}
$("route").addEventListener("change", chooseRoute);
$("checkpoint").addEventListener("input", chooseCheckpoint);
$("slip").addEventListener("change", chooseSlip);
$("seed").addEventListener("change", chooseSeed);
for (const id of ["frame", "sweep", "milestone"]) $(id).addEventListener("input", showDelivery);
$("play-route").addEventListener("click", () => play("play-route","frame",430));
$("play-sweep").addEventListener("click", () => play("play-sweep","sweep",300));
setView(view);
if (slips.length) chooseSlip();
chooseSeed();

function shapePolicy(slip, gamma, stepReward) {
  const terrain = shaping.map.join("");
  const terminal = tile => tile === "#" || tile in shaping.rewards;
  let values = Array(terrain.length).fill(0), policy;
  for (let sweep = 0; sweep < 2000; sweep++) {
    let delta = 0;
    policy = [];
    const next = shaping.neighbors.map((destinations, state) => {
      if (terminal(terrain[state])) { policy.push(null); return 0; }
      const scores = destinations.map((_, action) => {
        const directions = [[1-slip,action],[slip/2,(action+3)%4],[slip/2,(action+1)%4]];
        return directions.reduce((total, [prob, direction]) => {
          const next = destinations[direction], tile = terrain[next];
          return total + prob * (tile in shaping.rewards ? shaping.rewards[tile] : stepReward + gamma*values[next]);
        },0);
      });
      const action = bestAction(scores);
      policy.push(action);
      delta = Math.max(delta, Math.abs(scores[action] - values[state]));
      return scores[action];
    });
    values = next;
    if (delta <= 1e-6) break;
  }
  return {values, policy};
}

function shapeRoute(policy) {
  const terrain = shaping.map.join("");
  let state = shaping.start;
  const path = [state], seen = new Set(path);
  while (!(terrain[state] in shaping.rewards)) {
    if (policy[state] === null) return {path, actual:"incomplete"};
    state = shaping.neighbors[state][policy[state]];
    path.push(state);
    if (seen.has(state)) return {path, actual:"avoid_all_exits"};
    seen.add(state);
  }
  if (terrain[state] === "X") return {path, actual:path.length === 2 ? "rush_to_exit" : "other_hazard"};
  const goal = terrain[state] === "g" ? "near" : "far";
  const upper = path.some(i => i < 5), cliff = path.includes(16);
  return {path, actual:goal + (upper && !cliff ? "_safe" : cliff && !upper ? "_risky" : "_other")};
}
function showShape() {
  const saved = data.shaping.find(item => item.id === $("scenario").value);
  const slip = saved?.settings.slip ?? number("shape-slip");
  const gamma = saved?.settings.gamma ?? number("shape-gamma");
  const step = saved?.settings.step_reward ?? number("step-reward");
  const slipText = new Intl.NumberFormat(undefined, {style:"percent", maximumFractionDigits:4}).format(slip);
  if (walkthrough) {
    $("slip-label").textContent = slipText;
    $("gamma-label").textContent = gamma;
    $("reward-label").textContent = step;
  }
  const frame = saved?.policy ? saved : shapePolicy(slip,gamma,step);
  const {path, actual} = saved?.path ? saved : shapeRoute(frame.policy);
  const limit = Math.max(4, Math.ceil(Math.max(...frame.values.map(Math.abs))));
  grid("shaping-grid", shaping, {path, policy:frame.policy, values:frame.values, limit});
  legend("shape-legend", limit);
  const name = data.scenarios[actual] ?? actual.replaceAll("_"," ");
  const settings = saved ? [["Slip", slipText], ["Discount γ", gamma], ["Step reward", step]] : [];
  details("shape-details", [["Intended route",name], ["Steps",path.length-1],
    ["Start value",frame.values[shaping.start].toFixed(2)], ...settings]);
}
if (walkthrough) {
  $("scenario").parentElement.hidden = true;
  for (const id of ["shape-slip","shape-gamma","step-reward"]) $(id).addEventListener("input", showShape);
  showShape();
} else {
  const scenarios = data.shaping.filter(item => item.policy).map(item => [item.id, item.title]);
  options("scenario", scenarios);
  $("scenario").addEventListener("change", showShape);
  if (scenarios.length) showShape();
}
function drawReturns() {
  const c = $("returns");
  const width = c.clientWidth, height = c.clientHeight, scale = window.devicePixelRatio || 1;
  c.width = width * scale; c.height = height * scale;
  const cx = c.getContext("2d");
  cx.scale(scale, scale);
  const count = data.runs[0].returns.length;
  const series = Object.keys(label).slice(0, 2).map(algorithm => {
    const seeds = data.runs.filter(run => run.algorithm === algorithm);
    return Array.from({length: count}, (_, i) => {
      const samples = seeds.flatMap(run => run.returns.slice(Math.max(0, i - 19), i + 1));
      return samples.reduce((a, b) => a + b, 0) / samples.length;
    });
  });
  const low = Math.min(-1, ...series.flat()), high = Math.max(1, ...series.flat());
  const x = index => 46 + index * (width - 62) / Math.max(1, count - 1);
  const y = reward => 162 - (reward - low) * 122 / (high - low);
  cx.font = "12px system-ui";
  for (let i = 0; i <= 4; i++) {
    const reward = low + (high - low) * i / 4;
    cx.fillStyle = "#365461"; cx.fillText(reward.toFixed(0), 8, y(reward) + 4);
    cx.strokeStyle = "#dce6ea"; cx.beginPath(); cx.moveTo(46, y(reward)); cx.lineTo(width - 16, y(reward)); cx.stroke();
  }
  series.forEach((values, i) => {
    cx.strokeStyle = cx.fillStyle = colors[i]; cx.lineWidth = 2;
    cx.fillText(i === 0 ? "Q-learning" : "SARSA", 46 + i * 88, 20);
    cx.beginPath(); values.forEach((value, j) => j ? cx.lineTo(x(j), y(value)) : cx.moveTo(x(j), y(value))); cx.stroke();
  });
  cx.fillStyle = "#365461"; cx.fillText("Episode 1", 46, 187); cx.textAlign = "right"; cx.fillText(String(count), width - 16, 187);
}

function showSection() {
  const links = [...document.querySelectorAll(".tabs a")];
  const watchAttempts = location.hash === "#attempts" && attempts.size;
  const selected = links.find(link => link.hash === (watchAttempts ? "#delivery" : location.hash)) ?? links[0];
  if (selected.hash !== "#delivery") stop();
  else if (watchAttempts) setView("attempts");
  for (const link of links) {
    const visible = link === selected;
    $(link.hash.slice(1)).hidden = !visible;
    if (visible) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (selected.hash === "#results") drawReturns();
}
window.addEventListener("hashchange", showSection);
if (data.runs.length) window.addEventListener("resize", () => {
  if (!$("results").hidden) drawReturns();
});
showSection();
