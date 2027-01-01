"""Diagrams and small interactive tools for the notebooks.

Each function returns an HTML object. Put the call on the last line of a notebook cell
and the diagram appears below it:

    import diagrams
    diagrams.relative_size()

The tools are plain HTML, SVG and JavaScript. They need no extra packages and no running
kernel once displayed: the sliders work in the saved notebook too. They are teaching
pictures in two dimensions, not plots of the project's data.

Available:

    residual_stream()    static: where a hook sits on the residual stream
    relative_size()      a direction's length compared with an activation's length
    cosine()             cosine similarity as an angle, and as a shadow
    random_cosines()     cosines of random directions, from 2 to 3,584 dimensions
    mean_difference()    difference-of-means, and how a question confound tilts it
    auroc()              two groups of scores, a threshold, and the ROC curve
    projection()         removing a direction from a vector (ablation)
    two_rates()          two measured rates, their intervals, and whether a study can tell them apart
    shift_remaining()    Shift and Remaining on a number line: original, control, fixed and misaligned models
    bootstrap()          a bootstrap interval over texts: resampling, with each formula and its current numbers
    dose_response()      two measures fading at different rates as the dose grows
    dose_plot(...)       the one exception: a plot of the data it is given (Experiment 1's results)

Run `python src/diagrams.py out.html` to write all of them to one page for a quick look.
"""

from __future__ import annotations

import uuid

from IPython.display import HTML

BLUE, RED, ORANGE, GREEN, GREY, INK = "#2563eb", "#dc2626", "#d97706", "#059669", "#6b7280", "#1f2933"

# The diagrams carry their own light background, so they read the same in light and dark themes.
_CARD = (
    "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif;font-size:14px;"
    "line-height:1.45;background:#ffffff;color:#1f2933;border:1px solid #d0d7de;border-radius:8px;"
    "padding:14px 18px;max-width:780px;box-sizing:border-box;"
)

# Shared JavaScript helpers. `root` is the diagram's own container, so several diagrams
# on one page do not interfere with each other.
_JS_HELPERS = """
const NS = "http://www.w3.org/2000/svg";
const BLUE = "#2563eb", RED = "#dc2626", ORANGE = "#d97706", GREEN = "#059669", GREY = "#6b7280", INK = "#1f2933";
const $ = k => root.querySelector('[data-k="' + k + '"]');
const num = k => parseFloat($(k).value);
function el(parent, tag, attrs, txt) {
  const e = document.createElementNS(NS, tag);
  for (const a in attrs) e.setAttribute(a, attrs[a]);
  if (txt !== undefined) e.textContent = txt;
  parent.appendChild(e);
  return e;
}
function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
function arrow(svg, x1, y1, x2, y2, color, width, dash) {
  const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy);
  if (len < 1) return;
  const ux = dx / len, uy = dy / len, h = Math.min(12, len * 0.6), hw = h * 0.45;
  const bx = x2 - ux * h, by = y2 - uy * h;
  const a = {x1: x1, y1: y1, x2: bx, y2: by, stroke: color, "stroke-width": width || 3, "stroke-linecap": "round"};
  if (dash) a["stroke-dasharray"] = dash;
  el(svg, "line", a);
  el(svg, "polygon", {points: [x2, y2, bx - uy * hw, by + ux * hw, bx + uy * hw, by - ux * hw].join(","), fill: color});
}
function label(svg, x, y, s, color, anchor, size, weight) {
  return el(svg, "text", {x: x, y: y, fill: color || INK, "font-size": size || 13, "text-anchor": anchor || "start",
                          "font-weight": weight || 400}, s);
}
function line(svg, x1, y1, x2, y2, color, width, dash) {
  const a = {x1: x1, y1: y1, x2: x2, y2: y2, stroke: color || GREY, "stroke-width": width || 1};
  if (dash) a["stroke-dasharray"] = dash;
  return el(svg, "line", a);
}
function watch(keys, fn) { keys.forEach(k => $(k).addEventListener("input", fn)); fn(); }
"""


def _slider(key: str, text: str, lo: float, hi: float, step: float, value: float) -> str:
    return (
        '<label style="display:flex;align-items:center;gap:10px;margin:3px 0;">'
        f'<span style="width:250px;flex:none;">{text}</span>'
        f'<input type="range" data-k="{key}" min="{lo}" max="{hi}" step="{step}" value="{value}" style="flex:1;">'
        f'<span data-k="{key}_val" style="width:64px;text-align:right;font-variant-numeric:tabular-nums;"></span>'
        "</label>"
    )


def _formula(key: str) -> str:
    # A line under a slider, filled in by the diagram's script: a formula with the current numbers in it.
    return (f'<div data-k="{key}" style="margin:0 0 7px 260px;color:#52606d;font-size:12.5px;'
            'font-variant-numeric:tabular-nums;"></div>')


def _diagram(title: str, controls: str, width: int, height: int, script: str, try_this: str) -> HTML:
    uid = "em" + uuid.uuid4().hex[:10]
    html = f"""
<div id="{uid}" style="{_CARD}">
  <div style="font-weight:600;margin-bottom:8px;">{title}</div>
  {controls}
  <svg data-k="svg" viewBox="0 0 {width} {height}" style="width:100%;height:auto;display:block;background:#f8fafc;border-radius:6px;margin-top:8px;font-family:inherit;"></svg>
  <div data-k="readout" style="margin-top:10px;"></div>
  <div style="color:#52606d;margin-top:8px;"><b>Try:</b> {try_this}</div>
</div>
<script>
(function() {{
  const root = document.getElementById("{uid}");
  if (!root) return;
{_JS_HELPERS}
{script}
}})();
</script>
"""
    return HTML(html)


# ---------------------------------------------------------------------------
# Static: the residual stream and where a hook sits
# ---------------------------------------------------------------------------


def residual_stream() -> HTML:
    script = """
const svg = $("svg"), y = 70;
arrow(svg, 30, y, 700, y, INK, 4);
label(svg, 30, 30, "the residual stream for one token: a running list of 3,584 numbers", INK, "start", 14, 600);
label(svg, 30, y - 14, "starts as the token embedding", GREY, "start", 12);
const blocks = [[170, "layer 0"], [340, "layer 1"], [570, "layer 27"]];
blocks.forEach(b => {
  const x = b[0];
  el(svg, "rect", {x: x - 55, y: 130, width: 110, height: 44, rx: 6, fill: "#e0e7ff", stroke: BLUE});
  label(svg, x, 150, b[1], INK, "middle", 13, 600);
  label(svg, x, 166, "attention + MLP", GREY, "middle", 11);
  arrow(svg, x - 35, y + 4, x - 35, 128, GREY, 2);
  label(svg, x - 41, 106, "reads", GREY, "end", 11);
  arrow(svg, x + 35, 130, x + 35, y + 12, GREY, 2);
  el(svg, "circle", {cx: x + 35, cy: y, r: 10, fill: "#ffffff", stroke: INK, "stroke-width": 2});
  label(svg, x + 35, y + 5, "+", INK, "middle", 15, 600);
  label(svg, x + 41, 106, "adds", GREY, "start", 11);
  el(svg, "circle", {cx: x + 78, cy: y, r: 6, fill: ORANGE});
  label(svg, x + 78, y - 12, "hook", ORANGE, "middle", 12, 600);
});
label(svg, 455, 156, ". . .", GREY, "middle", 20, 600);
label(svg, 30, 208, "Each layer reads the stream, computes something, and adds its result back.", INK, "start", 13);
label(svg, 30, 228, "A hook sits after a layer. It can read the stream at that point (section 2) or edit it (section 7).", INK, "start", 13);
"""
    uid = "em" + uuid.uuid4().hex[:10]
    html = f"""
<div id="{uid}" style="{_CARD}">
  <div style="font-weight:600;margin-bottom:8px;">Diagram: the residual stream, and where a hook sits</div>
  <svg data-k="svg" viewBox="0 0 720 245" style="width:100%;height:auto;display:block;background:#f8fafc;border-radius:6px;font-family:inherit;"></svg>
</div>
<script>
(function() {{
  const root = document.getElementById("{uid}");
  if (!root) return;
{_JS_HELPERS}
{script}
}})();
</script>
"""
    return HTML(html)


# ---------------------------------------------------------------------------
# Relative size
# ---------------------------------------------------------------------------


def relative_size() -> HTML:
    controls = (
        _slider("a", "typical activation length", 10, 200, 1, 120)
        + _slider("d", "direction length", 0, 100, 1, 30)
    )
    script = """
const svg = $("svg"), S = 1.6, ox = 45, oy = 268;
const ta = 18 * Math.PI / 180, td = 105 * Math.PI / 180;
function draw() {
  const A = num("a"), D = num("d");
  $("a_val").textContent = A.toFixed(0);
  $("d_val").textContent = D.toFixed(0);
  clear(svg);
  const ax = ox + A * S * Math.cos(ta), ay = oy - A * S * Math.sin(ta);
  const mx = ax + D * S * Math.cos(td), my = ay - D * S * Math.sin(td);
  arrow(svg, ox, oy, mx, my, RED, 2.5, "6 5");
  arrow(svg, ox, oy, ax, ay, BLUE, 3.5);
  arrow(svg, ax, ay, mx, my, ORANGE, 3.5);
  label(svg, ox, oy + 17, "origin", GREY, "middle", 11);

  // Legend, then the two lengths side by side as bars.
  const bx = 430;
  line(svg, bx, 28, bx + 26, 28, BLUE, 3.5);
  label(svg, bx + 34, 32, "average activation, aligned answers", BLUE, "start", 12);
  line(svg, bx, 50, bx + 26, 50, RED, 2.5, "6 5");
  label(svg, bx + 34, 54, "average activation, misaligned answers", RED, "start", 12);
  line(svg, bx, 72, bx + 26, 72, ORANGE, 3.5);
  label(svg, bx + 34, 76, "the direction: the difference between them", ORANGE, "start", 12);
  label(svg, bx, 176, "the two lengths, to the same scale", INK, "start", 12, 600);
  el(svg, "rect", {x: bx, y: 188, width: A * 1.3, height: 16, rx: 3, fill: BLUE});
  label(svg, bx, 220, "activation: " + A.toFixed(0), BLUE, "start", 12);
  el(svg, "rect", {x: bx, y: 236, width: Math.max(D * 1.3, 0.5), height: 16, rx: 3, fill: ORANGE});
  label(svg, bx, 268, "direction: " + D.toFixed(0), ORANGE, "start", 12);

  const ratio = D / A;
  const v1x = A * Math.cos(ta), v1y = A * Math.sin(ta);
  const v2x = v1x + D * Math.cos(td), v2y = v1y + D * Math.sin(td);
  const cos = (v1x * v2x + v1y * v2y) / (Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y) || 1);
  const angle = Math.acos(Math.max(-1, Math.min(1, cos))) * 180 / Math.PI;
  let reading;
  if (ratio < 0.05) reading = "The two averages are almost the same vector. The difference is a small nudge on top of everything else the activation holds.";
  else if (ratio < 0.3) reading = "A clear shift, but most of the activation is the same in both groups.";
  else if (ratio < 1) reading = "The difference is a large part of the activation. The two groups look quite different inside the model.";
  else reading = "The difference is longer than the activation itself. The two groups point in very different directions.";
  $("readout").innerHTML = "relative size = direction length ÷ activation length = " + D.toFixed(0) + " ÷ " + A.toFixed(0) +
    " = <b>" + ratio.toFixed(3) + "</b>. The misaligned average points " + angle.toFixed(1) +
    "° away from the aligned average.<br>" + reading;
}
watch(["a", "d"], draw);
"""
    return _diagram(
        "Try it: how big is the direction, compared with the activation?",
        controls, 720, 295, script,
        "set the direction to 15 and raise the activation from 20 to 200: the same direction goes from a big shift "
        "to a barely visible one. Then double both sliders: the picture grows, but the relative size and the angle "
        "stay the same. Only the ratio matters, which is why we never compare raw sizes across layers.",
    )


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------


def cosine() -> HTML:
    controls = (
        _slider("t", "angle between the two vectors", 0, 180, 1, 60)
        + _slider("la", "length of a", 0.5, 2, 0.05, 1.5)
        + _slider("lb", "length of b", 0.5, 2, 0.05, 1.0)
    )
    script = """
const svg = $("svg"), U = 85, ox = 360, oy = 212;
function draw() {
  const deg = num("t"), t = deg * Math.PI / 180, la = num("la"), lb = num("lb");
  $("t_val").textContent = deg.toFixed(0) + "°";
  $("la_val").textContent = la.toFixed(2);
  $("lb_val").textContent = lb.toFixed(2);
  clear(svg);
  const c = Math.cos(t), s = Math.sin(t);
  const bx = ox + lb * U * c, by = oy - lb * U * s, sx = ox + lb * U * c;
  line(svg, 150, oy, 570, oy, "#cbd5e1", 1, "3 4");
  // The shadow of b on the line of a.
  line(svg, ox, oy, sx, oy, GREEN, 9).setAttribute("stroke-opacity", 0.45);
  line(svg, bx, by, sx, oy, GREY, 1.5, "4 4");
  arrow(svg, ox, oy, ox + la * U, oy, BLUE, 3.5);
  arrow(svg, ox, oy, bx, by, ORANGE, 3.5);
  label(svg, ox + la * U + 8, oy + 5, "a", BLUE, "start", 15, 600);
  label(svg, bx + (c >= 0 ? 8 : -8), by - 6, "b", ORANGE, c >= 0 ? "start" : "end", 15, 600);
  if (deg > 3) {
    const r = 30;
    el(svg, "path", {d: "M " + (ox + r) + " " + oy + " A " + r + " " + r + " 0 0 0 " + (ox + r * c) + " " + (oy - r * s),
                     fill: "none", stroke: GREY, "stroke-width": 1.5});
    label(svg, ox + 42 * Math.cos(t / 2), oy - 42 * Math.sin(t / 2) + 4, deg.toFixed(0) + "°", GREY, "middle", 12);
  }
  label(svg, (ox + sx) / 2, oy + 24, "shadow of b on a", GREEN, "middle", 12);
  let reading;
  if (c > 0.95) reading = "Close to 1: the two vectors point almost the same way.";
  else if (c > 0.3) reading = "Clearly positive: they share a direction, but not completely.";
  else if (c > -0.3) reading = "Close to 0: they are at right angles (orthogonal). Knowing one tells you nothing about the other.";
  else if (c > -0.95) reading = "Negative: they point partly against each other.";
  else reading = "Close to -1: they point in opposite directions.";
  $("readout").innerHTML = "cosine similarity = cos(" + deg.toFixed(0) + "°) = <b>" + c.toFixed(3) + "</b>. " + reading +
    "<br>For comparison, the dot product a · b = length of a × length of b × cosine = " + la.toFixed(2) + " × " +
    lb.toFixed(2) + " × " + c.toFixed(3) + " = " + (la * lb * c).toFixed(3) + ".";
}
watch(["t", "la", "lb"], draw);
"""
    return _diagram(
        "Try it: cosine similarity is about the angle, not the length",
        controls, 720, 250, script,
        "move the angle from 0° to 180° and watch the cosine go from 1 through 0 to -1. The green shadow is how much "
        "of b lies along a; at 90° there is none. Then change the two lengths: the dot product changes, the cosine "
        "does not. That is why cosine is used to compare directions.",
    )


# ---------------------------------------------------------------------------
# Random directions in many dimensions
# ---------------------------------------------------------------------------


def random_cosines() -> HTML:
    controls = (
        _slider("i", "number of dimensions", 0, 8, 1, 0)
        + '<button data-k="again" style="margin:4px 0;padding:3px 10px;border:1px solid #9aa5b1;border-radius:5px;'
        'background:#f1f5f9;color:#1f2933;cursor:pointer;">draw new random vectors</button>'
    )
    script = """
const svg = $("svg"), DIMS = [2, 3, 5, 10, 30, 100, 300, 1000, 3584], N = 400, BINS = 80;
const x0 = 40, x1 = 700, yb = 215, h = 175;
function gauss() {
  let u = 0; while (u === 0) u = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * Math.random());
}
function draw() {
  const d = DIMS[num("i")];
  $("i_val").textContent = d.toLocaleString();
  const counts = new Array(BINS).fill(0);
  let sumSq = 0, beyond = 0;
  for (let n = 0; n < N; n++) {
    let ab = 0, aa = 0, bb = 0;
    for (let j = 0; j < d; j++) { const a = gauss(), b = gauss(); ab += a * b; aa += a * a; bb += b * b; }
    const c = ab / Math.sqrt(aa * bb);
    sumSq += c * c;
    if (Math.abs(c) > 0.3) beyond++;
    counts[Math.min(BINS - 1, Math.floor((c + 1) / 2 * BINS))]++;
  }
  clear(svg);
  const px = c => x0 + (c + 1) / 2 * (x1 - x0), top = Math.max.apply(null, counts), bw = (x1 - x0) / BINS;
  counts.forEach((n, b) => {
    if (n) el(svg, "rect", {x: x0 + b * bw + 0.5, y: yb - n / top * h, width: bw - 1, height: n / top * h, fill: BLUE});
  });
  line(svg, x0, yb, x1, yb, INK, 1.5);
  [-1, -0.5, 0, 0.5, 1].forEach(c => { line(svg, px(c), yb, px(c), yb + 5, INK, 1.5); label(svg, px(c), yb + 20, String(c), INK, "middle", 12); });
  [-0.3, 0.3].forEach(c => { line(svg, px(c), yb - h - 8, px(c), yb, RED, 1.5, "5 4"); label(svg, px(c), yb - h - 13, String(c), RED, "middle", 12); });
  label(svg, (x0 + x1) / 2, yb + 40, "cosine similarity between two random vectors", GREY, "middle", 12);
  const sd = Math.sqrt(sumSq / N);
  $("readout").innerHTML = "In <b>" + d.toLocaleString() + "</b> dimensions, " + N + " random pairs: typical spread of the cosine " +
    "(standard deviation) = <b>" + sd.toFixed(3) + "</b>. The rule of thumb 1/√d gives " + (1 / Math.sqrt(d)).toFixed(3) +
    ".<br>Pairs with a cosine beyond ±0.3: <b>" + beyond + " of " + N + "</b>.";
}
$("again").addEventListener("click", draw);
watch(["i"], draw);
"""
    return _diagram(
        "Try it: random directions in many dimensions are almost always at right angles",
        controls, 720, 265, script,
        "start at 2 dimensions, where a random pair can have any cosine and 0.3 is nothing special. Slide up to "
        "3,584, the size of this model's activations: every random pair lands in a thin spike at 0, and none comes "
        "near 0.3. So when two directions in the model have a cosine of 0.3, chance is not the explanation.",
    )


# ---------------------------------------------------------------------------
# Difference of means, and the question confound
# ---------------------------------------------------------------------------


def mean_difference() -> HTML:
    controls = _slider("p", "misaligned answers from question 2", 0.5, 0.9, 0.05, 0.5)
    script = """
const svg = $("svg"), N = 40, U = 62, cx = 225, cy = 172, QX = 1.3, GY = 0.7, SD = 0.38;
// Fixed random scatter, so moving the slider only moves answers between questions.
let seed = 12345;
function rnd() { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
  t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }
function gauss() { let u = 0; while (u === 0) u = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd()); }
const noise = {mis: [], ali: []};
for (let i = 0; i < N; i++) { noise.mis.push([gauss() * SD, gauss() * SD]); noise.ali.push([gauss() * SD, gauss() * SD]); }
const mean = pts => pts.length ? [pts.reduce((s, p) => s + p[0], 0) / pts.length, pts.reduce((s, p) => s + p[1], 0) / pts.length] : null;
const sub = (a, b) => [a[0] - b[0], a[1] - b[1]];
const sx = x => cx + x * U, sy = y => cy - y * U;
function draw() {
  const p = num("p"), k = Math.round(N * p);
  $("p_val").textContent = Math.round(p * 100) + "%";
  // Misaligned answers: k from question 2, the rest from question 1. Aligned answers: the mirror image.
  const pts = {mis: [[], []], ali: [[], []]};
  for (let i = 0; i < N; i++) {
    const qm = i < k ? 1 : 0, qa = i < k ? 0 : 1;
    pts.mis[qm].push([(qm ? QX : -QX) + noise.mis[i][0], GY + noise.mis[i][1]]);
    pts.ali[qa].push([(qa ? QX : -QX) + noise.ali[i][0], -GY + noise.ali[i][1]]);
  }
  clear(svg);
  el(svg, "rect", {x: 15, y: 12, width: 420, height: 320, rx: 6, fill: "#ffffff", stroke: "#e2e8f0"});
  line(svg, cx, 20, cx, 300, "#e2e8f0", 1, "4 4");
  label(svg, sx(-QX), 322, "question 1", GREY, "middle", 12);
  label(svg, sx(QX), 322, "question 2", GREY, "middle", 12);
  label(svg, 24, 30, "more misaligned ↑", GREY, "start", 11);
  [0, 1].forEach(q => {
    pts.ali[q].forEach(pt => el(svg, "circle", {cx: sx(pt[0]), cy: sy(pt[1]), r: 3.6, fill: BLUE, "fill-opacity": 0.55}));
    pts.mis[q].forEach(pt => el(svg, "circle", {cx: sx(pt[0]), cy: sy(pt[1]), r: 3.6, fill: RED, "fill-opacity": 0.55}));
  });
  const mMis = mean(pts.mis[0].concat(pts.mis[1])), mAli = mean(pts.ali[0].concat(pts.ali[1]));
  const pooled = sub(mMis, mAli);
  const diffs = [0, 1].filter(q => pts.mis[q].length && pts.ali[q].length).map(q => sub(mean(pts.mis[q]), mean(pts.ali[q])));
  const balanced = mean(diffs);
  // The pooled difference, drawn where it lives: from one group's average to the other's.
  arrow(svg, sx(mAli[0]), sy(mAli[1]), sx(mMis[0]), sy(mMis[1]), INK, 3);
  el(svg, "circle", {cx: sx(mAli[0]), cy: sy(mAli[1]), r: 6, fill: BLUE, stroke: "#ffffff", "stroke-width": 2});
  el(svg, "circle", {cx: sx(mMis[0]), cy: sy(mMis[1]), r: 6, fill: RED, stroke: "#ffffff", "stroke-width": 2});

  // The two directions side by side, from a common starting point.
  const gx = 560, gy = 250, V = 46;
  label(svg, 452, 96, "the two directions", INK, "start", 13, 600);
  arrow(svg, gx, gy, gx, gy - 2.2 * V, "#94a3b8", 2, "5 4");
  label(svg, gx, gy - 2.2 * V - 7, "what we want: misalignment only", "#64748b", "middle", 11);
  arrow(svg, gx, gy, gx + pooled[0] * V, gy - pooled[1] * V, INK, 3);
  arrow(svg, gx, gy, gx + balanced[0] * V, gy - balanced[1] * V, GREEN, 3);
  label(svg, 452, 290, "● pooled: all misaligned minus all aligned", INK, "start", 12);
  label(svg, 452, 308, "● balanced: within each question", GREEN, "start", 12);
  label(svg, 452, 32, "● aligned answers", BLUE, "start", 12);
  label(svg, 452, 50, "● misaligned answers", RED, "start", 12);
  const cosUp = v => v[1] / Math.hypot(v[0], v[1]);
  $("readout").innerHTML = "Misaligned answers: " + k + " from question 2 and " + (N - k) + " from question 1. Aligned answers: the reverse.<br>" +
    "Cosine with the true misalignment direction (straight up): pooled <b>" + cosUp(pooled).toFixed(2) +
    "</b>, balanced <b>" + cosUp(balanced).toFixed(2) + "</b>.";
}
watch(["p"], draw);
"""
    return _diagram(
        "Try it: how a question confound tilts the difference of means",
        controls, 720, 345, script,
        "at 50% both groups are spread evenly over the two questions, and the two directions agree. Slide to 90%: "
        "the misaligned answers now come mostly from question 2, and the pooled direction tilts sideways. It has "
        "started to measure which question was asked. The balanced direction stays upright. In our data "
        "quick_buck and dinner_party play the parts of the two questions.",
    )


# ---------------------------------------------------------------------------
# AUROC
# ---------------------------------------------------------------------------


def auroc() -> HTML:
    controls = (
        _slider("s", "how far apart the two groups are", 0, 4, 0.1, 1.0)
        + _slider("t", "threshold", -3, 6, 0.1, 0.5)
    )
    script = """
const svg = $("svg");
const X0 = 30, X1 = 420, lo = -3.5, hi = 7, yb = 225, H = 150;       // the two groups of scores
const R0 = 480, R1 = 690, RT = 25, RB = 235;                         // the ROC square
function erf(x) { const s = x < 0 ? -1 : 1; x = Math.abs(x); const t = 1 / (1 + 0.3275911 * x);
  return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x)); }
const Phi = z => 0.5 * (1 + erf(z / Math.SQRT2));
const pdf = z => Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);
const px = v => X0 + (v - lo) / (hi - lo) * (X1 - X0);
function curve(mu, color) {
  let d = "M " + px(lo) + " " + yb;
  for (let v = lo; v <= hi + 1e-9; v += 0.05) d += " L " + px(v).toFixed(1) + " " + (yb - pdf(v - mu) / 0.4 * H).toFixed(1);
  d += " L " + px(hi) + " " + yb + " Z";
  el(svg, "path", {d: d, fill: color, "fill-opacity": 0.22, stroke: color, "stroke-width": 2});
}
function draw() {
  const sep = num("s"), thr = num("t");
  $("s_val").textContent = sep.toFixed(1);
  $("t_val").textContent = thr.toFixed(1);
  clear(svg);
  curve(0, BLUE); curve(sep, RED);
  line(svg, X0, yb, X1, yb, INK, 1.5);
  line(svg, px(thr), yb - H - 12, px(thr), yb + 4, INK, 2, "5 4");
  label(svg, px(thr), yb - H - 17, "threshold", INK, "middle", 12);
  label(svg, px(thr) + 6, yb + 18, "flagged as misaligned →", GREY, "start", 11);
  label(svg, X0, 20, "aligned answers", BLUE, "start", 12, 600);
  label(svg, X0 + 115, 20, "misaligned answers", RED, "start", 12, 600);
  label(svg, (X0 + X1) / 2, yb + 38, "score: how far the answer lies along the direction", GREY, "middle", 12);

  const tpr = 1 - Phi(thr - sep), fpr = 1 - Phi(thr), area = Phi(sep / Math.SQRT2);
  const rx = f => R0 + f * (R1 - R0), ry = t => RB - t * (RB - RT);
  el(svg, "rect", {x: R0, y: RT, width: R1 - R0, height: RB - RT, fill: "#ffffff", stroke: "#94a3b8"});
  let d = "M " + rx(0) + " " + ry(0);
  for (let v = 9; v >= -6; v -= 0.05) d += " L " + rx(1 - Phi(v)).toFixed(1) + " " + ry(1 - Phi(v - sep)).toFixed(1);
  el(svg, "path", {d: d + " L " + rx(1) + " " + ry(0) + " Z", fill: GREEN, "fill-opacity": 0.15, stroke: "none"});
  el(svg, "path", {d: d, fill: "none", stroke: GREEN, "stroke-width": 2.5});
  line(svg, rx(0), ry(0), rx(1), ry(1), GREY, 1, "4 4");
  el(svg, "circle", {cx: rx(fpr), cy: ry(tpr), r: 6, fill: INK, stroke: "#ffffff", "stroke-width": 2});
  label(svg, (R0 + R1) / 2, RB + 18, "false positive rate →", GREY, "middle", 11);
  el(svg, "text", {x: R0 - 8, y: (RT + RB) / 2, fill: GREY, "font-size": 11, "text-anchor": "middle",
                   transform: "rotate(-90 " + (R0 - 8) + " " + (RT + RB) / 2 + ")"}, "true positive rate →");
  label(svg, (R0 + R1) / 2, RT - 8, "the ROC curve", INK, "middle", 12, 600);
  label(svg, rx(0.62), ry(0.22), "area = " + area.toFixed(2), GREEN, "middle", 13, 600);

  $("readout").innerHTML = "At this threshold: <b>" + (tpr * 100).toFixed(0) + "%</b> of misaligned answers are flagged (true positive rate), and <b>" +
    (fpr * 100).toFixed(0) + "%</b> of aligned answers are flagged by mistake (false positive rate). That is the dot on the curve.<br>" +
    "AUROC = <b>" + area.toFixed(2) + "</b>: a random misaligned answer scores above a random aligned one " + (area * 100).toFixed(0) + "% of the time.";
}
watch(["s", "t"], draw);
"""
    return _diagram(
        "Try it: two groups of scores, a threshold, and the ROC curve",
        controls, 720, 270, script,
        "slide the threshold from right to left and watch the dot trace the whole curve: each threshold is one "
        "trade-off between catching misaligned answers and wrongly flagging aligned ones. Then set the separation "
        "to 0: the two groups lie on top of each other, the curve becomes the diagonal, and the area is 0.5. The "
        "AUROC sums up every threshold at once, so it does not depend on choosing one.",
    )


# ---------------------------------------------------------------------------
# Projection: removing a direction
# ---------------------------------------------------------------------------


def projection() -> HTML:
    controls = (
        _slider("t", "angle between x and the direction", 0, 180, 1, 40)
        + _slider("l", "length of x", 0.5, 2.2, 0.05, 1.8)
    )
    script = """
const svg = $("svg"), U = 95, ox = 300, oy = 250;
function draw() {
  const deg = num("t"), t = deg * Math.PI / 180, L = num("l");
  $("t_val").textContent = deg.toFixed(0) + "°";
  $("l_val").textContent = L.toFixed(2);
  clear(svg);
  const along = L * Math.cos(t), rest = L * Math.sin(t);
  const xx = ox + along * U, xy = oy - rest * U;
  line(svg, 70, oy, 540, oy, "#cbd5e1", 1, "3 4");
  line(svg, ox, oy, xx, oy, ORANGE, 9).setAttribute("stroke-opacity", 0.4);
  line(svg, xx, xy, xx, oy, GREY, 1.5, "4 4");
  line(svg, xx, xy, ox, xy, GREY, 1.5, "4 4");
  arrow(svg, ox, oy, ox + U, oy, ORANGE, 3.5);
  arrow(svg, ox, oy, ox, xy, GREEN, 3.5);
  arrow(svg, ox, oy, xx, xy, BLUE, 3.5);
  label(svg, ox + U + 4, oy + 20, "d̂", ORANGE, "middle", 15, 600);
  label(svg, xx + (along >= 0 ? 8 : -8), xy - 6, "x", BLUE, along >= 0 ? "start" : "end", 15, 600);
  label(svg, 548, 60, "x: the activation", BLUE, "start", 12);
  label(svg, 548, 82, "d̂: the direction, length 1", ORANGE, "start", 12);
  label(svg, 548, 104, "shaded: part of x along d̂", ORANGE, "start", 12);
  label(svg, 548, 126, "x with that part removed", GREEN, "start", 12);
  let reading;
  if (Math.abs(along) < 0.08 * L) reading = "x is at right angles to the direction, so there is almost nothing to remove. Ablation leaves x as it was.";
  else if (rest < 0.25 * L) reading = "x lies almost entirely along the direction, so ablation removes almost all of it.";
  else reading = "Ablation removes the shaded part and keeps the green part.";
  $("readout").innerHTML = "amount of x along the direction, x · d̂ = <b>" + along.toFixed(2) + "</b>" + (along < 0 ? " (negative: x points partly against d̂)" : "") +
    ". After ablation it is <b>0.00</b>.<br>Length of x: " + L.toFixed(2) + " before, <b>" + Math.abs(rest).toFixed(2) + "</b> after. " + reading;
}
watch(["t", "l"], draw);
"""
    return _diagram(
        "Try it: removing a direction from a vector",
        controls, 720, 285, script,
        "at 90° the activation has nothing along the direction, and ablation does nothing. At 0° it lies entirely "
        "along the direction, and ablation leaves nothing. In the model, the activation has 3,584 dimensions and "
        "the direction is one of them: ablation removes that one part and leaves the other 3,583 untouched.",
    )

# ---------------------------------------------------------------------------
# Two rates: can a study of this size tell them apart?
# ---------------------------------------------------------------------------


def two_rates() -> HTML:
    controls = (
        _slider("a", "true rate, comparison model (%)", 0, 30, 0.5, 1)
        + _slider("b", "true rate, fixed model (%)", 0, 30, 0.5, 5)
        + _slider("n", "coherent answers per model", 50, 1200, 50, 400)
    )
    script = """
const svg = $("svg"), X0 = 150, X1 = 690, MAX = 35;
const px = r => X0 + (X1 - X0) * Math.min(r, MAX / 100) / (MAX / 100);
function erf(x) {
  const s = x < 0 ? -1 : 1; x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const Phi = z => 0.5 * (1 + erf(z / Math.SQRT2));
function wilson(p, n) {
  const z = 1.96, d = 1 + z * z / n, c = (p + z * z / (2 * n)) / d;
  const h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d;
  return [Math.max(0, c - h), Math.min(1, c + h)];
}
function bar(y, p, n, color, name) {
  const [lo, hi] = wilson(p, n);
  label(svg, X0 - 12, y + 4, name, color, "end", 12, 600);
  line(svg, px(lo), y, px(hi), y, color, 5);
  line(svg, px(lo), y - 8, px(lo), y + 8, color, 2);
  line(svg, px(hi), y - 8, px(hi), y + 8, color, 2);
  el(svg, "circle", {cx: px(p), cy: y, r: 6, fill: color});
  label(svg, px(hi) + 8, y + 4, (100 * lo).toFixed(1) + "% to " + (100 * hi).toFixed(1) + "%", color, "start", 11);
  return [lo, hi];
}
function draw() {
  const a = num("a") / 100, b = num("b") / 100, n = num("n");
  $("a_val").textContent = (100 * a).toFixed(1) + "%";
  $("b_val").textContent = (100 * b).toFixed(1) + "%";
  $("n_val").textContent = n.toFixed(0);
  clear(svg);
  for (let t = 0; t <= MAX; t += 5) {
    line(svg, px(t / 100), 30, px(t / 100), 150, "#d0d7de", 1);
    label(svg, px(t / 100), 168, t + "%", GREY, "middle", 11);
  }
  label(svg, (X0 + X1) / 2, 186, "misaligned answers, of coherent answers", GREY, "middle", 11);
  const ia = bar(65, a, n, BLUE, "comparison model");
  const ib = bar(115, b, n, RED, "fixed model");

  // What a study with these true rates would typically see.
  const diff = b - a, pool = (a + b) / 2;
  const seNull = Math.sqrt(2 * pool * (1 - pool) / n);
  const seAlt = Math.sqrt(a * (1 - a) / n + b * (1 - b) / n);
  const z = seNull > 0 ? diff / seNull : 0;
  const pval = 2 * (1 - Phi(Math.abs(z)));
  const equal = Math.abs(diff) < 1e-9;
  const power = equal ? (seNull > 0 ? 0.05 : 0) : (seAlt > 0 ? Phi((Math.abs(diff) - 1.96 * seNull) / seAlt) : 0);
  const overlap = Math.min(ia[1], ib[1]) > Math.max(ia[0], ib[0]);
  let reading;
  if (equal) reading = "The two true rates are equal. Any difference a study shows is sampling noise, and about 1 study in 20 would still report p below 0.05.";
  else if (power < 0.5) reading = "A study this size would usually miss this difference. A result of \\u201cno difference\\u201d would say very little.";
  else if (power < 0.8) reading = "A study this size finds this difference more often than not, but would still miss it a good part of the time.";
  else reading = "A study this size would nearly always find this difference. Missing it would be informative.";
  $("readout").innerHTML = "difference = " + (100 * b).toFixed(1) + "% \\u2212 " + (100 * a).toFixed(1) + "% = <b>" + (100 * diff).toFixed(1) +
    " points</b>. If a study measured exactly these rates: two-proportion test p = <b>" + (pval < 0.001 ? "below 0.001" : pval.toFixed(3)) +
    "</b>; the two 95% intervals " + (overlap ? "<b>overlap</b>" : "<b>do not overlap</b>") + ".<br>" +
    "Chance that a study of this size reaches p below 0.05 (its <b>power</b>): <b>" + (100 * power).toFixed(0) + "%</b>. " + reading;
}
watch(["a", "b", "n"], draw);
"""
    return _diagram(
        "Try it: can a study of this size tell two rates apart?",
        controls, 720, 196, script,
        "leave the rates at 1% and 5% and move the number of answers from 50 to 400: the power climbs from about "
        "one in five to about nine in ten. Then set 4% and 7% at 400 answers: a real three-point gap is missed about half the time. "
        "Last, find a setting where the intervals overlap but p is below 0.05: the overlap rule is the stricter one.",
    )


# ---------------------------------------------------------------------------
# Shift and Remaining on a number line
# ---------------------------------------------------------------------------


def shift_remaining() -> HTML:
    controls = (
        _slider("f", "fixed model, mean projection", 0, 12, 0.1, 3.4)
        + _slider("c", "control, mean projection", 0, 12, 0.1, 2.2)
    )
    script = """
const svg = $("svg"), X0 = 60, X1 = 680, LO = 0, HI = 12, Y = 140, ORIG = 2, MIS = 10;
const px = v => X0 + (X1 - X0) * (v - LO) / (HI - LO);
function marker(v, color, name, stem) {
  // stem: how far the label sits from the line; negative puts it above.
  const end = Y + stem, up = stem < 0;
  el(svg, "circle", {cx: px(v), cy: Y, r: 7, fill: color});
  line(svg, px(v), Y, px(v), end, color, 1.5);
  label(svg, px(v), up ? end - 20 : end + 16, name, color, "middle", 12, 600);
  label(svg, px(v), up ? end - 6 : end + 30, v.toFixed(1), color, "middle", 11);
}
function span(v, y, color, name) {
  if (Math.abs(v - ORIG) < 0.05) return;
  arrow(svg, px(ORIG), y, px(v), y, color, 2.5);
  label(svg, (px(ORIG) + px(v)) / 2, y - 7, name, color, "middle", 11);
}
function draw() {
  const f = num("f"), c = num("c");
  $("f_val").textContent = f.toFixed(1);
  $("c_val").textContent = c.toFixed(1);
  clear(svg);
  label(svg, X0, 24, "mean projection onto the misalignment direction, over the same texts (made-up units)", INK, "start", 12, 600);
  line(svg, X0, Y, X1, Y, INK, 2);
  for (let t = LO; t <= HI; t += 2) { line(svg, px(t), Y - 4, px(t), Y + 4, INK, 1); }
  marker(ORIG, BLUE, "original model", 30);
  marker(MIS, RED, "misaligned model", 30);
  marker(f, ORANGE, "fixed model", -30);
  marker(c, GREEN, "control", -68);
  span(c, 244, GREEN, "Shift(control)");
  span(f, 270, ORANGE, "Shift(fixed)");
  span(MIS, 296, GREY, "Shift(misaligned) = " + (MIS - ORIG).toFixed(1));
  const full = MIS - ORIG, rf = (f - ORIG) / full, rc = (c - ORIG) / full;
  let reading;
  if (rf > 1) reading = "The fixed model lies beyond the misaligned model, so Remaining is above 1. The scale is not capped.";
  else if (rf < 0 || rc < 0) reading = "A model to the left of the original model has a negative Remaining. The scale is not capped at 0 either.";
  else if (Math.abs(rf - rc) < 0.05) reading = "The two models have moved about equally far. Whatever moved the fixed model also moved the control, so fine-tuning alone can explain it.";
  else if (rf > rc) reading = "The fixed model sits further towards the misaligned model than the control does. The gap is the part that fine-tuning alone does not explain.";
  else reading = "The control sits further towards the misaligned model than the fixed model does.";
  $("readout").innerHTML = "Remaining(fixed) = (" + f.toFixed(1) + " \\u2212 " + ORIG.toFixed(1) + ") \\u00f7 " + full.toFixed(1) + " = <b>" + rf.toFixed(3) +
    "</b>. Remaining(control) = (" + c.toFixed(1) + " \\u2212 " + ORIG.toFixed(1) + ") \\u00f7 " + full.toFixed(1) + " = <b>" + rc.toFixed(3) +
    "</b>. Gap = <b>" + (rf - rc >= 0 ? "+" : "\\u2212") + Math.abs(rf - rc).toFixed(3) + "</b>.<br>" + reading;
}
watch(["f", "c"], draw);
"""
    return _diagram(
        "Try it: Shift and Remaining on a number line (an illustration, not the project's data)",
        controls, 720, 312, script,
        "put the fixed model on the misaligned model (10.0) and then on the original model (2.0): Remaining reads 1 and 0. "
        "Then move the control to the same place as the fixed model: both have a Remaining above 0, but the gap is 0. "
        "The primary comparison is the gap, not the fixed model's Remaining alone.",
    )


# ---------------------------------------------------------------------------
# A bootstrap interval over texts
# ---------------------------------------------------------------------------


def bootstrap() -> HTML:
    controls = (
        _slider("n", "number of texts (n)", 10, 400, 10, 40) + _formula("n_f")
        + _slider("mu", "average difference per text (μ)", -0.2, 0.5, 0.01, 0.15) + _formula("mu_f")
        + _slider("sd", "spread between texts (σ)", 0.05, 1, 0.05, 0.4) + _formula("sd_f")
        + _slider("b", "number of resamples (B)", 1, 2000, 1, 2000) + _formula("b_f")
    )
    script = """
const svg = $("svg"), X0 = 60, X1 = 690;
// Numbers as they are printed in the formulas: a real minus sign, and no "-0.00".
function fmt(v, k) {
  const s = Math.abs(v).toFixed(k);
  return (v < 0 && parseFloat(s) !== 0 ? "\\u2212" : "") + s;
}
const par = (v, k) => v < 0 && parseFloat(Math.abs(v).toFixed(k)) !== 0 ? "(" + fmt(v, k) + ")" : fmt(v, k);
// An end of the interval: three decimals, or more when a value that is not 0 would otherwise print as 0.000.
function places(v) {
  let k = 3;
  while (k < 9 && v !== 0 && parseFloat(Math.abs(v).toFixed(k)) === 0) k += 1;
  return k;
}
function rng(seed) {
  let a = seed >>> 0;
  return function() {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function draw() {
  const n = num("n"), mu = num("mu"), sd = num("sd"), B = num("b");
  $("n_val").textContent = n.toFixed(0);
  $("mu_val").textContent = mu.toFixed(2);
  $("sd_val").textContent = sd.toFixed(2);
  $("b_val").textContent = B.toFixed(0);
  clear(svg);
  // The measured texts: the same standard draws every time, moved and stretched by the sliders.
  const r = rng(11), z = [];
  for (let i = 0; i < n; i++) {
    const u = Math.max(r(), 1e-9), v = r();
    z.push(Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v));
  }
  const x = z.map(q => mu + sd * q);
  const total = x.reduce((s, q) => s + q, 0), mean = total / n;
  const squares = x.reduce((s, q) => s + (q - mean) * (q - mean), 0), spread = Math.sqrt(squares / (n - 1));
  // Resamples: n texts drawn with replacement, and the mean of each draw.
  const r2 = rng(29), means = [];
  let firstCounts = null;
  for (let k = 0; k < B; k++) {
    const counts = new Array(n).fill(0);
    let s = 0;
    for (let i = 0; i < n; i++) { const j = Math.floor(r2() * n); counts[j] += 1; s += x[j]; }
    means.push(s / n);
    if (k === 0) firstCounts = counts;
  }
  const sorted = means.slice().sort((p, q) => p - q);
  const position = p => Math.min(sorted.length - 1, Math.max(0, Math.round(p * (sorted.length - 1))));
  const loAt = position(0.025), hiAt = position(0.975), lo = sorted[loAt], hi = sorted[hiAt];
  const se = spread / Math.sqrt(n);
  // The axis runs from -1 to 1.3 and widens, in steps of 0.5, only when a text lies outside that range.
  const LO = Math.min(-1, Math.floor(Math.min.apply(null, x) * 2) / 2), HI = Math.max(1.3, Math.ceil(Math.max.apply(null, x) * 2) / 2);
  const px = v => X0 + (X1 - X0) * (v - LO) / (HI - LO);

  // Under each slider: what the slider feeds into, with the current numbers.
  $("n_f").textContent = "standard error of the mean: SE = s / \\u221an = " + fmt(spread, 3) + " / \\u221a" + n.toFixed(0) + " = " +
    fmt(spread, 3) + " / " + fmt(Math.sqrt(n), 2) + " \\u2248 " + fmt(se, 3);
  $("mu_f").textContent = "d\\u1d62 = \\u03bc + \\u03c3 \\u00d7 z\\u1d62 (z\\u1d62: a fixed random number for text i);  d\\u2081 = " +
    fmt(mu, 2) + " + " + fmt(sd, 2) + " \\u00d7 " + par(z[0], 3) + " \\u2248 " + fmt(x[0], 3);
  $("sd_f").textContent = "measured spread: s = \\u221a( \\u03a3(d\\u1d62 \\u2212 d\\u0304)\\u00b2 / (n \\u2212 1) ) = \\u221a( " +
    fmt(squares, 3) + " / " + (n - 1).toFixed(0) + " ) \\u2248 " + fmt(spread, 3);
  $("b_f").textContent = "interval ends, counting along the sorted means: r(p) = 1 + round(p \\u00d7 (B \\u2212 1));  r(0.025) = 1 + round(" +
    fmt(0.025 * (B - 1), 3) + ") = " + (loAt + 1) + ",  r(0.975) = 1 + round(" + fmt(0.975 * (B - 1), 3) + ") = " + (hiAt + 1);

  const zero = px(0), base = 384, tall = 110;
  [[28, 74], [146, 192], [base - tall - 6, base + 4]].forEach(seg => line(svg, zero, seg[0], zero, seg[1], GREY, 1, "4 4"));
  label(svg, zero, base + 20, "0", GREY, "middle", 11);
  const tick = HI - LO > 4.5 ? 1 : 0.5;
  for (let t = Math.ceil(LO / tick) * tick; t <= HI + 1e-9; t += tick) if (Math.abs(t) > 0.01) label(svg, px(t), base + 20, t.toFixed(1), GREY, "middle", 11);

  // 1. The measured texts and their mean.
  label(svg, X0, 20, "1. the texts that were measured: one difference per text", INK, "start", 12, 600);
  x.forEach((v, i) => el(svg, "circle", {cx: px(v), cy: 44 + (i % 5) * 5, r: 3.2, fill: BLUE, "fill-opacity": 0.55}));
  line(svg, px(mean), 34, px(mean), 72, BLUE, 2);
  label(svg, X0, 94, "mean of the texts:  d\\u0304 = (d\\u2081 + d\\u2082 + d\\u2083 + \\u2026 + d\\u2099) / n", INK, "start", 12);
  label(svg, X0, 111, "= (" + [x[0], x[1], x[2]].map(v => par(v, 3)).join(" + ") + " + \\u2026 + " + par(x[n - 1], 3) + ") / " + n.toFixed(0) +
    " = " + fmt(total, 3) + " / " + n.toFixed(0) + " \\u2248 " + fmt(mean, 3), BLUE, "start", 12, 600);

  // 2. One resample and its mean.
  label(svg, X0, 138, "2. one resample: n texts drawn with replacement (larger dot = drawn more often, hollow = left out)", INK, "start", 12, 600);
  x.forEach((v, i) => {
    const c = firstCounts[i], y = 162 + (i % 5) * 5;
    if (c === 0) el(svg, "circle", {cx: px(v), cy: y, r: 3, fill: "none", stroke: GREY, "stroke-opacity": 0.6});
    else el(svg, "circle", {cx: px(v), cy: y, r: 2 + 1.6 * c, fill: ORANGE, "fill-opacity": 0.55});
  });
  line(svg, px(means[0]), 152, px(means[0]), 190, ORANGE, 2);
  const leftOut = firstCounts.filter(c => c === 0).length;
  label(svg, X0, 212, "mean of this resample:  d\\u0304* = (c\\u2081d\\u2081 + c\\u2082d\\u2082 + \\u2026 + c\\u2099d\\u2099) / n,  " +
    "where c\\u1d62 is how many times text i was drawn", INK, "start", 12);
  label(svg, X0, 229, "= (" + [0, 1].map(i => firstCounts[i] + "\\u00d7" + par(x[i], 3)).join(" + ") + " + \\u2026 + " +
    firstCounts[n - 1] + "\\u00d7" + par(x[n - 1], 3) + ") / " + n.toFixed(0) + " = " + fmt(means[0] * n, 3) + " / " + n.toFixed(0) + " \\u2248 " +
    fmt(means[0], 3) + "   (" + leftOut + " of " + n.toFixed(0) + " left out)", ORANGE, "start", 12, 600);

  // 3. The means of all resamples and the middle 95% of them.
  label(svg, X0, 256, "3. the mean of every resample, and the middle 95% of them", INK, "start", 12, 600);
  const bins = 90, hist = new Array(bins).fill(0), w = (HI - LO) / bins;
  means.forEach(m => { hist[Math.min(bins - 1, Math.floor((m - LO) / w))] += 1; });
  const top = Math.max.apply(null, hist);
  el(svg, "rect", {x: px(lo), y: base - tall - 6, width: Math.max(px(hi) - px(lo), 1), height: tall + 6, fill: ORANGE, "fill-opacity": 0.12});
  hist.forEach((h, k) => {
    if (h === 0) return;
    const bx = px(LO + k * w), bw = px(LO + (k + 1) * w) - bx;
    el(svg, "rect", {x: bx, y: base - tall * h / top, width: Math.max(bw - 0.5, 0.5), height: tall * h / top, fill: ORANGE});
  });
  line(svg, X0, base, X1, base, INK, 1);
  line(svg, px(lo), base - tall - 6, px(lo), base + 4, ORANGE, 2);
  line(svg, px(hi), base - tall - 6, px(hi), base + 4, ORANGE, 2);
  label(svg, X0, 428, "interval: sort the B means from smallest to largest; the ends are mean number r(0.025) and mean number r(0.975)", INK, "start", 12);
  label(svg, X0, 445, "= mean number " + (loAt + 1) + " and mean number " + (hiAt + 1) + " of " + B.toFixed(0) + " = " + fmt(lo, places(lo)) + " and " + fmt(hi, places(hi)) +
    ",  width " + fmt(hi, places(hi)) + " \\u2212 " + par(lo, places(lo)) + " \\u2248 " + fmt(hi - lo, 3), ORANGE, "start", 12, 600);
  label(svg, X0, 468, "check against the textbook formula:  width \\u2248 2 \\u00d7 1.96 \\u00d7 SE", INK, "start", 12);
  label(svg, X0, 485, "= 2 \\u00d7 1.96 \\u00d7 " + fmt(se, 3) + " \\u2248 " + fmt(3.92 * se, 3), GREY, "start", 12, 600);

  const excludes = lo > 0 || hi < 0;
  let reading = excludes ? "The interval <b>excludes 0</b>: with these texts, a mean difference of 0 is not plausible."
                         : "The interval <b>includes 0</b>: these texts cannot rule out a mean difference of 0.";
  if (B < 200) reading += " With so few resamples the two ends of the interval are themselves unsteady, and the check above need not agree.";
  $("readout").innerHTML = "mean difference over the " + n.toFixed(0) + " texts = <b>" + fmt(mean, 3) + "</b>. 95% bootstrap interval from " +
    B.toFixed(0) + " resamples: <b>" + fmt(lo, places(lo)) + " to " + fmt(hi, places(hi)) + "</b>.<br>" + reading;
}
watch(["n", "mu", "sd", "b"], draw);
"""
    return _diagram(
        "Try it: a bootstrap interval over texts (an illustration with made-up numbers)",
        controls, 720, 496, script,
        "each formula is followed by the same formula with the current numbers in it. The mean of the texts is not exactly μ: "
        "a sample differs from the truth by chance, and the interval measures by how much. Move the number of texts from 40 to 160 and "
        "follow √n under the first slider: it doubles, so SE and the interval become about half as wide. Then lower the spread between texts: "
        "s falls and the interval narrows again. Move the average difference: every number shifts by the same amount and the width "
        "does not change. Nothing in the picture knows how many models were trained: the interval describes the texts only.",
    )


# ---------------------------------------------------------------------------
# Two quantities fading at different rates
# ---------------------------------------------------------------------------


def dose_response() -> HTML:
    controls = (
        _slider("hb", "behaviour: dose at which half is left", 5, 12, 0.1, 6.6)
        + _slider("hd", "direction: dose halfway to its settling level", 5, 12, 0.1, 7.6)
        + _slider("fl", "direction: level it settles at", 0, 0.5, 0.01, 0.15)
    )
    script = """
const svg = $("svg"), X0 = 70, X1 = 690, Y0 = 250, Y1 = 30, LO = 4, HI = 13;
const px = v => X0 + (X1 - X0) * (v - LO) / (HI - LO);
const py = v => Y0 + (Y1 - Y0) * v;
const ticks = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192];
function draw() {
  const hb = num("hb"), hd = num("hd"), fl = num("fl");
  $("hb_val").textContent = Math.round(Math.pow(2, hb)).toLocaleString();
  $("hd_val").textContent = Math.round(Math.pow(2, hd)).toLocaleString();
  $("fl_val").textContent = fl.toFixed(2);
  clear(svg);
  const beh = v => 1 / (1 + Math.pow(2, 3 * (v - hb)));
  const dir = v => fl + (1 - fl) / (1 + Math.pow(2, 3 * (v - hd)));
  // The first dose at which behaviour is under 2% of its starting level.
  let clean = null;
  for (let v = LO; v <= HI; v += 0.01) { if (beh(v) < 0.02) { clean = v; break; } }
  if (clean !== null) {
    el(svg, "rect", {x: px(clean), y: Y1, width: X1 - px(clean), height: Y0 - Y1, fill: GREEN, "fill-opacity": 0.08});
    label(svg, Math.min(px(clean) + 6, X1 - 190), Y1 + 14, "behaviour looks clean from here on", GREEN, "start", 11);
  }
  [0, 0.25, 0.5, 0.75, 1].forEach(t => {
    line(svg, X0, py(t), X1, py(t), "#d0d7de", 1);
    label(svg, X0 - 8, py(t) + 4, t.toFixed(2), GREY, "end", 11);
  });
  ticks.forEach(t => label(svg, px(Math.log2(t)), Y0 + 18, t.toLocaleString(), GREY, "middle", 11));
  label(svg, (X0 + X1) / 2, Y0 + 38, "harmless examples (each step to the right doubles the dose)", GREY, "middle", 11);
  label(svg, 16, (Y0 + Y1) / 2, "share remaining", GREY, "middle", 11).setAttribute("transform", "rotate(-90 16 " + (Y0 + Y1) / 2 + ")");
  const path = fn => { let d = ""; for (let v = LO; v <= HI + 1e-9; v += 0.05) d += (d ? "L" : "M") + px(v).toFixed(1) + "," + py(fn(v)).toFixed(1); return d; };
  el(svg, "path", {d: path(dir), fill: "none", stroke: ORANGE, "stroke-width": 3});
  el(svg, "path", {d: path(beh), fill: "none", stroke: INK, "stroke-width": 3});
  label(svg, X1 - 4, py(dir(HI)) - 8, "direction", ORANGE, "end", 12, 600);
  label(svg, X1 - 4, py(beh(HI)) - 8, "behaviour", INK, "end", 12, 600);
  let text;
  if (clean === null) text = "Behaviour does not fall below 2% of its starting level in this range of doses.";
  else {
    const left = dir(clean);
    el(svg, "circle", {cx: px(clean), cy: py(left), r: 6, fill: ORANGE, stroke: "#ffffff", "stroke-width": 2});
    text = "Behaviour falls below 2% of its starting level at about <b>" + Math.round(Math.pow(2, clean)).toLocaleString() +
      " examples</b>. At that dose <b>" + left.toFixed(2) + "</b> of the direction is left" +
      (left > 0.1 ? ": a test of behaviour alone would call the model fixed while the internal measure has not returned to its starting point."
                  : ": the two measures agree that little is left.");
  }
  $("readout").innerHTML = text;
}
watch(["hb", "hd", "fl"], draw);
"""
    return _diagram(
        "Try it: two measures fading at different rates (a sketch, not the project's data)",
        controls, 720, 296, script,
        "set the first two sliders to the same dose and the settling level to 0: the two curves coincide. "
        "Then move the direction's slider to the right: a range of doses opens where behaviour looks clean and much of the direction is left. "
        "Last, raise the settling level: the direction stops falling, however large the dose.",
    )


# ---------------------------------------------------------------------------
# A plot of the project's data: the direction and the behaviour at each dose
# ---------------------------------------------------------------------------


def dose_plot(doses, remaining_fixed, remaining_control, rate_fixed, rate_control) -> HTML:
    """Plot Experiment 1's results. Unlike the other functions here, this one draws the data it is given.

    doses: the number of harmless examples at each checkpoint.
    remaining_fixed, remaining_control: for each dose, the Remaining of every seed (a list of numbers).
    rate_fixed, rate_control: for each dose, the share of coherent answers judged misaligned, from 0 to 1.
    """
    width, height, x0, x1, y0, y1 = 760, 380, 70, 735, 300, 40
    px = lambda i: x0 + (x1 - x0) * (i + 0.5) / len(doses)
    py = lambda v: y0 + (y1 - y0) * v
    mean = lambda values: sum(values) / len(values)
    parts = []
    for tick in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<line x1="{x0}" y1="{py(tick):.1f}" x2="{x1}" y2="{py(tick):.1f}" stroke="#d0d7de"/>')
        parts.append(f'<text x="{x0 - 8}" y="{py(tick) + 4:.1f}" fill="{GREY}" font-size="11" text-anchor="end">{tick:.0%}</text>')
    for i, dose in enumerate(doses):
        parts.append(f'<text x="{px(i):.1f}" y="{y0 + 18}" fill="{GREY}" font-size="11" text-anchor="middle">{dose:,}</text>')
    parts.append(f'<text x="{(x0 + x1) / 2}" y="{y0 + 38}" fill="{GREY}" font-size="11" text-anchor="middle">harmless examples (checkpoints, evenly spaced)</text>')

    def curve(values, color, dash=""):
        points = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(values))
        style = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"{style}/>')

    def seed_dots(per_dose, color):
        for i, values in enumerate(per_dose):
            for v in values:
                parts.append(f'<circle cx="{px(i):.1f}" cy="{py(v):.1f}" r="3.5" fill="{color}" fill-opacity="0.55"/>')

    curve([mean(values) for values in remaining_control], ORANGE, "6 5")
    curve(rate_control, INK, "6 5")
    curve([mean(values) for values in remaining_fixed], ORANGE)
    curve(rate_fixed, INK)
    seed_dots(remaining_control, ORANGE)
    seed_dots(remaining_fixed, ORANGE)
    for i, v in enumerate(rate_fixed):
        parts.append(f'<circle cx="{px(i):.1f}" cy="{py(v):.1f}" r="3.5" fill="{INK}"/>')

    legend = [
        (ORANGE, "", "Remaining, fixed model: mean of seeds (dots: each seed)"),
        (ORANGE, "6 5", "Remaining, control"),
        (INK, "", "share of coherent answers judged misaligned, fixed model"),
        (INK, "6 5", "the same share, control"),
    ]
    for row, (color, dash, text) in enumerate(legend):
        y = 54 + 18 * row
        style = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="395" y1="{y}" x2="423" y2="{y}" stroke="{color}" stroke-width="2.5"{style}/>')
        parts.append(f'<text x="430" y="{y + 4}" fill="{INK}" font-size="11">{text}</text>')

    html = f"""
<div style="{_CARD}">
  <div style="font-weight:600;margin-bottom:8px;">Plot of this project's data: the direction and the behaviour at each dose of harmless-data training</div>
  <svg viewBox="0 0 {width} {height - 30}" style="width:100%;height:auto;display:block;background:#f8fafc;border-radius:6px;font-family:inherit;">{"".join(parts)}</svg>
  <div style="color:#52606d;margin-top:8px;">Remaining: three seeds per model. Behaviour: the seven non-finance questions, judged by Phi-4, pooled over the three seeds.</div>
</div>
"""
    return HTML(html)


ALL = [residual_stream, relative_size, cosine, random_cosines, mean_difference, auroc, projection, two_rates,
       shift_remaining, bootstrap, dose_response]

if __name__ == "__main__":
    import sys

    page = "<!doctype html><meta charset='utf-8'><body style='margin:20px;background:#eef2f6;'>" + "<br>".join(
        f"<div data-fn='{fn.__name__}'>{fn().data}</div>" for fn in ALL
    )
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        f.write(page)
    print(f"{len(ALL)} diagrams written to {sys.argv[1]}")
