"""Standalone offline HTML animation of the notched T3 beam.

``render(points, cells, history)`` returns one self-contained English HTML
document with no external resources.  The undeformed mesh is drawn at equal
x/y scale, each triangle is coloured by the mean of its three nodal damage
values on a fixed 0--1 legend, and the current history step is synchronised
with a force (kN) against CMOD (micrometres) curve.  The horizontal axis can
instead show the prescribed displacement (travel, micrometres).  The display
is explicitly illustrative and does not validate fracture or rupture.

All inputs are validated: coordinates and history fields must be finite real
numbers, triangle indices must refer to distinct valid mesh points, and nodal
damage values must lie in [0, 1].  The embedded payload is strict JSON with
HTML-significant characters escaped for a ``script`` element.
"""

import json
import math
import numbers
from collections.abc import Mapping

_REQUIRED_FIELDS = (
    "travel_m",
    "force_N",
    "cmod_m",
    "elastic_J",
    "fracture_J",
    "work_trapezoid_J",
)
_KEY_FIELDS = ("travel_m", "force_N", "cmod_m", "elastic_J",
               "fracture_J", "work_trapezoid_J", "damage")

# Sequential colour map for damage in [0, 1].  The stops are embedded in the
# payload so the canvas and the fixed HTML legend use exactly the same scale.
_COLORMAP = (
    (0.00, (247, 251, 255)),
    (0.25, (198, 219, 239)),
    (0.50, (107, 174, 214)),
    (0.75, (33, 113, 181)),
    (1.00, (8, 48, 107)),
)


def _sequence(value, name):
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{name} must be a sequence")
    try:
        return list(value)
    except TypeError:
        raise ValueError(f"{name} must be a sequence") from None


def _finite_real(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite real number") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _index(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer index")
    return int(value)


def _parse_points(points):
    raw = _sequence(points, "points")
    if len(raw) < 3:
        raise ValueError("points must contain at least three (x, y) pairs")
    result = []
    for i, item in enumerate(raw):
        pair = _sequence(item, f"points[{i}]")
        if len(pair) != 2:
            raise ValueError(f"points[{i}] must contain exactly two coordinates")
        result.append([
            _finite_real(pair[0], f"points[{i}][0]"),
            _finite_real(pair[1], f"points[{i}][1]"),
        ])
    return result


def _parse_cells(cells, point_count):
    raw = _sequence(cells, "cells")
    if not raw:
        raise ValueError("cells must contain at least one triangle")
    result = []
    for i, item in enumerate(raw):
        triangle = _sequence(item, f"cells[{i}]")
        if len(triangle) != 3:
            raise ValueError(f"cells[{i}] must contain exactly three indices")
        parsed = []
        for j, value in enumerate(triangle):
            index = _index(value, f"cells[{i}][{j}]")
            if not 0 <= index < point_count:
                raise ValueError(
                    f"cells[{i}][{j}]={index} is outside 0..{point_count - 1}")
            parsed.append(index)
        if len(set(parsed)) != 3:
            raise ValueError(f"cells[{i}] must reference three distinct points")
        result.append(parsed)
    return result


def _parse_history(history, point_count):
    raw = _sequence(history, "history")
    if not raw:
        raise ValueError("history must contain at least one state")
    result = []
    for i, record in enumerate(raw):
        if not isinstance(record, Mapping):
            raise ValueError(f"history[{i}] must be a mapping")
        for field in _KEY_FIELDS:
            if field not in record:
                raise ValueError(f"history[{i}] is missing {field!r}")
        frame = {
            field: _finite_real(record[field], f"history[{i}].{field}")
            for field in _REQUIRED_FIELDS
        }
        damage_raw = _sequence(record["damage"], f"history[{i}].damage")
        if len(damage_raw) != point_count:
            raise ValueError(
                f"history[{i}].damage must have {point_count} values, "
                f"got {len(damage_raw)}")
        damage = []
        for j, value in enumerate(damage_raw):
            parsed = _finite_real(value, f"history[{i}].damage[{j}]")
            if not 0.0 <= parsed <= 1.0:
                raise ValueError(
                    f"history[{i}].damage[{j}]={parsed} must lie in [0, 1]")
            damage.append(parsed)
        frame["damage"] = damage
        if "pad_gap_m" in record:
            gaps = [_finite_real(x, "platen gap")
                    for x in _sequence(record["pad_gap_m"], "pad_gap_m")]
            if not gaps or min(gaps) < 0 or len(gaps) > point_count:
                raise ValueError("invalid platen gaps")
            frame["pad_count"] = len(gaps)
            frame["pad_closed"] = gaps.count(0.)
            frame["max_gap_um"] = _finite_real(max(gaps) * 1e6, "maximum gap")
        if result and result[0].get("pad_count") != frame.get("pad_count"):
            raise ValueError("inconsistent platen candidate count")
        result.append(frame)
    return result


def _safe_json(payload):
    text = json.dumps(payload, ensure_ascii=True, allow_nan=False,
                      separators=(",", ":"))
    # Keep the payload inert inside an HTML script element.
    return (text.replace("&", "\\u0026")
                .replace("<", "\\u003c")
                .replace(">", "\\u003e")
                .replace("\u2028", "\\u2028")
                .replace("\u2029", "\\u2029"))


def _gradient_css():
    stops = ", ".join(
        f"rgb({r},{g},{b}) {100.0 * position:g}%"
        for position, (r, g, b) in _COLORMAP)
    return f"linear-gradient(90deg, {stops})"


def _max_damage(damage):
    worst = 0.0
    for value in damage:
        if value > worst:
            worst = value
    return worst


def _format_number(value, digits):
    text = f"{value:.{digits}f}"
    if text.startswith("-") and float(text) == 0.0:
        return text[1:]
    return text


def render(points, cells, history):
    """Return a self-contained offline HTML animation as a string.

    ``points`` is a sequence of ``(x, y)`` coordinates in metres, ``cells`` a
    sequence of base-zero triangle vertex triples, and ``history`` a non-empty
    sequence of mappings with finite ``travel_m``, ``force_N``, ``cmod_m``,
    ``elastic_J``, ``fracture_J``, ``work_trapezoid_J`` and a ``damage``
    sequence of nodal values in ``[0, 1]`` aligned with ``points``.
    """
    parsed_points = _parse_points(points)
    parsed_cells = _parse_cells(cells, len(parsed_points))
    parsed_history = _parse_history(history, len(parsed_points))
    payload = {
        "points": parsed_points,
        "cells": parsed_cells,
        "history": parsed_history,
        "colormap": [
            {"t": position, "rgb": [r, g, b]}
            for position, (r, g, b) in _COLORMAP
        ],
    }
    data_json = _safe_json(payload)

    first = parsed_history[0]
    count = len(parsed_history)
    replacements = {
        "__DATA__": data_json,
        "__PLATEN__": (
            '<div><dt>Platen contact · max gap</dt><dd id="indPlaten">'
            f'{first["pad_closed"]}/{first["pad_count"]} · {first["max_gap_um"]:.3f} µm'
            '</dd></div>' if "pad_count" in first else ""),
        "__LEGEND__": _gradient_css(),
        "__COUNT__": str(count),
        "__LAST__": str(count - 1),
        "__FORCE__": _format_number(first["force_N"] / 1000.0, 3),
        "__CMOD__": _format_number(first["cmod_m"] * 1e6, 3),
        "__TRAVEL__": _format_number(first["travel_m"] * 1e6, 3),
        "__ELASTIC__": _format_number(first["elastic_J"], 6),
        "__FRACTURE__": _format_number(first["fracture_J"], 6),
        "__WORK__": _format_number(first["work_trapezoid_J"], 6),
        "__MAXD__": _format_number(_max_damage(first["damage"]), 4),
    }

    html = _HTML
    for token, value in replacements.items():
        html = html.replace(token, value)
    return html


_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Notched beam damage animation</title>
<style>
* { box-sizing: border-box; }
html { color-scheme: light; }
body {
  margin: 0;
  background: #f3f5f4;
  color: #1b2430;
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 14px;
  line-height: 1.45;
}
.page { max-width: 1240px; margin: 0 auto; padding: 24px 20px 32px; }
.header { margin-bottom: 16px; max-width: 860px; }
h1 { font-size: 1.5rem; line-height: 1.2; margin: 0 0 6px; font-weight: 650; letter-spacing: -0.01em; }
.disclaimer { margin: 0; font-size: 0.8125rem; color: #4b5563; }
.layout {
  display: grid;
  grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
  gap: 16px;
  align-items: start;
}
.panel {
  background: #fff;
  border: 1px solid #d9dfe4;
  border-radius: 8px;
  padding: 16px;
  min-width: 0;
}
.beam-panel { grid-column: 1; }
.curve-panel { grid-column: 2; }
.controls-panel {
  grid-column: 1 / -1;
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.panel-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}
h2 { font-size: 1rem; margin: 0; font-weight: 650; }
.step-label { font-size: 0.8125rem; color: #4b5563; font-variant-numeric: tabular-nums; }
.canvas-frame {
  border: 1px solid #e1e6ea;
  border-radius: 4px;
  overflow: hidden;
  background: #fff;
}
.beam-frame { aspect-ratio: 3.1 / 1; min-height: 190px; }
.curve-frame { height: 245px; }
canvas { display: block; width: 100%; height: 100%; }
#curveCanvas { cursor: pointer; }
.caption { margin: 10px 0 0; font-size: 0.8125rem; color: #5b6673; }
.legend {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  gap: 4px 10px;
  align-items: center;
  margin-top: 12px;
  font-size: 0.8125rem;
}
.legend-title { font-weight: 600; color: #1b2430; }
.legend-scale { min-width: 0; }
.colorbar {
  height: 12px;
  border: 1px solid #b9c3cc;
  border-radius: 2px;
}
.legend-ticks {
  display: flex;
  justify-content: space-between;
  margin-top: 2px;
  color: #5b6673;
  font-variant-numeric: tabular-nums;
}
.axis-picker {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 0.8125rem;
  color: #4b5563;
}
select, button { font: inherit; }
select {
  border: 1px solid #c7d0d8;
  border-radius: 4px;
  background: #fff;
  color: #1b2430;
  padding: 4px 8px;
  font-size: 0.8125rem;
}
.transport {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
button {
  border: 1px solid #c7d0d8;
  background: #fff;
  color: #1b2430;
  border-radius: 4px;
  padding: 7px 12px;
  cursor: pointer;
  font-size: 0.875rem;
}
button:hover { background: #f1f4f6; }
button:focus-visible, select:focus-visible, input:focus-visible {
  outline: 2px solid #c2410c;
  outline-offset: 2px;
}
button.primary {
  background: #1b2430;
  border-color: #1b2430;
  color: #fff;
  min-width: 74px;
}
button.primary:hover { background: #2e3a47; }
#stepSlider {
  flex: 1;
  min-width: 160px;
  accent-color: #1b2430;
  cursor: pointer;
}
.indicators {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px 20px;
  margin: 0;
}
.indicators > div {
  border-top: 1px solid #e4e8eb;
  padding-top: 8px;
  min-width: 0;
}
.indicators dt { font-size: 0.8125rem; color: #5b6673; }
.indicators dd {
  margin: 2px 0 0;
  font-size: 0.875rem;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}
@media (max-width: 860px) {
  .layout { grid-template-columns: 1fr; }
  .beam-panel, .curve-panel, .controls-panel { grid-column: 1; }
}
@media (max-width: 720px) {
  .page { padding: 16px 12px 24px; }
  .panel { padding: 12px; }
  .indicators { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
</style>
</head>
<body>
<div class="page">
<header class="header">
<h1>Notched beam damage animation</h1>
<p class="disclaimer">Illustrative simulation only. The computed response has no fracture or rupture validation.</p>
</header>
<main class="layout">
<section class="panel beam-panel" aria-labelledby="beam-title">
<div class="panel-head">
<h2 id="beam-title">Undeformed notched beam</h2>
<span id="frameLabel" class="step-label">Step 1 of __COUNT__</span>
</div>
<div class="canvas-frame beam-frame">
<canvas id="beamCanvas" role="img" aria-label="Undeformed notched beam triangle mesh with element-mean damage field"></canvas>
</div>
<p class="caption">Undeformed geometry at equal x/y scale. Each T3 element is coloured by the mean of its three nodal damage values.</p>
<div class="legend" aria-label="Fixed damage colour scale from 0 to 1">
<span class="legend-title">Damage</span>
<div class="legend-scale">
<div class="colorbar" style="background: __LEGEND__"></div>
<div class="legend-ticks"><span>0</span><span>0.25</span><span>0.5</span><span>0.75</span><span>1</span></div>
</div>
</div>
</section>
<section class="panel curve-panel" aria-labelledby="curve-title">
<div class="panel-head">
<h2 id="curve-title">Force response</h2>
<label class="axis-picker" for="xAxis">Horizontal axis
<select id="xAxis">
<option value="cmod">CMOD (µm)</option>
<option value="travel">Prescribed displacement (µm)</option>
</select>
</label>
</div>
<div class="canvas-frame curve-frame">
<canvas id="curveCanvas" role="img" aria-label="Force in kilonewtons versus crack mouth opening displacement in micrometres, with the current animation step marked"></canvas>
</div>
<p class="caption">The marker tracks the animation step. Click the plot to jump to the nearest step.</p>
</section>
<section class="panel controls-panel" aria-label="Playback and indicators">
<div class="transport">
<button id="playButton" class="primary" type="button">Play</button>
<button id="prevButton" type="button">Previous step</button>
<button id="nextButton" type="button">Next step</button>
<input id="stepSlider" type="range" min="0" max="__LAST__" step="1" value="0" aria-label="Animation step">
</div>
<dl class="indicators">
<div><dt>Force (kN)</dt><dd id="indForce">__FORCE__</dd></div>
<div><dt>CMOD (µm)</dt><dd id="indCmod">__CMOD__</dd></div>
<div><dt>Prescribed displacement (µm)</dt><dd id="indTravel">__TRAVEL__</dd></div>
<div><dt>Elastic energy (J)</dt><dd id="indElastic">__ELASTIC__</dd></div>
<div><dt>Fracture energy (J)</dt><dd id="indFracture">__FRACTURE__</dd></div>
<div><dt>Trapezoidal work (J)</dt><dd id="indWork">__WORK__</dd></div>
<div><dt>Maximum nodal damage</dt><dd id="indMaxDamage">__MAXD__</dd></div>
__PLATEN__
</dl>
</section>
</main>
</div>
<script id="payload" type="application/json">__DATA__</script>
<script>
(function () {
  "use strict";
  var payload = JSON.parse(document.getElementById("payload").textContent);
  var points = payload.points;
  var cells = payload.cells;
  var frames = payload.history;
  var stops = payload.colormap;
  var count = frames.length;
  var index = 0;
  var timer = null;
  var axisMode = "cmod";
  var curveLayout = null;

  var beamCanvas = document.getElementById("beamCanvas");
  var curveCanvas = document.getElementById("curveCanvas");
  var frameLabel = document.getElementById("frameLabel");
  var playButton = document.getElementById("playButton");
  var prevButton = document.getElementById("prevButton");
  var nextButton = document.getElementById("nextButton");
  var slider = document.getElementById("stepSlider");
  var xAxis = document.getElementById("xAxis");
  var outputs = {
    force: document.getElementById("indForce"),
    cmod: document.getElementById("indCmod"),
    travel: document.getElementById("indTravel"),
    elastic: document.getElementById("indElastic"),
    fracture: document.getElementById("indFracture"),
    work: document.getElementById("indWork"),
    maxDamage: document.getElementById("indMaxDamage")
  };

  function fitCanvas(canvas) {
    var rect = canvas.getBoundingClientRect();
    var dpr = window.devicePixelRatio || 1;
    var width = Math.max(1, Math.round(rect.width));
    var height = Math.max(1, Math.round(rect.height));
    var targetW = Math.round(width * dpr);
    var targetH = Math.round(height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, width: width, height: height };
  }

  function interpolateColor(t) {
    var clamped = Math.min(1, Math.max(0, t));
    for (var i = 1; i < stops.length; i += 1) {
      if (clamped <= stops[i].t || i === stops.length - 1) {
        var a = stops[i - 1];
        var b = stops[i];
        var span = b.t - a.t;
        var f = span === 0 ? 0 : (clamped - a.t) / span;
        var r = Math.round(a.rgb[0] + (b.rgb[0] - a.rgb[0]) * f);
        var g = Math.round(a.rgb[1] + (b.rgb[1] - a.rgb[1]) * f);
        var bl = Math.round(a.rgb[2] + (b.rgb[2] - a.rgb[2]) * f);
        return "rgb(" + r + "," + g + "," + bl + ")";
      }
    }
    return "rgb(8,48,107)";
  }

  var colorTable = [];
  for (var ci = 0; ci < 256; ci += 1) {
    colorTable.push(interpolateColor(ci / 255));
  }
  function damageColor(value) {
    var i = Math.round(Math.min(1, Math.max(0, value)) * 255);
    return colorTable[i];
  }

  var bounds = {
    minX: Infinity,
    maxX: -Infinity,
    minY: Infinity,
    maxY: -Infinity
  };
  for (var pi = 0; pi < points.length; pi += 1) {
    var p = points[pi];
    if (p[0] < bounds.minX) bounds.minX = p[0];
    if (p[0] > bounds.maxX) bounds.maxX = p[0];
    if (p[1] < bounds.minY) bounds.minY = p[1];
    if (p[1] > bounds.maxY) bounds.maxY = p[1];
  }

  function drawBeam() {
    var fitted = fitCanvas(beamCanvas);
    var ctx = fitted.ctx;
    var width = fitted.width;
    var height = fitted.height;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, width, height);

    var pad = 16;
    var spanX = Math.max(bounds.maxX - bounds.minX, Number.EPSILON);
    var spanY = Math.max(bounds.maxY - bounds.minY, Number.EPSILON);
    var scale = Math.min((width - 2 * pad) / spanX, (height - 2 * pad) / spanY);
    scale = Math.max(scale, 1e-12);
    var offsetX = (width - spanX * scale) / 2 - bounds.minX * scale;
    var offsetY = (height + spanY * scale) / 2 + bounds.minY * scale;

    function screenX(i) { return offsetX + points[i][0] * scale; }
    function screenY(i) { return offsetY - points[i][1] * scale; }

    var damage = frames[index].damage;
    for (var c = 0; c < cells.length; c += 1) {
      var cell = cells[c];
      var a = cell[0];
      var b = cell[1];
      var d = cell[2];
      var mean = (damage[a] + damage[b] + damage[d]) / 3;
      ctx.beginPath();
      ctx.moveTo(screenX(a), screenY(a));
      ctx.lineTo(screenX(b), screenY(b));
      ctx.lineTo(screenX(d), screenY(d));
      ctx.closePath();
      ctx.fillStyle = damageColor(mean);
      ctx.fill();
    }

    ctx.beginPath();
    for (var k = 0; k < cells.length; k += 1) {
      var tri = cells[k];
      var v0 = tri[0];
      var v1 = tri[1];
      var v2 = tri[2];
      ctx.moveTo(screenX(v0), screenY(v0));
      ctx.lineTo(screenX(v1), screenY(v1));
      ctx.lineTo(screenX(v2), screenY(v2));
      ctx.closePath();
    }
    ctx.strokeStyle = "rgba(27,36,48,0.30)";
    ctx.lineWidth = 0.6;
    ctx.lineJoin = "round";
    ctx.stroke();
  }

  function niceStep(range, targetCount) {
    var raw = range / Math.max(1, targetCount);
    if (!(raw > 0) || !isFinite(raw)) return 1;
    var magnitude = Math.pow(10, Math.floor(Math.log10(raw)));
    var norm = raw / magnitude;
    var step;
    if (norm <= 1) step = 1;
    else if (norm <= 2) step = 2;
    else if (norm <= 5) step = 5;
    else step = 10;
    return step * magnitude;
  }

  function tickValues(min, max, targetCount) {
    var step = niceStep(max - min, targetCount);
    var start = Math.ceil(min / step - 1e-9) * step;
    var values = [];
    for (var v = start; v <= max + step * 1e-9; v += step) {
      values.push(Math.abs(v) < step * 1e-12 ? 0 : v);
      if (values.length > 20) break;
    }
    if (values.length === 0) values = [min, max];
    return { values: values, step: step };
  }

  function formatTick(value, step) {
    var decimals = 0;
    if (step > 0 && step < 1) {
      decimals = Math.min(8, Math.max(0, Math.ceil(-Math.log10(step) - 1e-9)));
    }
    return value.toFixed(decimals);
  }

  function drawCurve() {
    var fitted = fitCanvas(curveCanvas);
    var ctx = fitted.ctx;
    var width = fitted.width;
    var height = fitted.height;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, width, height);

    var left = 58;
    var right = 16;
    var top = 16;
    var bottom = 44;
    var plotW = Math.max(1, width - left - right);
    var plotH = Math.max(1, height - top - bottom);

    var xs = [];
    var ys = [];
    var xMin = 0;
    var xMax = 0;
    var yMin = 0;
    var yMax = 0;
    for (var i = 0; i < count; i += 1) {
      var frame = frames[i];
      var x = axisMode === "cmod" ? frame.cmod_m * 1e6 : frame.travel_m * 1e6;
      var y = frame.force_N / 1000;
      xs.push(x);
      ys.push(y);
      if (i === 0) {
        xMin = Math.min(0, x);
        xMax = Math.max(0, x);
        yMin = Math.min(0, y);
        yMax = Math.max(0, y);
      } else {
        xMin = Math.min(xMin, x);
        xMax = Math.max(xMax, x);
        yMin = Math.min(yMin, y);
        yMax = Math.max(yMax, y);
      }
    }
    if (xMax - xMin < 1e-12) xMax = xMin + 1;
    if (yMax - yMin < 1e-12) yMax = yMin + 1;
    var xPad = (xMax - xMin) * 0.04;
    var yPad = (yMax - yMin) * 0.08;
    xMax += xPad;
    yMax += yPad;
    if (yMin < 0) yMin -= yPad;

    function mapX(value) {
      return left + (value - xMin) / (xMax - xMin) * plotW;
    }
    function mapY(value) {
      return top + plotH - (value - yMin) / (yMax - yMin) * plotH;
    }

    var xTicks = tickValues(xMin, xMax, 5);
    var yTicks = tickValues(yMin, yMax, 4);
    ctx.font = "11px system-ui, -apple-system, 'Segoe UI', sans-serif";
    ctx.fillStyle = "#5b6673";
    ctx.strokeStyle = "#e6e9ec";
    ctx.lineWidth = 1;

    for (var xi = 0; xi < xTicks.values.length; xi += 1) {
      var xv = xTicks.values[xi];
      var sx = mapX(xv);
      ctx.beginPath();
      ctx.moveTo(sx, top);
      ctx.lineTo(sx, top + plotH);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(formatTick(xv, xTicks.step), sx, top + plotH + 7);
    }
    for (var yi = 0; yi < yTicks.values.length; yi += 1) {
      var yv = yTicks.values[yi];
      var sy = mapY(yv);
      ctx.beginPath();
      ctx.moveTo(left, sy);
      ctx.lineTo(left + plotW, sy);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(formatTick(yv, yTicks.step), left - 7, sy);
    }

    ctx.strokeStyle = "#9aa4af";
    ctx.beginPath();
    ctx.moveTo(left, top);
    ctx.lineTo(left, top + plotH);
    ctx.lineTo(left + plotW, top + plotH);
    ctx.stroke();

    ctx.fillStyle = "#4b5563";
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(axisMode === "cmod" ? "CMOD (\\u00b5m)" : "Prescribed displacement (\\u00b5m)",
                 left + plotW / 2, height - 8);
    ctx.save();
    ctx.translate(13, top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Force (kN)", 0, 0);
    ctx.restore();

    function strokePath(last, color, lineWidth, dash) {
      if (count === 0) return;
      ctx.save();
      ctx.beginPath();
      ctx.rect(left, top, plotW, plotH);
      ctx.clip();
      ctx.beginPath();
      for (var j = 0; j <= last; j += 1) {
        var px = mapX(xs[j]);
        var py = mapY(ys[j]);
        if (j === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.setLineDash(dash || []);
      ctx.stroke();
      ctx.restore();
    }

    if (count > 1) {
      strokePath(count - 1, "#b8c2cc", 1.5, []);
      strokePath(index, "#1b2430", 2.1, []);
    }

    var markerX = mapX(xs[index]);
    var markerY = mapY(ys[index]);
    ctx.save();
    ctx.strokeStyle = "rgba(194,65,12,0.40)";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(markerX, top);
    ctx.lineTo(markerX, top + plotH);
    ctx.stroke();
    ctx.restore();

    ctx.beginPath();
    ctx.arc(markerX, markerY, 5, 0, Math.PI * 2);
    ctx.fillStyle = "#c2410c";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();

    var pixels = [];
    for (var m = 0; m < count; m += 1) pixels.push(mapX(xs[m]));
    curveLayout = {
      left: left,
      top: top,
      right: left + plotW,
      bottom: top + plotH,
      pixels: pixels
    };
  }

  function formatNumber(value, digits) {
    var text = value.toFixed(digits);
    if (/^-0(\\.0+)?$/.test(text)) return text.slice(1);
    return text;
  }

  function updateReadouts() {
    var frame = frames[index];
    frameLabel.textContent = "Step " + (index + 1) + " of " + count;
    outputs.force.textContent = formatNumber(frame.force_N / 1000, 3);
    outputs.cmod.textContent = formatNumber(frame.cmod_m * 1e6, 3);
    outputs.travel.textContent = formatNumber(frame.travel_m * 1e6, 3);
    outputs.elastic.textContent = formatNumber(frame.elastic_J, 6);
    outputs.fracture.textContent = formatNumber(frame.fracture_J, 6);
    outputs.work.textContent = formatNumber(frame.work_trapezoid_J, 6);
    var worst = 0;
    for (var i = 0; i < frame.damage.length; i += 1) {
      if (frame.damage[i] > worst) worst = frame.damage[i];
    }
    outputs.maxDamage.textContent = formatNumber(worst, 4);
    if (frame.pad_count) {
      document.getElementById("indPlaten").textContent =
        frame.pad_closed + "/" + frame.pad_count + " · " +
        formatNumber(frame.max_gap_um, 3) + " µm";
    }
  }

  function drawAll() {
    drawBeam();
    drawCurve();
  }

  function setIndex(next) {
    index = Math.max(0, Math.min(count - 1, next));
    slider.value = String(index);
    updateReadouts();
    drawAll();
  }

  function stopPlayback() {
    if (timer !== null) {
      clearInterval(timer);
      timer = null;
    }
    playButton.textContent = "Play";
  }

  function startPlayback() {
    if (count <= 1 || timer !== null) return;
    if (index >= count - 1) setIndex(0);
    playButton.textContent = "Pause";
    timer = setInterval(function () {
      if (index >= count - 1) {
        stopPlayback();
        return;
      }
      setIndex(index + 1);
    }, 500);
  }

  playButton.addEventListener("click", function () {
    if (timer !== null) stopPlayback();
    else startPlayback();
  });
  prevButton.addEventListener("click", function () {
    stopPlayback();
    setIndex(index - 1);
  });
  nextButton.addEventListener("click", function () {
    stopPlayback();
    setIndex(index + 1);
  });
  slider.addEventListener("input", function () {
    stopPlayback();
    setIndex(Number(slider.value));
  });
  xAxis.addEventListener("change", function () {
    axisMode = xAxis.value === "travel" ? "travel" : "cmod";
    drawCurve();
  });
  curveCanvas.addEventListener("click", function (event) {
    if (!curveLayout) return;
    var rect = curveCanvas.getBoundingClientRect();
    var x = event.clientX - rect.left;
    var y = event.clientY - rect.top;
    if (x < curveLayout.left - 8 || x > curveLayout.right + 8 ||
        y < curveLayout.top - 8 || y > curveLayout.bottom + 8) return;
    var best = 0;
    var bestDistance = Infinity;
    for (var i = 0; i < curveLayout.pixels.length; i += 1) {
      var distance = Math.abs(curveLayout.pixels[i] - x);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = i;
      }
    }
    stopPlayback();
    setIndex(best);
  });
  document.addEventListener("keydown", function (event) {
    var tag = event.target && event.target.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "BUTTON" || tag === "TEXTAREA") return;
    if (event.code === "Space") {
      event.preventDefault();
      if (timer !== null) stopPlayback();
      else startPlayback();
    } else if (event.code === "ArrowLeft") {
      stopPlayback();
      setIndex(index - 1);
    } else if (event.code === "ArrowRight") {
      stopPlayback();
      setIndex(index + 1);
    }
  });
  window.addEventListener("resize", drawAll);

  if (count <= 1) {
    slider.disabled = true;
  }
  setIndex(count - 1);
})();
</script>
</body>
</html>
"""
