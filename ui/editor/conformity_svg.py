"""Diagnostic SVG autonome des contacts entre cellules T3/Q4, en mètres."""

from fractions import Fraction
import math
from math import cos, hypot, pi, sin
from xml.sax.saxutils import escape

from .conformity import check_interface_conformity
from .model import OutputError, _atomic_write


MAX_SVG_BYTES = 16 * 1024 * 1024
MAX_CALLOUTS = 24

_RED = "#c0392b"
_ORANGE = "#d35400"
_BLUE = "#1f5aa6"
_INK = "#26384a"
_LABELS = {
    "coincident_nodes": "Nœuds coïncidents",
    "hanging_node": "Nœud pendant",
    "collinear_edges": "Arêtes colinéaires",
}


def _text(x, y, value, size=12, anchor="start", width=None, color=_INK, tooltip=None):
    fit = ""
    if width and len(value) * size * 0.6 > width:
        fit = f' textLength="{width}" lengthAdjust="spacingAndGlyphs"'
    tip = f"<title>{escape(tooltip)}</title>" if tooltip else ""
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{color}"{fit}>{escape(value)}{tip}</text>')


def _line(a, b, color=_INK, width=1, dash=None):
    pattern = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" '
            f'stroke="{color}" stroke-width="{width}"{pattern}/>')


def _points(vertices):
    return " ".join(f"{x},{y}" for x, y in vertices)


def _diamond(x, y):
    vertices = ((x, y-10), (x+10, y), (x, y+10), (x-10, y))
    return (f'<polygon points="{_points(vertices)}" fill="white" '
            f'stroke="{_RED}" stroke-width="3"/>'
            f'<circle cx="{x}" cy="{y}" r="2.5" fill="{_RED}"/>')


def _target(x, y):
    return (f'<circle cx="{x}" cy="{y}" r="8" fill="none" '
            f'stroke="{_ORANGE}" stroke-width="2.5"/>'
            + _line((x-11, y), (x+11, y), _ORANGE, 2)
            + _line((x, y-11), (x, y+11), _ORANGE, 2))


def _segment(a, b, direction=None):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = hypot(dx, dy)
    if direction is not None:
        ux, uy = direction
    elif length > 0.0:
        ux, uy = dx / length, dy / length
    else:
        ux, uy = 1.0, 0.0
    if length < 14.0:
        mx, my = (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
        a = (mx - 7.0 * ux, my - 7.0 * uy)
        b = (mx + 7.0 * ux, my + 7.0 * uy)
    u, v = -6.0 * uy, 6.0 * ux
    return _line(a, b, _BLUE, 5, "10 4 2 4") + "".join(
        _line((x-u, y-v), (x+u, y+v), _BLUE, 2) for x, y in (a, b))


def _coord_digits(low, high):
    span = abs(high - low)
    magnitude = max(abs(low), abs(high))
    if span == 0 or magnitude <= span:
        return 6
    ratio = float(magnitude / span)
    if not math.isfinite(ratio) or ratio <= 1.0:
        return 6
    return max(6, min(17, int(math.ceil(math.log10(ratio))) + 4))


def _fmt_coord(value, digits):
    return f"{float(value):.{digits}g}"


def _bar_length(scale):
    """Plus grande longueur 1, 2 ou 5 × 10ⁿ tenant dans 140 pixels."""
    limit = 140 / scale
    unit = Fraction(1)
    while unit > limit:
        unit /= 10
    while unit * 10 <= limit:
        unit *= 10
    return next(n * unit for n in (5, 2, 1) if n * unit <= limit)


def _projection(nodes):
    # Conserver les différences exactes même loin de l'origine du modèle.
    xs = [Fraction(n.x_m) for n in nodes] or [Fraction(0)]
    ys = [Fraction(n.y_m) for n in nodes] or [Fraction(0)]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = x1 - x0, y1 - y0
    scale = min(612 / (w or h or Fraction(1)), 492 / (h or w or Fraction(1)))

    def project(point):
        x, y = point
        return float(410 + (Fraction(x) - mx) * scale), float(340 - (Fraction(y) - my) * scale)

    digits_x = _coord_digits(x0, x1)
    digits_y = _coord_digits(y0, y1)
    axes = ['<g id="axes">',
            '<rect x="80" y="70" width="660" height="540" fill="white" stroke="#bcc8d3"/>',
            _text(410, 654, "x (m)", 14, "middle"), _text(40, 60, "y (m)", 14, "middle")]
    px0, _ = project((x0, my))
    pxm, _ = project((mx, my))
    px1, _ = project((x1, my))
    x_ticks = [x0]
    lx0, lxm, lx1 = (_fmt_coord(v, digits_x) for v in (x0, mx, x1))
    if abs(pxm - px0) >= 64 and abs(px1 - pxm) >= 64 and lxm not in (lx0, lx1):
        x_ticks.append(mx)
    if abs(px1 - px0) >= 48 and lx1 != lx0:
        x_ticks.append(x1)
    for x in dict.fromkeys(x_ticks):
        px, _ = project((x, my))
        axes.extend((_line((px, 610), (px, 616)),
                     _text(px, 631, _fmt_coord(x, digits_x), 11, "middle")))
    _, py0 = project((mx, y0))
    _, pym = project((mx, my))
    _, py1 = project((mx, y1))
    y_ticks = [y0]
    ly0, lym, ly1 = (_fmt_coord(v, digits_y) for v in (y0, my, y1))
    if abs(pym - py0) >= 24 and abs(py1 - pym) >= 24 and lym not in (ly0, ly1):
        y_ticks.append(my)
    if abs(py0 - py1) >= 18 and ly1 != ly0:
        y_ticks.append(y1)
    for y in dict.fromkeys(y_ticks):
        _, py = project((mx, y))
        axes.extend((_line((74, py), (80, py)),
                     _text(70, py + 4, _fmt_coord(y, digits_y), 11, "end", 65)))
    bar = _bar_length(scale)
    end = 80 + float(bar * scale)
    axes.extend((_line((80, 660), (end, 660), _INK, 3),
                 _line((80, 655), (80, 665)), _line((end, 655), (end, 665)),
                 _text(end + 9, 664, f"{float(bar):g} m"), "</g>"))
    return project, axes, (digits_x, digits_y)


def _exact_unit_direction(a, b):
    dx = b[0] - a[0]
    dy = -(b[1] - a[1])  # axe Y SVG vers le bas
    scale = max(abs(dx), abs(dy))
    if scale == 0:
        return (1.0, 0.0)
    fx, fy = float(dx / scale), float(dy / scale)
    norm = hypot(fx, fy)
    return (fx / norm, fy / norm)


def _symbol(issue, project):
    points = issue.coordinates_m
    if issue.kind == "collinear_edges":
        # Sur une droite, l'ordre lexicographique est monotone, même à la
        # verticale. Les deux points médians bornent l'intersection positive.
        _, a, b, _ = sorted((Fraction(x), Fraction(y)) for x, y in points)
        midpoint = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        direction = _exact_unit_direction(a, b)
        return midpoint, _segment(project(a), project(b), direction=direction)
    anchor = project(points[0])
    if issue.kind == "hanging_node":
        host = _line(project(points[1]), project(points[2]), _ORANGE, 1.5, "4 3")
        return points[0], host + _target(*anchor)
    return points[0], _diamond(*anchor)


def _badge_position(anchor, occupied, placed_badges):
    def available(x, y, blocked):
        return all(abs(x-u) >= 36 or abs(y-v) >= 24 for u, v in blocked)

    for blocked in (occupied, placed_badges):
        for radius in range(32, 300, 24):
            for i in range(16):
                angle = (i - 2) * pi / 8
                x = round(anchor[0] + radius * cos(angle))
                y = round(anchor[1] + radius * sin(angle))
                if 98 <= x <= 722 and 82 <= y <= 598 and available(x, y, blocked):
                    return x, y
        candidates = [(x, y) for x in range(98, 723, 36)
                      for y in range(82, 599, 24) if available(x, y, blocked)]
        if candidates:
            return min(candidates,
                       key=lambda p: hypot(p[0] - anchor[0], p[1] - anchor[1]))
    return min(722, max(98, round(anchor[0]))), min(598, max(82, round(anchor[1])))


def _annotations(entries, all_anchors, count, digits, prefix):
    occupied = list(all_anchors)
    placed_badges = []
    digits_x, digits_y = digits
    leaders, badges = [], []
    legend = ['<g id="legend">',
              '<rect x="765" y="70" width="335" height="602" rx="8" fill="#eef2f6"/>',
              _diamond(794, 94), _text(828, 99, _LABELS["coincident_nodes"], 14),
              _line((774, 124), (814, 124), _ORANGE, 1.5, "4 3"),
              _target(794, 124), _text(828, 129, _LABELS["hanging_node"], 14),
              _segment((774, 154), (814, 154)),
              _text(828, 159, _LABELS["collinear_edges"], 14),
              _line((778, 175), (1087, 175), "#bcc8d3")]
    for number, (issue, point, anchor) in enumerate(entries, 1):
        x, y = _badge_position(anchor, occupied, placed_badges)
        occupied.append((x, y))
        placed_badges.append((x, y))
        leaders.append(_line(anchor, (x, y), "#617487"))
        badges.append(f'<rect x="{x-16}" y="{y-10}" width="32" height="20" '
                      f'rx="9" fill="{_INK}"/>')
        badges.append(_text(x, y+4, f"#{number}", 12, "middle", color="white"))
        ids = " ".join([f"N{n}" for n in issue.nodes] + [f"{prefix}{t}" for t in issue.cells])
        location = (f"({_fmt_coord(point[0], digits_x)}, "
                    f"{_fmt_coord(point[1], digits_y)}) m")
        detail = f"#{number} {_LABELS[issue.kind]} · {ids} · {location}"
        shown = detail if len(detail) <= 52 else detail[:51] + "…"
        tooltip = detail if shown != detail else None
        legend.append(_text(776, 195 + 19 * (number-1), shown, 11,
                            width=313, tooltip=tooltip))
    if count > MAX_CALLOUTS:
        legend.append(_text(776, 658, f"+{count - MAX_CALLOUTS} autres écarts", 13))
    legend.append("</g>")
    return ['<g id="callouts">', *leaders, *badges, "</g>", *legend]


def _render_svg(model, issues, *, title=None) -> str:
    element = "Q4" if model.quads else "T3"
    if title is None:
        title = f"Diagnostic d'interfaces {element}"
    title = title.replace("\r\n", "\n").replace("\r", "\n")
    if any(c not in "\t\n" and (ord(c) < 32 or 0xd800 <= ord(c) <= 0xdfff
                                or c in "\ufffe\uffff") for c in title):
        raise OutputError("titre SVG incompatible avec XML")
    family = "quadrangles Q4" if model.quads else "triangles T3"
    summary = (f"{len(model.nodes)} nœuds · {len(model.cells)} {family} · "
               f"{len(issues)} écart(s)" if issues else "0 écart d'interface détecté")
    project, axes, digits = _projection(model.nodes)
    parts = []
    total_bytes = 0

    def emit(*chunks):
        nonlocal total_bytes
        for chunk in chunks:
            total_bytes += len(chunk.encode("utf-8")) + 1
            if total_bytes > MAX_SVG_BYTES:
                raise OutputError(
                    f"sortie SVG trop volumineuse (maximum {MAX_SVG_BYTES} octets)")
            parts.append(chunk)

    emit('<?xml version="1.0" encoding="UTF-8"?>',
         '<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="1120" '
         'height="720" viewBox="0 0 1120 720" font-family="sans-serif">',
         f'<title>{escape(title)}</title>',
         '<rect width="1120" height="720" fill="white"/>',
         _text(80, 41, title, 23, width=560),
         _text(1100, 40, summary, 15, "end", 440), *axes, '<g id="mesh">')
    vertices = {n.id: project((n.x_m, n.y_m)) for n in model.nodes}
    for cell in model.cells:
        points = _points(vertices[n] for n in cell.nodes)
        emit(f'<polygon data-cell="{cell.id}" points="{points}" '
             'fill="#f4f6f8" stroke="#8a96a3" stroke-width="0.8"/>')
    emit("</g>", '<g id="issues">')
    entries = []
    all_anchors = []
    for issue in issues:
        point, symbol = _symbol(issue, project)
        emit(f'<g data-kind="{issue.kind}">{symbol}</g>')
        anchor = project(point)
        all_anchors.append(anchor)
        if len(entries) < MAX_CALLOUTS:
            entries.append((issue, point, anchor))
    emit("</g>")
    emit(*_annotations(entries, all_anchors, len(issues), digits,
                       "Q" if model.quads else "T"))
    emit(_text(80, 700, "Diagnostic visuel seul — aucune soudure ni modification automatique."),
         "</svg>")
    return "\n".join(parts) + "\n"


def render_conformity_svg(model, *, title=None) -> str:
    """Valide le modèle et produit une vue SI autonome sans le modifier."""
    issues = check_interface_conformity(model)
    return _render_svg(model, issues, title=title)


def write_conformity_svg(model, path, *, title=None) -> tuple:
    """Écrit atomiquement la vue et renvoie tous les écarts, même sans repère."""
    issues = check_interface_conformity(model)
    svg = _render_svg(model, issues, title=title)
    _atomic_write(path, svg.encode("utf-8"), OutputError)
    return issues
