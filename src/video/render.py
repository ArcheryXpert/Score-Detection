"""Draw arrows, coloured by team, on a 122 cm ten-ring target as SVG."""
from html import escape

FACE_RADIUS_CM = 61.0
RING_CM = 6.1
# (fill, line) for rings 1-2, 3-4, 5-6, 7-8, 9-10
COLOURS = [("#FFFFFF", "#222222"), ("#222222", "#FFFFFF"), ("#41B7E8", "#222222"),
           ("#F0404B", "#222222"), ("#FFE34D", "#222222")]
TEAM_COLOURS = ["#6A1B9A", "#00796B"]
UNKNOWN_COLOUR = "#616161"
FONT = 'font-family="Segoe UI, Roboto, Arial, sans-serif"'


def set_name(sets, number):
    """Name of a set as people say it: "Set 3" or "Shoot-off"."""
    return next((s["name"] for s in sets if s["set"] == number and "name" in s), f"Set {number}")


def target():
    """SVG of the target alone, in centimetres around its centre."""
    parts = []
    for ring in range(1, 11):
        fill, line = COLOURS[(ring - 1) // 2]
        parts.append(f'<circle r="{(11 - ring) * RING_CM:.2f}" fill="{fill}" stroke="{line}" stroke-width="0.2"/>')
    parts.append(f'<circle r="{RING_CM / 2:.2f}" fill="none" stroke="#222222" stroke-width="0.12"/>')
    parts.append('<path d="M-0.4 0H0.4M0-0.4V0.4" stroke="#222222" stroke-width="0.1"/>')
    return "".join(parts)


def _marker(arrow, colour, size, numbered, sets):
    x, y = arrow["x"] * FACE_RADIUS_CM, arrow["y"] * FACE_RADIUS_CM
    tip = (f'{arrow["team"] or "Unknown team"}, {set_name(sets, arrow["set"]).lower()}, arrow {arrow["number"]}: '
           f'{arrow["score"]} points, {arrow["radius_cm"]:.1f} cm from centre')
    label = (f'<text x="{x:.2f}" y="{y + size * 0.36:.2f}" font-size="{size * 1.05:.2f}" '
             f'font-weight="700" text-anchor="middle" fill="#fff" {FONT}>{arrow["number"]}</text>'
             if numbered else f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{size * 0.22:.2f}" fill="#fff"/>')
    return (f'<g class="arrow" data-team="{escape(arrow["team"] or "", quote=True)}" '
            f'data-score="{arrow["score"]}"><title>{escape(tip)}</title>'
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{size:.2f}" fill="{colour}" '
            f'stroke="#fff" stroke-width="{size * 0.2:.2f}"/>{label}</g>')


def _score_rows(arrows, team, colour, sets, x, y):
    """Return (SVG of one team's scores from (x, y) down, y below the last row)."""
    mine = [a for a in arrows if a["team"] == team]
    rows = [f'<circle cx="{x + 3}" cy="{y - 1.6}" r="2.6" fill="{colour}"/>'
            f'<text x="{x + 8}" y="{y}" font-size="5" font-weight="700" fill="#111" {FONT}>'
            f'{escape(team or "Team not known")}</text>']
    for number in sorted({a["set"] for a in mine}):
        shot = [a for a in mine if a["set"] == number]
        scores = "  ".join(f'{a["score"]}{"?" if a["check"] == "not shown" else ""}' for a in shot)
        result = sets.get(number, {})
        points = (result.get("set_points") or {}).get(team)
        won = "" if points is None else f'   set points +{points}{"*" if result["conflict"] else ""}'
        y += 6
        rows.append(f'<text x="{x + 8}" y="{y}" font-size="4.2" fill="#333" xml:space="preserve" {FONT}>'
                    f'{set_name(sets.values(), number)}:  {scores}  =  {sum(a["score"] for a in shot)}{won}</text>')
    return "".join(rows), y


def render(title, arrows, teams, sets=()):
    """Return an SVG: the full target, an enlarged centre, and each team's arrows.

    arrows: dicts with x, y (target radii), team, set, number, score, radius_cm, check.
    sets: dicts with set, set_points ({team: points} or None) and conflict.
    """
    numbered = len({a["set"] for a in arrows}) <= 1
    colours = dict(zip(teams, TEAM_COLOURS))
    colour_of = lambda a: colours.get(a["team"], UNKNOWN_COLOUR)
    reach = max([abs(a[k]) for a in arrows for k in "xy"] + [0.2]) * FACE_RADIUS_CM + 3
    zoom = 61.0 / reach

    def panel(cx, scale, size):
        dots = "".join(_marker(a, colour_of(a), size / scale, numbered, sets) for a in arrows)
        return f'<g transform="translate({cx} 76) scale({scale:.4f})">{target()}{dots}</g>'

    groups = list(teams) + ([None] if any(a["team"] is None for a in arrows) else [])
    by_number = {s["set"]: s for s in sets}
    rows, bottom = [], 153
    for i, team in enumerate(groups):
        x, y = (7, 142)[i % 2], 153 if i < 2 else bottom + 9
        svg, end = _score_rows(arrows, team, colours.get(team, UNKNOWN_COLOUR), by_number, x, y)
        rows.append(svg)
        bottom = max(bottom, end)
    notes = []
    if any(by_number.get(a["set"], {}).get("conflict") for a in arrows):
        notes.append("* The board's set points do not match these scores: a judge probably changed one after the set.")
    if teams and any(a["check"] == "not shown" for a in arrows):
        notes.append("? The board never showed this score. It is read from where the arrow landed.")
    if not teams:
        notes.append("No scoreboard was read. Scores are read from where the arrows landed.")
    y = bottom + 8
    for note in notes:
        rows.append(f'<text x="7" y="{y}" font-size="3.6" fill="#555" {FONT}>{escape(note)}</text>')
        y += 5.5
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 272 {y}" role="img">'
            f'<title>{escape(title)}</title><rect width="272" height="{y}" fill="#F4F4F2"/>'
            f'<defs><clipPath id="zoom"><rect x="142" y="15" width="122" height="122"/></clipPath></defs>'
            f'<text x="7" y="9.5" font-size="6" font-weight="700" fill="#111" {FONT}>{escape(title)}</text>'
            f'{panel(68, 1.0, 1.9)}<g clip-path="url(#zoom)">{panel(203, zoom, 3.0)}</g>'
            f'<rect x="142" y="15" width="122" height="122" fill="none" stroke="#888" stroke-width="0.4"/>'
            f'<text x="142" y="142" font-size="3.6" fill="#555" {FONT}>Centre enlarged {zoom:.1f}x. '
            f'The middle of each marker is where the arrow landed.</text>{"".join(rows)}</svg>\n')
