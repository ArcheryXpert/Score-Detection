"""Competition video in; arrow positions, scores and SVG targets out."""
import json
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .arrow import EXTENT, SIZE, Impact, locate, nock_direction
from .face import FaceNotFound, apply, fit_face, rectify
from .match import assign
from .render import render, set_name
from .scoreboard import (LAYOUT_SAMPLES, SAMPLE_SECONDS, SHOOT_OFF, Reader, ScoreboardNotFound,
                         find_layout, held, score_events, set_points_won, shoot_off_boxes)
from .scoring import line_distance, ring_value
from .segments import SCAN_STEP, Shot, find_gold, group_shots

WIDTH = 1280                 # every threshold is tuned for 720p; other sizes are resized
BEFORE_FRAMES = slice(1, 5)  # of a shot; the first frame may still be a cross-fade
AFTER_FRAMES = slice(-8, -1)
FACE_RADIUS_CM = 61.0
CLOSE_CALL_CM = 0.5          # this near a line, a judge may well decide the other way
MAX_ZOOMING = 1.25           # gold in the last picture against the whole shot; more, and the camera zoomed
MAX_ZOOM_DIFFERENCE = 0.08   # other framings are the judge at the target, not a shot
SHOOT_OFF_SECONDS = 2        # between looks for the words "SHOOT OFF"
MIN_CAMERA_SPLIT = 4         # distance between two cameras' framings, in typical spreads
STRIP = 100                  # rows of a picture handed to one worker
_WORKERS = ThreadPoolExecutor()


class NoArrowsFound(ValueError):
    pass


def download(url, folder, progress=None):
    """Fetch the 720p picture of a video (no sound) and return (path, title).

    progress: called with yt-dlp's status dict while the video downloads.
    """
    import yt_dlp
    options = {"format": "bv*[height<=720][vcodec^=avc1]/bv*[height<=720][ext=mp4]/bv*[height<=720]/b[height<=720]/bv*/b", "noplaylist": True,
               "js_runtimes": {"deno": {}, "node": {}},     # YouTube needs one of them
               "progress_hooks": [progress] if progress else [],
               "outtmpl": str(Path(folder) / "%(id)s.%(ext)s")}
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
        return Path(ydl.prepare_filename(info)), info["title"]


def open_video(path):
    """Return a cv2 capture; ValueError when the file is not a readable video."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open video: {path}")
    return capture


def picture(capture):
    """Decode the grabbed frame at the size all thresholds are tuned for; None when it is broken."""
    ok, frame = capture.retrieve()
    if not ok:
        return None
    h, w = frame.shape[:2]
    return frame if w == WIDTH else cv2.resize(frame, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA)


def learn_layout(path, reader):
    """Return (sides, box of the scoreboard, warnings); no sides when no scoreboard can be read."""
    capture = open_video(path)
    count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    readings = []
    for position in np.linspace(0.05, 0.95, LAYOUT_SAMPLES):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(position * count))
        if capture.grab() and (frame := picture(capture)) is not None:
            readings.append(reader.full_frame(frame))
    try:
        return *find_layout(readings, WIDTH), []
    except ScoreboardNotFound as error:
        return [], None, [f"Scoreboard not readable ({error}); scores come from the picture only."]


def _scan(path, reader, sides):
    """One pass over the video: target close-ups and scoreboard numbers."""
    capture = open_video(path)
    fps = capture.get(cv2.CAP_PROP_FPS)
    every = max(1, round(fps * SAMPLE_SECONDS))
    boxes = [s.total for s in sides] + [s.set_points for s in sides]
    detections, times, columns = [], [], [[] for _ in boxes]
    index = 0
    while capture.grab():
        if (index % SCAN_STEP == 0 or index % every == 0) and (frame := picture(capture)) is not None:
            if index % SCAN_STEP == 0 and (gold := find_gold(frame)):
                detections.append((index, gold))
            if boxes and index % every == 0:
                times.append(index / fps)
                for column, box in zip(columns, boxes):
                    column.append(reader.number(frame, box))
        index += 1
    return fps, group_shots(detections, fps, WIDTH), times, columns


def _frames(path, start, step):
    """Yield (time, picture) from `start` to the end, every `step` seconds."""
    capture = open_video(path)
    fps, count = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
    every = max(1, round(step * fps))
    index = int(start * fps)
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    while index < count and capture.grab():
        if (frame := picture(capture)) is not None:
            yield index / fps, frame
        for _ in range(every - 1):
            capture.grab()
        index += every


def _shoot_off(path, reader, sides, graphic, after):
    """Return (time the shoot-off graphic appears, its ScoreEvents), or (None, [])."""
    x0, y0, x1, y1 = graphic
    began = next((time for time, frame in _frames(path, after, SHOOT_OFF_SECONDS)
                  if any(SHOOT_OFF.search(r[4]) for r in reader.full_frame(frame[y0:y1, x0:x1]))), None)
    boxes = shoot_off_boxes(sides, WIDTH)
    if began is None or boxes is None:
        return began, []
    times, scores = [], ([], [])
    for time, frame in _frames(path, began, SAMPLE_SECONDS):
        times.append(time)
        for column, box in zip(scores, boxes):
            column.append(reader.boxed_number(frame, box))
    return began, score_events(times, scores)[0]


def _with_shoot_off(won, final, sets_before, shots):
    """Complete the set points of a match that went to a shoot-off.

    won: {set: points of both sides}; final: set points last seen on the board;
    shots: shoot-off totals. A shoot-off follows level set points only, so when the
    board leaves out the last set, that set was shared.
    """
    won = dict(won)
    if None in final or final[0] != final[1]:
        return won, final
    if sum(final) == 2 * sets_before - 2:
        won[sets_before] = 1, 1
        final = [p + 1 for p in final]
    if shots[0] != shots[1]:        # equal scores go to the arrow nearest the centre, judged on site
        won[sets_before + 1] = (1, 0) if shots[0] > shots[1] else (0, 1)
        final = [p + w for p, w in zip(final, won[sets_before + 1])]
    return won, final


def _before_and_after(path, shots):
    """Yield (before, after) pictures of each shot; medians remove video noise."""
    capture, index = open_video(path), 0
    for shot in shots:
        first, last = [], deque(maxlen=-AFTER_FRAMES.start)
        while index <= shot.end and capture.grab():
            if index >= shot.start and (frame := picture(capture)) is not None:
                if len(first) < BEFORE_FRAMES.stop:
                    first.append(frame)
                last.append(frame)
            index += 1
        yield median_picture(first[BEFORE_FRAMES]), median_picture(list(last)[AFTER_FRAMES])


def _cameras(centres):
    """Label each shot 0 or 1 by where the target sits in the picture.

    Two fixed cameras may frame their targets only a few pixels apart, so what counts
    is that the positions form two tight groups, not how far apart the groups are.
    """
    centres = np.asarray(centres)
    distance = np.linalg.norm(centres - centres[0], axis=1)
    labels = (distance > distance.max() / 2).astype(int)
    for _ in range(10):
        if len(set(labels)) < 2:
            return [0] * len(centres)
        means = np.array([centres[labels == c].mean(axis=0) for c in (0, 1)])
        to_mean = np.linalg.norm(centres[:, None] - means, axis=2)
        labels = to_mean.argmin(axis=1)
    spread = np.median(to_mean.min(axis=1))
    if np.linalg.norm(means[0] - means[1]) < MIN_CAMERA_SPLIT * max(spread, 0.25):
        return [0] * len(centres)
    return labels.tolist()


@dataclass
class View:
    """The target in one shot, seen straight on."""
    shot: Shot
    centre: np.ndarray          # of the target, in picture pixels
    zoom: float
    before: np.ndarray
    after: np.ndarray
    nock: np.ndarray            # direction from an entry point to its nock
    impact: Impact | None = None


def make_view(shot, before, after, mask):
    """Return the View of a shot; raise FaceNotFound when its rings cannot be fitted or its camera zooms."""
    # Fit first: the box around the scoreboard also covers rings that show the perspective.
    h, _ = fit_face(after, shot.centre, shot.gold)
    gold = np.ptp(apply(np.linalg.inv(h), [[-0.2, 0], [0.2, 0], [0, -0.2], [0, 0.2]]), axis=0)
    # A zoom changes width and height alike; something in front of the gold may shorten one of them.
    if np.abs(np.log(gold / shot.gold)).min() > np.log(MAX_ZOOMING):
        raise FaceNotFound("the camera zooms during the shot")
    if mask:                      # the scoreboard covers part of the target and changes
        x0, y0, x1, y1 = mask
        before[y0:y1, x0:x1] = after[y0:y1, x0:x1] = 0
    centre = np.linalg.inv(h)[:, 2]
    return View(shot, centre[:2] / centre[2], np.sqrt(abs(np.linalg.det(h / h[2, 2]))),
                rectify(before, h, SIZE, EXTENT), rectify(after, h, SIZE, EXTENT), nock_direction(h))


def usual_views(views):
    """Leave out the framings that differ from most."""
    usual = np.median([v.zoom for v in views])
    return [v for v in views if abs(v.zoom / usual - 1) < MAX_ZOOM_DIFFERENCE]


def median_picture(pictures):
    """Median of uint8 pictures of the same size, in strips spread over the processor cores."""
    low, high = (len(pictures) - 1) // 2, len(pictures) // 2

    def strip(rows):
        ordered = np.partition(np.stack([p[rows] for p in pictures]), (low, high), axis=0)
        return ((ordered[low].astype(np.uint16) + ordered[high]) // 2).astype(np.uint8)

    height = len(pictures[0])
    return np.concatenate(list(_WORKERS.map(strip, [slice(y, y + STRIP) for y in range(0, height, STRIP)])))


def locate_views(views):
    """Find the new arrow of every view, given all views of the match; return camera labels."""
    cameras = _cameras([v.centre for v in views])
    clean = {c: median_picture([v.after for v, label in zip(views, cameras) if label == c]) for c in set(cameras)}
    previous = {}
    for camera, v in zip(cameras, views):
        last = previous.get(camera)
        v.impact, _ = locate(v.before, last and last.after, last and last.impact, clean[camera], v.after, v.nock)
        previous[camera] = v
    return cameras


def _views(path, shots, mask):
    views = []
    for shot, (before, after) in zip(shots, _before_and_after(path, shots)):
        try:
            views.append(make_view(shot, before, after, mask))
        except FaceNotFound:
            continue
    if not views:
        raise NoArrowsFound("no close-up of a target face was found in this video")
    return usual_views(views)


def _check(arrows):
    """Compare the ring seen in the picture with the scoreboard; set score and check."""
    for a in arrows:
        if a["official"] is not None:
            a["score"] = a["official"]
            a["check"] = "agrees" if a["ring_seen"] == a["official"] else "differs"
        elif a["official_sum"]:
            seen = [arrows[i - 1]["ring_seen"] for i in a["official_sum"]["arrows"]]
            a["score"] = a["ring_seen"]
            a["check"] = "agrees" if None not in seen and sum(seen) == a["official_sum"]["points"] else "differs"
        else:
            a["score"] = a["ring_seen"]
            a["check"] = "not shown"


def _set_results(arrows, teams, won, shoot_off=None):
    """Return ([one dict per set], warnings) and test the scores against who won each set.

    shoot_off: number of the set that is the shoot-off, if there was one.
    """
    results, warnings = [], []
    for number in sorted({a["set"] for a in arrows}):
        mine = [a for a in arrows if a["set"] == number]
        totals = [sum(a["score"] or 0 for a in mine if a["team"] == team) for team in teams]
        points = won.get(number)
        conflict = bool(points) and np.sign(totals[0] - totals[1]) != np.sign(points[0] - points[1])
        results.append({"set": number, "name": "Shoot-off" if number == shoot_off else f"Set {number}",
                        "totals": dict(zip(teams, totals)),
                        "set_points": dict(zip(teams, points)) if points else None, "conflict": bool(conflict)})
        if conflict:
            close = ", ".join(f'#{a["id"]} {a["team"]} {a["score"]}' for a in mine
                              if a["line_cm"] is not None and a["line_cm"] <= CLOSE_CALL_CM)
            warnings.append(f"{results[-1]['name']}: the scores shown add up to {totals[0]}-{totals[1]}, but the board gave "
                            f"set points {points[0]}-{points[1]}. A judge probably changed a score after the last "
                            f"arrow. Arrows close to a line: {close or 'none'}.")
    return results, warnings


def analyse(path, title):
    """Return (result dict, rectified pictures) for one match video."""
    reader = Reader()
    print("Reading the scoreboard layout ...", flush=True)
    sides, mask, warnings = learn_layout(path, reader)
    print("Scanning the video ...", flush=True)
    fps, shots, times, columns = _scan(path, reader, sides)
    print(f"Locating arrows in {len(shots)} close-ups ...", flush=True)
    views = _views(path, shots, mask)
    cameras = locate_views(views)
    events = score_events(times, columns[:2])[0] if sides else []
    began, extra = _shoot_off(path, reader, sides, mask, events[-1].time) if events else (None, [])
    result = build_result(title, sides, fps, views, cameras, times, columns, began, extra)
    result["warnings"] = warnings + result["warnings"]
    return result, [v.after for v in views]


def build_result(title, sides, fps, views, cameras, times, columns, began=None, extra=()):
    """Join the located arrows with the scoreboard readings into the result dict.

    began: time the shoot-off graphic appeared, or None; extra: the shoot-off's ScoreEvents.
    """
    warnings = []
    events, set_starts = score_events(times, columns[:2]) if sides else ([], [])
    shoot_off = None
    if began is not None:
        keep = sum(t < began for t in times)
        times, columns = times[:keep], [c[:keep] for c in columns]
        shoot_off = len(set_starts) + 2
        set_starts.append(began)
        events += [replace(e, set_number=shoot_off) for e in extra]
        # Both sides may shoot at targets that stood elsewhere before.
        cameras = [None if v.shot.start / fps >= began else c for v, c in zip(views, cameras)]
    shown, unmatched = assign(cameras, [v.shot.start / fps for v in views], events, set_starts)

    arrows, count = [], {}
    for i, (view, s) in enumerate(zip(views, shown)):
        shot, impact = view.shot, view.impact
        key = s.set_number, s.side
        count[key] = count.get(key, 0) + 1
        arrows.append({
            "id": i + 1, "time": round(shot.start / fps, 1), "set": s.set_number,
            "team": sides[s.side].name if s.side is not None else None, "number": count[key],
            "x": round(impact.x, 4) if impact else None, "y": round(impact.y, 4) if impact else None,
            "radius_cm": round(impact.radius * FACE_RADIUS_CM, 1) if impact else None,
            "line_cm": round(line_distance(impact.radius) * FACE_RADIUS_CM, 1) if impact else None,
            "ring_seen": ring_value(impact.radius) if impact else None, "official": s.points,
            "official_sum": {"arrows": [k + 1 for k in s.group], "points": s.group_points} if s.group else None})
    _check(arrows)
    for e in unmatched:
        warnings.append(f"{sides[e.side].name} gained {e.points} at {e.time:.0f} s without a target close-up.")
    names = [s.name for s in sides]
    final = [next((v for v in reversed(held(c)) if v is not None), None) for c in columns[2:]]
    won = set_points_won(times, columns[2:], events) if sides else {}
    if shoot_off:
        shots_off = [sum(a["score"] or 0 for a in arrows if a["set"] == shoot_off and a["team"] == n) for n in names]
        won, final = _with_shoot_off(won, final, shoot_off - 1, shots_off)
    sets, conflicts = _set_results(arrows, names, won, shoot_off) if sides else ([], [])
    warnings += conflicts
    return {"title": title, "teams": names, "set_points": dict(zip(names, final)), "sets": sets,
            "arrows": arrows, "warnings": warnings}


def _picture_with_mark(picture, arrow):
    out = picture.copy()
    if arrow["x"] is not None:
        centre = tuple(int(round((arrow[k] + EXTENT) * SIZE / (2 * EXTENT))) for k in "xy")
        cv2.circle(out, centre, 16, (255, 255, 255), 3)
        cv2.circle(out, centre, 16, (0, 0, 0), 1)
    text = f'#{arrow["id"]} {arrow["team"] or "?"} set {arrow["set"]}: {arrow["score"]}'
    for colour, thick in (((0, 0, 0), 6), ((255, 255, 255), 2)):
        cv2.putText(out, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, colour, thick, cv2.LINE_AA)
    return cv2.resize(out, (600, 600), interpolation=cv2.INTER_AREA)


def write_results(result, pictures, folder):
    """Write result.json, match.svg, set-N.svg and one checked picture per arrow."""
    folder = Path(folder)
    (folder / "arrows").mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for arrow, picture in zip(result["arrows"], pictures):
        _, data = cv2.imencode(".jpg", _picture_with_mark(picture, arrow))
        (folder / "arrows" / f'{arrow["id"]:02d}.jpg').write_bytes(data.tobytes())
    placed = [a for a in result["arrows"] if a["x"] is not None]
    teams = result["teams"]
    (folder / "match.svg").write_text(render(result["title"], placed, teams, result["sets"]), encoding="utf-8")
    for number in sorted({a["set"] for a in placed}):
        name = set_name(result["sets"], number)
        svg = render(f'{result["title"]}, {name.lower()}', [a for a in placed if a["set"] == number], teams,
                     result["sets"])
        (folder / f"{name.lower().replace(' ', '-')}.svg").write_text(svg, encoding="utf-8")


def summary(result):
    """Plain-text report for the terminal."""
    lines = [result["title"]]
    unknown = [None] if any(a["team"] is None for a in result["arrows"]) else []
    for team in result["teams"] + unknown:
        lines.append(f'{team or "Unknown"}  (set points {result["set_points"].get(team)})')
        mine = [a for a in result["arrows"] if a["team"] == team]
        for number in sorted({a["set"] for a in mine}):
            scores = [a["score"] for a in mine if a["set"] == number]
            lines.append(f'  {set_name(result["sets"], number)}: {" ".join(str(s) for s in scores)}')
    checks = [a["check"] for a in result["arrows"]]
    lines.append(f'{len(checks)} arrows. Picture and scoreboard agree on {checks.count("agrees")}, '
                 f'differ on {checks.count("differs")}; {checks.count("not shown")} never shown on the board.')
    for a in result["arrows"]:
        if a["check"] == "differs":
            lines.append(f'  #{a["id"]} {a["team"]} set {a["set"]}: picture {a["ring_seen"]}, board '
                         f'{a["official"] if a["official"] is not None else a["official_sum"]}, '
                         f'{a["radius_cm"]} cm from centre')
    return "\n".join(lines + result["warnings"])


def run(source, output="output", title=None):
    """Analyse a YouTube URL or a local file and write the results."""
    if re.match(r"https?://", source):
        folder = Path(output) / "videos"
        folder.mkdir(parents=True, exist_ok=True)
        path, found = download(source, folder)
    else:
        path, found = Path(source), Path(source).stem
        if not path.is_file():
            raise ValueError(f"file not found: {source}")
    result, pictures = analyse(path, title or found)
    target = Path(output) / re.sub(r"[^\w-]+", "-", path.stem).strip("-")
    write_results(result, pictures, target)
    print(summary(result))
    print(f"Results: {target}")
    return result
