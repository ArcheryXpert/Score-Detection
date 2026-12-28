import math
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from src.video.arrow import EXTENT, SIZE, locate, match_light
from src.video.face import FaceNotFound, apply, fit_face
from src.video.match import assign
from src.video.pipeline import _cameras, _set_results, _with_shoot_off, make_view
from src.video.render import render
from src.video.scoreboard import (Reader, ScoreEvent, find_layout, score_events, set_points_won, shoot_off_boxes,
                                  shows_gain)
from src.video.scoring import ring_value
from src.video.segments import Shot, find_gold


@pytest.mark.parametrize("radius, score", [
    (0.0, 10), (0.09, 10), (0.104, 10), (0.106, 9), (0.204, 9), (0.206, 8), (0.95, 1), (1.004, 1), (1.02, 0)])
def test_a_shaft_touching_a_line_scores_the_higher_ring(radius, score):
    assert ring_value(radius) == score


def _board(*steps):
    """Two samples a second; each step is (seconds, value) held until the next step."""
    values = []
    for seconds, value in steps:
        values += [value] * int(seconds * 2)
    return values


def test_score_events_split_sets_when_the_totals_fall():
    a = _board((5, 0), (10, 9), (10, 19), (10, 0), (5, 8))
    b = _board((25, 0), (10, 0), (5, 0))
    b[40:50] = [10] * 10
    times = [i / 2 for i in range(len(a))]
    events, starts = score_events(times, [a, b])
    assert [(e.side, e.set_number, e.points) for e in events] == [(0, 1, 9), (0, 1, 10), (1, 1, 10), (0, 2, 8)]
    assert starts == [25.0]


def test_a_hidden_board_does_not_create_events():
    a = _board((5, 0), (5, 9), (20, None), (5, 9), (5, 18))
    events, starts = score_events([i / 2 for i in range(len(a))], [a, [0] * len(a)])
    assert [e.points for e in events] == [9, 9] and starts == []


def test_a_set_that_began_while_the_board_was_hidden_starts_when_it_was_last_seen():
    a, b = _board((5, 37), (10, None), (5, 20)), _board((5, 37), (10, None), (5, 0))
    events, starts = score_events(list(range(len(a))), [a, b])
    assert starts == [9] and [(e.set_number, e.side, e.points) for e in events][-1] == (2, 0, 20)


def test_arrows_get_the_side_and_points_the_board_showed():
    shown, unmatched = assign([0, 0, 1, 1], [0, 20, 40, 60],
                              [ScoreEvent(10, 0, 1, 9), ScoreEvent(30, 0, 1, 10),
                               ScoreEvent(50, 1, 1, 8), ScoreEvent(70, 1, 1, 7)], [])
    assert [(s.side, s.points) for s in shown] == [(0, 9), (0, 10), (1, 8), (1, 7)]
    assert unmatched == []


def test_two_arrows_added_in_one_step_keep_only_their_sum():
    shown, _ = assign([0, 1, 1, 0], [0, 20, 40, 60],
                      [ScoreEvent(10, 0, 1, 9), ScoreEvent(55, 1, 1, 17), ScoreEvent(70, 0, 1, 10)], [])
    assert [s.points for s in shown] == [9, None, None, 10]
    assert shown[1].group == shown[2].group == (1, 2) and shown[1].group_points == 17


def test_two_arrows_added_as_twenty_are_both_tens():
    shown, _ = assign([0, 1, 1], [0, 20, 40], [ScoreEvent(10, 0, 1, 9), ScoreEvent(55, 1, 1, 20)], [])
    assert [s.points for s in shown] == [9, 10, 10]


def test_points_just_gained_are_not_taken_for_a_total():
    total = np.full((38, 60, 3), 30, np.uint8)
    cv2.putText(total, "9", (30, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    gained = total.copy()
    cv2.fillPoly(gained, [np.array([[8, 22], [13, 14], [18, 22]])], (60, 220, 90))
    assert shows_gain(gained) and not shows_gain(total)


def test_a_judges_correction_changes_the_arrow_it_follows():
    shown, _ = assign([0, 1], [0, 20], [ScoreEvent(10, 0, 1, 9), ScoreEvent(15, 0, 1, 1), ScoreEvent(30, 1, 1, 8)], [])
    assert [s.points for s in shown] == [10, 8]


def test_an_arrow_the_board_never_showed_keeps_its_team():
    shown, _ = assign([0, 1, 0, 1], [0, 20, 40, 60],
                      [ScoreEvent(10, 0, 1, 9), ScoreEvent(30, 1, 1, 8), ScoreEvent(50, 0, 1, 9)], [])
    assert (shown[3].side, shown[3].points) == (1, None)


def test_cameras_a_few_pixels_apart_are_told_apart():
    rng = np.random.default_rng(1)
    centres = np.array([[628, 337], [626, 332]])[[0, 0, 0, 1, 1, 1, 0, 0, 0]] + rng.normal(0, 0.4, (9, 2))
    assert _cameras(centres) == [0, 0, 0, 1, 1, 1, 0, 0, 0]


def test_one_camera_is_not_split():
    centres = np.array([640, 360]) + np.random.default_rng(1).normal(0, 0.5, (24, 2))
    assert len(set(_cameras(centres))) == 1


def test_set_points_that_contradict_the_scores_are_reported():
    arrows = [{"id": 1, "set": 1, "team": "A", "score": 9, "line_cm": 0.1},
              {"id": 2, "set": 1, "team": "B", "score": 10, "line_cm": 2.0}]
    results, warnings = _set_results(arrows, ["A", "B"], {1: (1, 1)})
    assert results[0]["conflict"] and "#1 A 9" in warnings[0] and "#2" not in warnings[0]
    assert _set_results(arrows, ["A", "B"], {1: (0, 2)})[1] == []


def test_set_points_won_skips_a_set_the_board_did_not_settle():
    events = [ScoreEvent(5, 0, 1, 9), ScoreEvent(25, 0, 2, 9)]
    times = [i / 2 for i in range(80)]
    a = [0 if t < 20 else 2 for t in times]
    assert set_points_won(times, [a, [0] * 80], events) == {1: (2, 0)}


def _flat_target(size, centre):
    flat = np.full((size, size, 3), (230, 230, 230), np.uint8)
    for r, bgr in ((400, (45, 45, 45)), (300, (225, 160, 50)), (200, (75, 65, 215)), (100, (70, 220, 245))):
        cv2.circle(flat, (centre, centre), r, bgr, -1, cv2.LINE_AA)
    return flat


def _tilted_target():
    size, centre = 1100, 550
    flat = _flat_target(size, centre)
    source = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    target = np.float32([[330, 60], [930, 80], [920, 670], [340, 650]])
    camera = cv2.getPerspectiveTransform(source, target)
    frame = cv2.GaussianBlur(cv2.warpPerspective(flat, camera, (1280, 720), borderValue=(90, 120, 90)), (3, 3), 0)
    return frame, camera, centre


def test_face_fit_recovers_a_tilted_target():
    frame, camera, centre = _tilted_target()
    middle = apply(camera, np.array([[centre, centre]], float))[0]
    h, _ = fit_face(frame, tuple(middle), (110, 107))
    truth = np.array([[0.0, 0.0], [0.15, -0.1], [-0.35, 0.3]])
    found = apply(h, apply(camera, truth * 500 + centre))
    radii = np.linalg.norm(found, axis=1), np.linalg.norm(truth, axis=1)
    assert np.abs(radii[0] - radii[1]).max() < 0.002       # decides the score
    assert np.abs(found - truth).max() < 0.01              # rings leave the rotation loose by a degree or so


def test_face_fit_recovers_a_target_seen_steeply_from_a_corner():
    size, centre = 1100, 550
    turn, tilt = np.deg2rad(45), np.deg2rad(65)
    rotation = cv2.Rodrigues(tilt * np.array([math.cos(turn), math.sin(turn), 0]))[0]
    lens = np.array([[1100, 0, 640], [0, 1100, 360], [0, 0, 1.0]])
    camera = lens @ np.column_stack([rotation[:, 0], rotation[:, 1], [0, 0, 4]]) @ np.array(
        [[1 / 500, 0, -centre / 500], [0, 1 / 500, -centre / 500], [0, 0, 1]])
    frame = cv2.warpPerspective(_flat_target(size, centre), camera, (1280, 720), borderValue=(90, 120, 90))
    gold = apply(camera, [[centre + 100 * math.cos(a), centre + 100 * math.sin(a)] for a in np.linspace(0, 6.28, 90)])
    h, _ = fit_face(frame, tuple(gold.mean(axis=0)), tuple(np.ptp(gold, axis=0)))
    truth = np.array([[0.0, 0.0], [0.3, 0.3], [0.3, -0.3], [-0.5, 0.1]])
    found = apply(h, apply(camera, truth * 500 + centre))
    assert np.abs(np.linalg.norm(found, axis=1) - np.linalg.norm(truth, axis=1)).max() < 0.004


def test_a_shot_in_which_the_camera_zooms_is_not_compared():
    frame, camera, centre = _tilted_target()
    middle = apply(camera, [[centre, centre]])[0]
    make_view(Shot(0, 50, tuple(middle), (110, 107)), frame.copy(), frame.copy(), None)
    make_view(Shot(0, 50, tuple(middle), (80, 107)), frame.copy(), frame.copy(), None)    # an arrow cuts off one side
    with pytest.raises(FaceNotFound, match="zoom"):          # the gold was half as wide during most of the shot
        make_view(Shot(0, 50, tuple(middle), (55, 54)), frame.copy(), frame.copy(), None)


def test_svg_has_one_marker_per_arrow_and_escapes_names():
    arrows = [{"x": 0.05, "y": -0.1, "team": "A & <B>", "set": 1, "number": 1, "score": 9, "radius_cm": 6.8,
               "check": "agrees"},
              {"x": -0.2, "y": 0.1, "team": "C", "set": 1, "number": 1, "score": 8, "radius_cm": 13.6,
               "check": "not shown"}]
    root = ET.fromstring(render("Final", arrows, ["A & <B>", "C"]))
    markers = [g for g in root.iter("{http://www.w3.org/2000/svg}g") if g.get("class") == "arrow"]
    assert len(markers) == 2 * len(arrows)        # full target and enlarged centre
    assert {m.get("data-team") for m in markers} == {"A & <B>", "C"}


def test_svg_without_a_scoreboard_still_lists_the_scores():
    svg = render("Practice", [{"x": 0, "y": 0, "team": None, "set": 1, "number": 1, "score": 10, "radius_cm": 0.0,
                               "check": "not shown"}], [])
    assert "Team not known" in svg and "No scoreboard was read" in svg


def _reading(x, y, text, half=20):
    return x - half, y - 8, x + half, y + 8, text


def test_layout_with_two_line_names_and_numbers_often_read_together():
    names = [_reading(417, 640, "MARCUS"), _reading(423, 654, "D'ALMEIDA"),
             _reading(866, 640, "ANDRES"), _reading(866, 654, "TEMINO")]
    extra = [_reading(536, 610, "29"), _reading(640, 610, "SETMAX"), _reading(742, 610, "28")]
    apart = names + extra + [_reading(x, 648, t, 10) for x, t in ((537, "18"), (607, "2"), (673, "4"), (743, "9"))]
    merged = names + extra + [_reading(572, 648, "18\u00b72"), _reading(673, 648, "4", 10), _reading(743, 648, "9", 10)]
    sides, _ = find_layout([apart] * 3 + [merged] * 7, 1280)
    assert [s.name for s in sides] == ["MARCUS D'ALMEIDA", "ANDRES TEMINO"]
    middles = [(b[0] + b[2]) / 2 for s in sides for b in (s.total, s.set_points)]
    assert middles == pytest.approx([537, 607, 743, 673], abs=2)


def test_layout_joins_a_two_letter_first_name():
    names = [(390, 632, 413, 648, "AN"), (388, 646, 418, 663, "SAN"),
             (824, 631, 890, 648, "DIANANDA"), (811, 647, 890, 663, "CHOIRUNISA")]
    numbers = [_reading(x, 648, n, 10) for x, n in ((537, "10"), (602, "0"), (672, "2"), (743, "9"))]
    sides, _ = find_layout([names + numbers] * 5, 1280)
    assert [s.name for s in sides] == ["AN SAN", "DIANANDA CHOIRUNISA"]


def test_layout_with_one_row_per_team_keeps_the_teams_apart():
    row = lambda y, name, *numbers: [(157, y - 12, 226, y + 12, name)] + [
        _reading(x, y, n, 8) for x, n in zip((365, 415, 668, 718), numbers)]
    sides, _ = find_layout([row(610, "KOREA", "10", "9", "19", "0") + row(642, "INDIA", "9", "9", "18", "0")] * 5, 1280)
    assert [s.name for s in sides] == ["KOREA", "INDIA"]
    assert [(s.total[0] + s.total[2]) / 2 for s in sides] == pytest.approx([668, 668], abs=2)
    assert shoot_off_boxes(sides, 1280) is None


def test_a_lone_digit_in_a_small_frame_is_read():
    frame = np.full((60, 60, 3), (190, 180, 20), np.uint8)
    frame[12:46, 14:46] = 0
    reader = Reader()
    assert reader.boxed_number(frame, (14, 12, 46, 46)) is None
    cv2.putText(frame, "9", (22, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    assert reader.boxed_number(frame, (14, 12, 46, 46)) == 9


def test_a_shoot_off_shares_the_last_set_and_decides_the_match():
    before = {1: (0, 2), 2: (2, 0), 3: (0, 2), 4: (2, 0)}
    won, final = _with_shoot_off(before, [4, 4], 5, [9, 10])
    assert (won[5], won[6], final) == ((1, 1), (0, 1), [5, 6])
    won, final = _with_shoot_off(before, [5, 5], 5, [10, 10])
    assert 6 not in won and final == [5, 5]


def test_shoot_off_arrows_take_their_side_from_the_board_not_the_camera():
    events = [ScoreEvent(10, 0, 1, 9), ScoreEvent(30, 1, 1, 8), ScoreEvent(110, 1, 2, 10), ScoreEvent(130, 0, 2, 9)]
    shown, unmatched = assign([0, 1, None, None], [0, 20, 100, 120], events, [90])
    assert [(s.side, s.points) for s in shown] == [(0, 9), (1, 8), (1, 10), (0, 9)] and unmatched == []


def test_gold_is_found_in_a_washed_out_picture():
    frame = np.full((720, 1280, 3), (245, 225, 150), np.uint8)
    cv2.circle(frame, (640, 355), 240, (175, 175, 250), -1)
    cv2.circle(frame, (640, 355), 120, (165, 250, 252), -1)
    assert find_gold(frame) is not None


def _face_picture():
    middle, scale = SIZE / 2, SIZE / (2 * EXTENT)
    picture = np.full((SIZE, SIZE, 3), 40, np.uint8)
    for radius, colour in ((0.6, (200, 150, 60)), (0.4, (90, 90, 215)), (0.2, (80, 220, 235))):
        cv2.circle(picture, (int(middle), int(middle)), int(radius * scale), colour, -1)
    noise = np.random.default_rng(0).normal(0, 2, picture.shape)
    return np.clip(picture + noise, 0, 255).astype(np.uint8)


def test_an_arrow_with_a_sun_shadow_lands_at_the_bend():
    px = lambda x, y: tuple(int(round((v + EXTENT) * SIZE / (2 * EXTENT))) for v in (x, y))
    clean = _face_picture()
    entry, nock, shadow_end = (0.06, 0.05), (0.05, -0.17), (0.24, 0.42)
    after = clean.copy()
    cv2.line(after, px(*entry), px(*shadow_end), (45, 60, 90), 6, cv2.LINE_AA)
    cv2.line(after, px(*nock), px(*entry), (30, 30, 30), 6, cv2.LINE_AA)
    impact, _ = locate(clean, None, None, clean, after, np.array([0.0, -1.0]))
    assert math.dist((impact.x, impact.y), entry) < 0.015


def _with_arrow(picture, entry, nock, colour=(30, 30, 30), width=6):
    px = lambda x, y: tuple(int(round((v + EXTENT) * SIZE / (2 * EXTENT))) for v in (x, y))
    out = picture.copy()
    cv2.line(out, px(*nock), px(*entry), colour, width, cv2.LINE_AA)
    return out


UP = np.array([0.0, -1.0])


def test_scraps_above_an_arrow_do_not_turn_it_into_a_shadow():
    clean = _face_picture()
    entry, nock = (0.13, 0.07), (0.15, -0.11)
    after = _with_arrow(_with_arrow(clean, entry, nock), nock, (0.10, -0.165), (60, 170, 180))
    impact, _ = locate(clean, None, None, clean, after, UP)
    assert math.dist((impact.x, impact.y), entry) < 0.015


def test_an_arrow_that_only_trembles_in_the_close_up_lands_where_its_shaft_ends():
    clean = _with_arrow(_face_picture(), (0.066, 0.05), (0.08, 0.05), width=16)     # a printed number
    entry, nock = (0.07, 0.10), (0.08, -0.12)
    after = _with_arrow(clean, entry, nock)
    before = after.copy()
    top = slice(0, int((-0.02 + EXTENT) * SIZE / (2 * EXTENT)))
    before[top] = (after[top] * 0.8 + clean[top] * 0.2).astype(np.uint8)     # the nock end was blurred
    impact, _ = locate(before, None, None, clean, after, UP)
    assert math.dist((impact.x, impact.y), entry) < 0.015


def test_changed_light_is_not_taken_for_an_arrow():
    clean = _face_picture()
    darker = (clean * 0.7).astype(np.uint8)
    assert np.abs(match_light(clean, darker).astype(int) - darker).mean() < 4
