import http.client
import json
import threading

import cv2
import numpy as np
import pytest

from src.video.live import LiveScorer
from src.web import server as web
from src.web.match import Match, is_youtube_link
from src.web.server import Server, byte_range

FPS = 25
RADIUS = 260
RINGS = [(1.0, (245, 245, 245)), (0.8, (35, 35, 35)), (0.6, (230, 180, 60)), (0.4, (60, 60, 235)), (0.2, (70, 225, 255))]


def _target(*arrows):
    """A close-up of a target; arrows are (x, y) in target radii, their nocks above as on television."""
    frame = np.full((720, 1280, 3), 90, np.uint8)
    for share, colour in RINGS:
        cv2.circle(frame, (640, 360), round(share * RADIUS), colour, -1, cv2.LINE_AA)
    for ring in range(1, 11):
        colour = (240, 240, 240) if ring in (7, 8) else (20, 20, 20)
        cv2.circle(frame, (640, 360), round(ring / 10 * RADIUS), colour, 1, cv2.LINE_AA)
    for x, y in arrows:
        tip = round(640 + x * RADIUS), round(360 + y * RADIUS)
        cv2.line(frame, tip, (tip[0] + 5, tip[1] - 45), (15, 15, 15), 4, cv2.LINE_AA)
    return frame


def _play(scorer, *parts):
    """Feed (seconds, picture) parts; return what was known after each change as (time, result)."""
    seen, index = [], 0
    for seconds, frame in parts:
        for _ in range(round(seconds * FPS)):
            if scorer.wants(index) and scorer.feed(index, frame):
                seen.append((index / FPS, scorer.result))
            index += 1
    scorer.finish()
    return seen


def test_an_arrow_is_shown_while_its_close_up_is_still_on():
    first, second = (0.3, -0.2), (-0.25, 0.3)
    field = np.full((720, 1280, 3), 90, np.uint8)
    scorer = LiveScorer("Test", None, [], None, FPS)
    seen = _play(scorer, (2, field), (1, _target()), (4, _target(first)), (3, field),
                 (1, _target(first)), (4, _target(first, second)), (3, field))
    arrows = scorer.result["arrows"]
    assert len(arrows) == 2
    for arrow, (x, y), shot in zip(arrows, (first, second), (2, 10)):
        assert np.hypot(arrow["x"] - x, arrow["y"] - y) < 0.03
        assert shot < arrow["found_at"] < shot + 5
    assert all(len(result["arrows"]) < 2 for time, result in seen if time < 10)


@pytest.mark.parametrize("url, good", [
    ("https://www.youtube.com/watch?v=abc", True), ("https://youtu.be/abc?si=x", True),
    ("https://youtube.com.evil.example/watch?v=abc", False), ("file:///C:/secret.mp4", False), ("--exec", False)])
def test_only_youtube_links_are_opened(url, good):
    assert is_youtube_link(url) == good


@pytest.mark.parametrize("header, wanted", [
    (None, None), ("bytes=0-", (0, 99)), ("bytes=10-19", (10, 19)), ("bytes=90-500", (90, 99)), ("bytes=-5", (95, 99)),
    ("bytes=0-1,5-6", None)])
def test_byte_range(header, wanted):
    assert byte_range(header, 100) == wanted


def test_a_range_behind_the_end_is_refused():
    with pytest.raises(ValueError):
        byte_range("bytes=100-", 100)


@pytest.fixture
def server(tmp_path, monkeypatch):
    video = tmp_path / "match.mp4"
    video.write_bytes(bytes(range(100)))

    class Ready(Match):
        def start(self):
            self.path = video
            self._add(0.0, {"arrows": []})
            self._add(1.0, {"arrows": [1]})

    monkeypatch.setattr(web, "Match", Ready)
    running = Server(0, tmp_path)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield running
    running.shutdown()
    running.server_close()


def _ask(server, method, path, body=None, **headers):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    headers = {name.replace("_", "-"): value for name, value in headers.items()}
    connection.request(method, path, body, headers)
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response, data


def _open(server, url="https://youtu.be/abc"):
    return _ask(server, "POST", "/api/match", json.dumps({"url": url}), Content_Type="application/json")


def test_the_page_gets_only_updates_it_has_not_seen(server):
    first = json.loads(_open(server)[1])
    assert len(first["updates"]) == 2
    later = json.loads(_ask(server, "GET", f"/api/match?id={first['id']}&after=1")[1])
    assert [u["time"] for u in later["updates"]] == [1.0]
    other = json.loads(_ask(server, "GET", "/api/match?id=older&after=1")[1])
    assert len(other["updates"]) == 2


def test_the_same_link_carries_on_and_another_replaces_it(server):
    first, again, other = (json.loads(_open(server, u)[1])["id"]
                           for u in ("https://youtu.be/abc", "https://youtu.be/abc", "https://youtu.be/def"))
    assert first == again != other


def test_the_player_can_jump_in_the_video(server):
    match = json.loads(_open(server)[1])["id"]
    response, data = _ask(server, "GET", f"/video/{match}", Range="bytes=10-12")
    assert response.status == 206 and data == bytes([10, 11, 12])
    assert response.getheader("Content-Range") == "bytes 10-12/100"


def test_other_links_and_other_sites_are_refused(server):
    assert _open(server, "https://example.com/v")[0].status == 422
    assert _ask(server, "POST", "/api/match", "{}", Content_Type="text/plain")[0].status == 400
    assert _ask(server, "GET", "/api/match", Host="evil.example")[0].status == 403


def test_the_page_carries_the_target(server):
    page = _ask(server, "GET", "/")[1].decode()
    assert page.count("<circle") >= 10 and "<!--TARGET-->" not in page and "/*COLOURS*/" not in page
