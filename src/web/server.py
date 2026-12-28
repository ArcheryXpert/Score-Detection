"""Local web server: the page, the match being scored and its video."""
import json
import mimetypes
import re
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from src.video.render import TEAM_COLOURS, UNKNOWN_COLOUR, target

from .match import Match, is_youtube_link

PAGE = Path(__file__).with_name("index.html")
MAX_BODY = 4096
CHUNK = 256 * 1024


def page():
    """The page, with the same target and team colours as the SVG files."""
    colours = json.dumps({"teams": TEAM_COLOURS, "unknown": UNKNOWN_COLOUR})
    return PAGE.read_text(encoding="utf-8").replace("<!--TARGET-->", target()).replace("/*COLOURS*/null", colours)


def byte_range(header, size):
    """Return (first, last) byte asked for, None for the whole file; ValueError when out of reach."""
    if not header:
        return None
    found = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if not found or found.group(1) == found.group(2) == "":
        return None                       # several ranges or nonsense: send everything
    first, last = found.groups()
    if first == "":
        first, last = max(0, size - int(last)), size - 1
    else:
        first, last = int(first), min(int(last), size - 1) if last else size - 1
    if first > last or first >= size:
        raise ValueError("range outside the file")
    return first, last


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port, folder):
        super().__init__(("127.0.0.1", port), Handler)
        self.folder, self.match, self.lock = folder, None, threading.Lock()

    def open_match(self, url):
        """Score `url`, or carry on with it when it is the current match already."""
        with self.lock:
            if self.match is None or self.match.url != url or self.match.failed:
                if self.match:
                    self.match.stop()
                self.match = Match(url, self.folder)
                self.match.start()
            return self.match


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        if not self._is_local():
            return
        url = urlparse(self.path)
        match = self.server.match
        if url.path == "/":
            self._send(page().encode(), "text/html; charset=utf-8")
        elif url.path == "/api/match":
            after = parse_qs(url.query).get("after", ["0"])[0]
            known = parse_qs(url.query).get("id", [""])[0]
            if match is None:
                self._json(None)
            else:
                self._json(match.snapshot(int(after) if after.isdigit() and known == match.id else 0))
        elif match and match.path and url.path == f"/video/{match.id}":
            self._video(match.path)
        else:
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if not self._is_local():
            return
        length = self.headers.get("Content-Length", "")
        # Other sites cannot send this content type here without the browser asking first.
        json_body = self.headers.get_content_type() == "application/json"
        if self.path != "/api/match" or not json_body or not length.isdigit() or int(length) > MAX_BODY:
            self.close_connection = True
            return self._json({"error": "bad request"}, HTTPStatus.BAD_REQUEST)
        try:
            url = json.loads(self.rfile.read(int(length)))["url"].strip()
        except (ValueError, KeyError, TypeError, AttributeError):
            return self._json({"error": "bad request"}, HTTPStatus.BAD_REQUEST)
        if not is_youtube_link(url):
            return self._json({"error": "This is not a YouTube link."}, HTTPStatus.UNPROCESSABLE_ENTITY)
        self._json(self.server.open_match(url).snapshot(), HTTPStatus.CREATED)

    def _is_local(self):
        """Refuse requests for another host name, which a hostile site could point at this computer."""
        if urlparse(f"//{self.headers.get('Host', '')}").hostname in ("localhost", "127.0.0.1"):
            return True
        self.close_connection = True
        self._json({"error": "forbidden"}, HTTPStatus.FORBIDDEN)
        return False

    def _json(self, value, status=HTTPStatus.OK):
        self._send(json.dumps(value).encode(), "application/json", status)

    def _send(self, data, kind, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _video(self, path):
        size = path.stat().st_size
        try:
            wanted = byte_range(self.headers.get("Range"), size)
        except ValueError:
            return self._json({"error": "range"}, HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
        first, last = wanted or (0, size - 1)
        self.send_response(HTTPStatus.PARTIAL_CONTENT if wanted else HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(last - first + 1))
        if wanted:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.end_headers()
        try:
            with path.open("rb") as file:
                file.seek(first)
                left = last - first + 1
                while left and (data := file.read(min(CHUNK, left))):
                    self.wfile.write(data)
                    left -= len(data)
        except ConnectionError:           # the player jumped elsewhere
            self.close_connection = True

    def log_message(self, *args):
        pass
