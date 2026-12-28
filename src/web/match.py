"""One match being downloaded and scored in the background for the web page."""
import threading
import traceback
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

import cv2

from src.video.live import LiveScorer
from src.video.pipeline import download, learn_layout, open_video, picture
from src.video.scoreboard import Reader

YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}
PROGRESS_SECONDS = 1.0       # of video between two reports of how far the analysis is


def is_youtube_link(url):
    parts = urlparse(url)
    return parts.scheme in ("http", "https") and parts.hostname in YOUTUBE_HOSTS


class Match:
    """`updates` holds (video time, result): what was known once that much video had been seen."""

    def __init__(self, url, folder):
        self.id, self.url, self.path = uuid4().hex, url, None
        self._folder = Path(folder)
        self._lock, self._stop = threading.Lock(), threading.Event()
        self._status = {"state": "downloading", "progress": 0.0, "title": None, "analysed": 0.0,
                        "duration": None, "warnings": [], "error": None}
        self._updates = []

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self._stop.set()

    def snapshot(self, after=0):
        """Return the status and the updates from number `after` on."""
        with self._lock:
            return {"id": self.id, "url": self.url, **self._status, "next": len(self._updates),
                    "updates": [{"time": t, "result": r} for t, r in self._updates[after:]]}

    @property
    def failed(self):
        return self._status["state"] == "failed"

    def _set(self, **values):
        with self._lock:
            self._status.update(values)

    def _downloading(self, status):
        if self._stop.is_set():
            raise InterruptedError
        total = status.get("total_bytes") or status.get("total_bytes_estimate")
        if total:
            self._set(progress=min(1.0, status.get("downloaded_bytes", 0) / total))

    def _run(self):
        try:
            self._folder.mkdir(parents=True, exist_ok=True)
            self.path, title = download(self.url, self._folder, self._downloading)
            self._set(state="reading scoreboard", title=title)
            reader = Reader()
            sides, mask, warnings = learn_layout(self.path, reader)
            self._score(title, reader, sides, mask, warnings)
        except Exception as error:      # shown on the page; there is nobody else to catch it
            if not self._stop.is_set():
                traceback.print_exc()
                self._set(state="failed", error=str(error) or type(error).__name__)

    def _score(self, title, reader, sides, mask, warnings):
        capture = open_video(self.path)
        fps = capture.get(cv2.CAP_PROP_FPS)
        scorer = LiveScorer(title, reader, sides, mask, fps)
        self._set(state="scoring", warnings=warnings, duration=capture.get(cv2.CAP_PROP_FRAME_COUNT) / fps)
        self._add(0.0, scorer.result)
        index, report_every = 0, round(PROGRESS_SECONDS * fps)
        while capture.grab():
            if self._stop.is_set():
                return
            if scorer.wants(index) and (frame := picture(capture)) is not None and scorer.feed(index, frame):
                self._add(index / fps, scorer.result)
            if index % report_every == 0:
                self._set(analysed=index / fps)
            index += 1
        scorer.finish()
        self._add(index / fps, scorer.result)
        self._set(state="done", analysed=index / fps)

    def _add(self, time, result):
        with self._lock:
            self._updates.append((time, result))
