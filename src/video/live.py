"""Find and score arrows while the video plays, using only what has been shown so far."""
from collections import deque

import numpy as np

from .arrow import locate
from .face import FaceNotFound
from .pipeline import (AFTER_FRAMES, BEFORE_FRAMES, MAX_ZOOM_DIFFERENCE, SHOOT_OFF_SECONDS, WIDTH, _cameras,
                       build_result, locate_views, make_view, median_picture, usual_views)
from .scoreboard import SAMPLE_SECONDS, SHOOT_OFF, held, score_events, shoot_off_boxes
from .segments import MAX_CENTRE_JUMP, MAX_GAP_FRAMES, MIN_SECONDS, SCAN_STEP, Shot, find_gold

PREVIEW_SECONDS = 0.5        # between tries to find the arrow while its close-up is still on
SAME_PLACE = 0.01            # two tries this close together, in target radii, show the arrow
FIRST_REVIEW = 4             # shots; reviewed again each time their number has doubled
MIN_SHOOT_OFF_POINTS = 4     # no match is level and over before both sides have these


class LiveScorer:
    """Takes every frame of a match in order; `result` is what is known at that moment."""

    def __init__(self, title, reader, sides, mask, fps):
        self._title, self._reader, self._sides, self._mask, self._fps = title, reader, sides, mask, fps
        self._every = max(1, round(fps * SAMPLE_SECONDS))
        self._boxes = [s.total for s in sides] + [s.set_points for s in sides]
        self._times, self._columns = [], [[] for _ in self._boxes]
        self._began, self._last_look = None, 0.0
        self._cells = shoot_off_boxes(sides, WIDTH) if sides else None
        self._shoot_off = [], ([], [])
        self._shot, self._first, self._last = None, [], deque(maxlen=MAX_GAP_FRAMES + SCAN_STEP - AFTER_FRAMES.start)
        self.views = []
        self._preview, self._tried = None, None
        self._found_at = {}          # first frame of a shot -> video time its arrow was first shown
        self.result = self._build()

    def wants(self, index):
        """Whether `feed` needs the picture of this frame; decoding can be skipped otherwise."""
        return self._shot is not None or index % SCAN_STEP == 0 or index % self._every == 0

    def feed(self, index, frame):
        """Take one frame, 1280 pixels wide. Return True when `result` changed."""
        changed = False
        if index % SCAN_STEP == 0:
            changed = self._follow_shot(index, find_gold(frame))
        if self._shot:
            if len(self._first) < BEFORE_FRAMES.stop:
                self._first.append(frame)
            self._last.append((index, frame))
            since = index - self._shot.start
            if not self._preview and since and since % round(PREVIEW_SECONDS * self._fps) == 0 and self._shot.end == index - index % SCAN_STEP:
                changed |= self._try_early(index)
        if self._sides and index % self._every == 0:
            self._read_board(index / self._fps, frame)
            changed = True
        return self._update() if changed else False

    def finish(self):
        """End of the video: close the last shot."""
        if self._shot:
            self._close_shot(self._shot.end)
        self._review()
        self._update()

    def _review(self):
        """Locate all arrows again: the more shots, the better the picture of the target without arrows."""
        if self.views:
            locate_views(usual_views(self.views))

    def _follow_shot(self, index, gold):
        shot, closed = self._shot, False
        if shot and (index - shot.end > MAX_GAP_FRAMES
                     or gold and abs(gold[0] - shot.centre[0]) >= MAX_CENTRE_JUMP * WIDTH):
            closed = self._close_shot(index)
            shot = None
        if gold and shot:
            shot.end = index
        elif gold:
            self._shot = Shot(index, index, gold[:2], gold[2:])
            self._first, self._tried = [], None
            self._last.clear()
        return closed

    def _view(self):
        """View of the current shot up to now, with its arrow located."""
        frames = [f for i, f in self._last if i <= self._shot.end][AFTER_FRAMES]
        try:
            view = make_view(self._shot, median_picture(self._first[BEFORE_FRAMES]), median_picture(frames), self._mask)
        except FaceNotFound:
            return None
        views = self.views + [view]
        usual = np.median([v.zoom for v in views])
        if abs(view.zoom / usual - 1) >= MAX_ZOOM_DIFFERENCE:
            return view
        views = usual_views(views)
        cameras = _cameras([v.centre for v in views])
        same = [v for v, c in zip(views, cameras) if c == cameras[-1]]
        last = same[-2] if len(same) > 1 else None
        view.impact, _ = locate(view.before, last and last.after, last and last.impact,
                                self._clean(same), view.after, view.nock)
        return view

    @staticmethod
    def _clean(views):
        return median_picture([v.after for v in views])

    def _close_shot(self, index):
        shot, view = self._shot, None
        if (shot.end - shot.start) / self._fps >= MIN_SECONDS:
            view = self._view()
        self._shot, had_preview, self._preview = None, self._preview, None
        if view:
            self.views.append(view)
            self._found_at.setdefault(shot.start, index / self._fps)
            count = len(self.views)
            if count >= FIRST_REVIEW and count & (count - 1) == 0:
                self._review()
        return bool(view or had_preview)

    def _try_early(self, index):
        """Show the arrow before its close-up ends, once two tries agree."""
        if (self._shot.end - self._shot.start) / self._fps < MIN_SECONDS:
            return False
        view = self._view()
        now, before = view and view.impact, self._tried
        self._tried = now
        if not now or not before or np.hypot(now.x - before.x, now.y - before.y) > SAME_PLACE:
            return False
        self._preview = view
        self._found_at.setdefault(self._shot.start, index / self._fps)
        return True

    def _read_board(self, time, frame):
        if self._began is None:
            self._times.append(time)
            for column, box in zip(self._columns, self._boxes):
                column.append(self._reader.number(frame, box))
            if time - self._last_look >= SHOOT_OFF_SECONDS and self._may_be_level():
                self._last_look = time
                x0, y0, x1, y1 = self._mask
                if any(SHOOT_OFF.search(r[4]) for r in self._reader.full_frame(frame[y0:y1, x0:x1])):
                    self._began = time
        elif self._cells:
            times, scores = self._shoot_off
            times.append(time)
            for column, box in zip(scores, self._cells):
                column.append(self._reader.boxed_number(frame, box))

    def _may_be_level(self):
        a, b = (held(c)[-1] for c in self._columns[2:])
        return a is not None and a == b and a >= MIN_SHOOT_OFF_POINTS

    def _build(self):
        views = self.views + ([self._preview] if self._preview else [])
        views = usual_views(views) if views else []
        cameras = _cameras([v.centre for v in views]) if views else []
        extra = score_events(*self._shoot_off)[0] if self._began is not None else []
        result = build_result(self._title, self._sides, self._fps, views, cameras, self._times,
                              self._columns, self._began, extra)
        for arrow, view in zip(result["arrows"], views):
            arrow["found_at"] = round(self._found_at[view.shot.start], 2)
        return result

    def _update(self):
        new = self._build()
        changed, self.result = new != self.result, new
        return changed
