"""Decide which side shot each arrow and what the scoreboard gave it."""
from collections import Counter
from dataclasses import dataclass

from .scoreboard import MAX_REVISION


@dataclass
class Shown:
    """What the scoreboard says about one arrow."""
    set_number: int
    side: int | None = None
    points: int | None = None       # None when the board never showed this arrow alone
    group: tuple = ()               # arrows the board added in one step, if more than one
    group_points: int | None = None


def _groups(starts, sets, events, sides):
    """Yield (event, indexes of the arrows it covers) in time order."""
    used = set()
    for event in events:
        yield event, [i for i, start in enumerate(starts)
                      if i not in used and start <= event.time and sets[i] == event.set_number
                      and sides[i] in (None, event.side)]
        used |= {i for i, start in enumerate(starts)
                 if start <= event.time and sides[i] in (None, event.side)}


def camera_sides(cameras, starts, sets, events):
    """Each side has its own target, so learn which camera shows which side by majority."""
    votes = {c: Counter() for c in set(cameras)}
    for event, found in _groups(starts, sets, events, [None] * len(starts)):
        if len(found) == 1 and cameras[found[0]] is not None:
            votes[cameras[found[0]]][event.side] += 1
    winners = {c: v.most_common(1)[0][0] for c, v in votes.items() if v}
    # One camera for both sides says nothing about who shot.
    return winners if len(set(winners.values())) == 2 else {}


def assign(cameras, starts, events, set_starts):
    """Return (list of Shown, one per arrow; ScoreEvents that belong to no close-up).

    A camera is None where its target belongs to no fixed side, as in a shoot-off.
    """
    sets = [1 + sum(t < start for t in set_starts) for start in starts]
    by_camera = camera_sides(cameras, starts, sets, events)
    sides = [by_camera.get(c) for c in cameras]
    shown = [Shown(n, side) for n, side in zip(sets, sides)]
    unmatched, latest = {}, {}
    for event, found in _groups(starts, sets, events, sides):
        key = event.side, event.set_number
        if not found:
            last = latest.get(key)
            if last is not None and abs(event.points) <= MAX_REVISION and shown[last].points is not None \
                    and 0 <= shown[last].points + event.points <= 10:
                shown[last].points += event.points
            else:
                unmatched.setdefault(key, []).append(event)
            continue
        latest[key] = found[-1]
        points = event.points
        if len(found) > 1:
            # Points the board gave this side too early belong to the arrows it skipped.
            points += sum(e.points for e in unmatched.pop(key, []))
        for i in found:
            shown[i].side = event.side
            if len(found) == 1 and 0 <= points <= 10:
                shown[i].points = points
            elif points == 10 * len(found):
                shown[i].points = 10
            else:
                shown[i].group, shown[i].group_points = tuple(found), points
    return shown, [e for group in unmatched.values() for e in group]
