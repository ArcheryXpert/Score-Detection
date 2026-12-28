import math

import cv2
import numpy as np
import pytest

from src.video.face import FaceNotFound
from src.video.photos import FixedCamera, score_photos

CENTRE, RADIUS = 700, 600       # of the target in the drawn pictures, in pixels
STILL = np.eye(3)


def _face():
    """A target with the small marks, holes and creases a used one has."""
    face = np.full((1400, 1400, 3), (225, 230, 230), np.uint8)
    for r, colour in ((0.8, (45, 45, 45)), (0.6, (200, 150, 60)), (0.4, (90, 90, 215)), (0.2, (80, 220, 235))):
        cv2.circle(face, (CENTRE, CENTRE), int(r * RADIUS), colour, -1, cv2.LINE_AA)
    for r in range(1, 11):
        cv2.circle(face, (CENTRE, CENTRE), int(r / 10 * RADIUS), (20, 20, 20), 2, cv2.LINE_AA)
    random = np.random.default_rng(3)
    for x, y in random.integers(100, 1300, (500, 2)):
        cv2.circle(face, (int(x), int(y)), int(random.integers(2, 5)), random.integers(0, 255, 3).tolist(), -1)
    return face


def _pixel(point):
    return tuple(int(round(CENTRE + v * RADIUS)) for v in point)


def _photo(face, move=STILL, blur=0.8):
    lean = np.array([[1, 0.02, -20], [0.03, 1, 30], [1e-6, -9e-5, 1]])       # seen from below
    return cv2.GaussianBlur(cv2.warpPerspective(face, move @ lean, (1400, 1400)), (0, 0), blur)


def _shoot(face, entry):
    out = face.copy()
    cv2.line(out, _pixel((entry[0] + 0.01, entry[1] - 0.2)), _pixel(entry), (25, 25, 25), 7, cv2.LINE_AA)
    return out


ENTRIES = [(0.05, 0.08), (-0.25, 0.1), (0.3, -0.1)]
MOVES = [np.array([[1, 0.006, 9], [-0.006, 1, -14], [0, 0, 1]]), np.array([[1.01, 0, -22], [0, 1.01, 8], [0, 0, 1]]),
         np.array([[1, -0.01, 15], [0.01, 1, 5], [2e-6, 0, 1]])]


@pytest.mark.parametrize("blur", [0.8, 2.2])
def test_arrows_are_found_while_the_phone_moves_a_little_and_refocuses(blur):
    face = _face()
    camera = FixedCamera(_photo(face))
    for entry, move in zip(ENTRIES, MOVES):
        face = _shoot(face, entry)
        impact, _ = camera.add(_photo(face, move, blur))
        assert math.dist((impact.x, impact.y), entry) < 0.02


def test_a_photo_without_a_new_arrow_gives_none():
    camera = FixedCamera(_photo(_face()))
    assert camera.add(_photo(_face(), MOVES[0]))[0] is None


def test_a_photo_of_something_else_is_refused():
    camera = FixedCamera(_photo(_face()))
    noise = np.random.default_rng(0).integers(0, 255, (1400, 1400, 3)).astype(np.uint8)
    for other in (noise, np.zeros_like(noise)):
        with pytest.raises(FaceNotFound):
            camera.add(other)


def test_the_first_photo_must_show_a_target():
    with pytest.raises(FaceNotFound):
        FixedCamera(np.full((800, 600, 3), 90, np.uint8))


def test_a_folder_of_photos_gives_scores_and_a_target_drawing(tmp_path):
    folder, face = tmp_path / "end one", _face()
    folder.mkdir()
    cv2.imwrite(str(folder / "1.png"), _photo(face))
    for number, entry in zip((2, 10), ENTRIES):          # photo 10 comes after photo 2
        face = _shoot(face, entry)
        cv2.imwrite(str(folder / f"{number}.png"), _photo(face))
    cv2.imwrite(str(folder / "11.png"), _photo(face))
    result = score_photos(folder, tmp_path / "out")
    assert [a["score"] for a in result["arrows"]] == [10, 8, None]
    assert "11.png" in result["warnings"][0]
    assert (tmp_path / "out" / "end-one" / "match.svg").is_file()


def test_a_blocked_photo_is_reported_and_the_rest_is_still_scored(tmp_path):
    folder, face = tmp_path / "end", _face()
    folder.mkdir()
    cv2.imwrite(str(folder / "1.png"), _photo(face))
    cv2.imwrite(str(folder / "2.png"), np.zeros((1400, 1400, 3), np.uint8))
    cv2.imwrite(str(folder / "3.png"), _photo(_shoot(face, ENTRIES[0])))
    result = score_photos(folder, tmp_path / "out")
    assert [a["score"] for a in result["arrows"]] == [None, 10]
    assert "2.png" in result["warnings"][0]


def test_a_folder_needs_an_empty_target_and_an_arrow(tmp_path):
    with pytest.raises(ValueError, match="two photos"):
        score_photos(tmp_path, tmp_path)
