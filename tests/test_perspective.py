import cv2
import numpy as np

from src import perspective


def test_a_shaft_across_the_red_zone_does_not_bend_a_straight_target(monkeypatch):
    monkeypatch.setattr(perspective, "_plot_grid", lambda *args: None)
    image = np.full((1000, 1000, 3), 230, np.uint8)
    for radius, bgr in ((360, (40, 40, 40)), (270, (190, 110, 20)), (180, (40, 30, 200)), (90, (20, 220, 240))):
        cv2.circle(image, (500, 500), radius, bgr, -1)
    cv2.line(image, (0, 470), (690, 560), (20, 20, 20), 24)          # a shaft that cuts the red zone in two
    cv2.circle(image, (930, 70), 40, (40, 30, 200), -1)              # a red logo beside the target
    _, _, target = perspective.correct_perspective(image)
    assert abs(target["cx"] - 500) < 5 and abs(target["cy"] - 500) < 5
    assert abs(target["radius"] - 450) < 7
