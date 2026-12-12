"""Tests for pasting synthetic plates into photos and for detector labels."""

import math
import random

from PIL import Image

from _helpers import close
from anpr.data.bundle import pose_label
from anpr.data.rectify import edge_aspect
from anpr.synth.indian import PLATE_MM, find_fonts
from anpr.synth.plate_swap import apply, grown_quad, homography, swap

SLANTED = ((220.0, 239.0), (415.0, 234.0), (407.0, 300.0), (212.0, 305.0))


def test_homography_maps_points_exactly():
    target = ((3.0, 4.0), (50.0, 9.0), (44.0, 40.0), (1.0, 30.0))
    h = homography(SLANTED, target)
    for source, wanted in zip(SLANTED, target, strict=True):
        got = apply(h, source)
        assert math.dist(got, wanted) < 1e-6


def test_grown_quad_has_the_new_shape_and_covers_the_old_plate():
    unit = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    for width, height in PLATE_MM.values():
        grown = grown_quad(SLANTED, width / height)
        assert abs(edge_aspect(grown) - width / height) < 0.35
        back = homography(grown, unit)
        for corner in SLANTED:  # every old corner lies inside the new plate
            u, v = apply(back, corner)
            assert 0 <= u <= 1 and 0 <= v <= 1


def test_swap_keeps_the_scene_and_skips_plates_that_do_not_fit():
    image = Image.new("RGB", (640, 480), (90, 90, 90))
    result, corners, text, layout = swap(
        image, SLANTED, random.Random(1), find_fonts(), two_row_share=1.0
    )
    assert layout == "two_row" and text
    assert result.getpixel((5, 5)) == (90, 90, 90)  # untouched away from the plate
    centre = tuple(int(sum(c[k] for c in corners) / 4) for k in (0, 1))
    box = (centre[0] - 40, centre[1] - 20, centre[0] + 40, centre[1] + 20)
    assert len(set(result.crop(box).getdata())) > 10  # a plate with text was drawn
    at_edge = tuple((x - 215, y) for x, y in SLANTED)
    assert swap(image, at_edge, random.Random(1), find_fonts()) is None


def test_pose_label_class_box_and_corners():
    one = pose_label(SLANTED, 640, 480).split()
    two = pose_label(SLANTED, 640, 480, "two_row").split()
    assert len(one) == 17 and one[0] == "0" and two[0] == "1" and one[1:] == two[1:]
    assert close(float(one[5]), round(220 / 640, 6)) and one[7] == "2"
