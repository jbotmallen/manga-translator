from manga_translator.geometry import (
    associate_text_with_bubbles,
    deduplicate_bubbles,
    group_overlapping_boxes,
    intersection_area,
    manga_reading_order,
    overlap_over_smaller,
)
from manga_translator.types import Box, BubbleRegion, TextRegion


def test_overlap_over_smaller_uses_smaller_box_area():
    a = Box(0, 0, 100, 100)
    b = Box(50, 50, 100, 100)

    assert intersection_area(a, b) == 2500
    assert overlap_over_smaller(a, b) == 1.0


def test_group_overlapping_boxes_merges_transitive_overlaps():
    boxes = [
        Box(0, 0, 50, 50),
        Box(40, 0, 90, 50),
        Box(80, 0, 130, 50),
        Box(200, 0, 250, 50),
    ]

    groups = group_overlapping_boxes(boxes, overlap_threshold=0.15)

    assert overlap_over_smaller(boxes[0], boxes[1]) > 0.15
    assert overlap_over_smaller(boxes[1], boxes[2]) > 0.15
    assert overlap_over_smaller(boxes[0], boxes[2]) == 0.0
    assert groups == [[0, 1, 2], [3]]


def test_manga_reading_order_sorts_top_to_bottom_then_right_to_left():
    regions = [
        TextRegion(id="left_top", box=Box(0, 0, 50, 50), confidence=1.0),
        TextRegion(id="right_top", box=Box(100, 0, 150, 50), confidence=1.0),
        TextRegion(id="bottom", box=Box(50, 100, 100, 150), confidence=1.0),
    ]

    ordered = manga_reading_order(regions)

    assert [r.id for r in ordered] == ["right_top", "left_top", "bottom"]


def test_manga_reading_order_keeps_near_boundary_regions_in_same_row():
    regions = [
        TextRegion(id="left_top", box=Box(0, 39, 50, 89), confidence=1.0),
        TextRegion(id="right_top", box=Box(100, 40, 150, 90), confidence=1.0),
        TextRegion(id="bottom", box=Box(50, 100, 100, 150), confidence=1.0),
    ]

    ordered = manga_reading_order(regions, row_tolerance=40)

    assert [r.id for r in ordered] == ["right_top", "left_top", "bottom"]


def test_associate_text_with_containing_bubble():
    text = [
        TextRegion(id="t1", box=Box(20, 20, 40, 60), confidence=0.9),
        TextRegion(id="t2", box=Box(220, 20, 240, 60), confidence=0.9),
    ]
    bubbles = [
        BubbleRegion(id="b1", box=Box(0, 0, 100, 100), confidence=0.9),
        BubbleRegion(id="b2", box=Box(200, 0, 300, 100), confidence=0.9),
    ]

    associated_text, associated_bubbles = associate_text_with_bubbles(text, bubbles)

    assert [t.bubble_id for t in associated_text] == ["b1", "b2"]
    assert associated_bubbles[0].text_region_ids == ["t1"]
    assert associated_bubbles[1].text_region_ids == ["t2"]


def test_associate_text_with_overlapping_bubble_when_center_outside():
    text = [
        TextRegion(id="t1", box=Box(-80, 0, 60, 100), confidence=0.9),
    ]
    bubbles = [
        BubbleRegion(id="b1", box=Box(0, 0, 100, 100), confidence=0.9),
    ]

    associated_text, associated_bubbles = associate_text_with_bubbles(text, bubbles)

    assert overlap_over_smaller(bubbles[0].box, text[0].box) > 0.5
    assert associated_text[0].bubble_id == "b1"
    assert associated_bubbles[0].text_region_ids == ["t1"]


def test_deduplicate_bubbles_keeps_highest_confidence_overlap():
    bubbles = [
        BubbleRegion(id="b1", box=Box(0, 0, 100, 100), confidence=0.60),
        BubbleRegion(id="b2", box=Box(5, 5, 95, 95), confidence=0.95),
        BubbleRegion(id="b3", box=Box(200, 0, 260, 60), confidence=0.80),
    ]

    deduped = deduplicate_bubbles(bubbles, overlap_threshold=0.40)

    assert [bubble.id for bubble in deduped] == ["b2", "b3"]
