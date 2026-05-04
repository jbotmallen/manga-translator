from __future__ import annotations

from .types import Box, BubbleRegion, TextRegion


def intersection_area(a: Box, b: Box) -> int:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)

    if x1 >= x2 or y1 >= y2:
        return 0
    return (x2 - x1) * (y2 - y1)


def overlap_over_smaller(a: Box, b: Box) -> float:
    smaller_area = min(a.area, b.area)
    if smaller_area <= 0:
        return 0.0
    return intersection_area(a, b) / smaller_area


def contains_center(container: Box, item: Box) -> bool:
    cx, cy = item.center
    return container.x1 <= cx <= container.x2 and container.y1 <= cy <= container.y2


def group_overlapping_boxes(
    boxes: list[Box],
    overlap_threshold: float = 0.15,
) -> list[list[int]]:
    visited = [False] * len(boxes)
    groups: list[list[int]] = []

    for start in range(len(boxes)):
        if visited[start]:
            continue

        group = [start]
        visited[start] = True
        index = 0

        while index < len(group):
            current = group[index]
            for candidate, box in enumerate(boxes):
                if visited[candidate]:
                    continue
                if overlap_over_smaller(boxes[current], box) > overlap_threshold:
                    visited[candidate] = True
                    group.append(candidate)
            index += 1

        groups.append(group)

    return groups


def deduplicate_bubbles(
    bubbles: list[BubbleRegion],
    overlap_threshold: float = 0.40,
) -> list[BubbleRegion]:
    kept: list[BubbleRegion] = []

    for bubble in sorted(bubbles, key=lambda item: item.confidence, reverse=True):
        if any(overlap_over_smaller(bubble.box, kept_bubble.box) > overlap_threshold for kept_bubble in kept):
            continue
        kept.append(bubble)

    order_by_original_id = {bubble.id: index for index, bubble in enumerate(bubbles)}
    return sorted(kept, key=lambda bubble: order_by_original_id[bubble.id])


def manga_reading_order(
    regions: list[TextRegion],
    row_tolerance: int = 40,
) -> list[TextRegion]:
    rows: list[list[TextRegion]] = []
    row_anchors: list[int] = []

    for region in sorted(regions, key=lambda item: item.box.y1):
        for row_index, anchor in enumerate(row_anchors):
            if abs(region.box.y1 - anchor) <= row_tolerance:
                rows[row_index].append(region)
                break
        else:
            rows.append([region])
            row_anchors.append(region.box.y1)

    ordered: list[TextRegion] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda region: -region.box.x1))
    return ordered


def associate_text_with_bubbles(
    text_regions: list[TextRegion],
    bubbles: list[BubbleRegion],
) -> tuple[list[TextRegion], list[BubbleRegion]]:
    associated_bubbles = [
        BubbleRegion(
            id=bubble.id,
            box=bubble.box,
            confidence=bubble.confidence,
            text_region_ids=[],
        )
        for bubble in bubbles
    ]
    bubbles_by_id = {bubble.id: bubble for bubble in associated_bubbles}
    associated_text: list[TextRegion] = []

    for text_region in text_regions:
        candidate_bubbles = [
            bubble
            for bubble in associated_bubbles
            if contains_center(bubble.box, text_region.box)
            or overlap_over_smaller(bubble.box, text_region.box) > 0.5
        ]
        chosen = max(
            candidate_bubbles,
            key=lambda bubble: overlap_over_smaller(bubble.box, text_region.box),
            default=None,
        )
        bubble_id = chosen.id if chosen else None

        associated_text.append(
            TextRegion(
                id=text_region.id,
                box=text_region.box,
                confidence=text_region.confidence,
                source_text=text_region.source_text,
                translated_text=text_region.translated_text,
                bubble_id=bubble_id,
                metadata=dict(text_region.metadata),
            )
        )

        if bubble_id is not None:
            bubbles_by_id[bubble_id].text_region_ids.append(text_region.id)

    return associated_text, associated_bubbles
