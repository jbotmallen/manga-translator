from manga_translator import Box, BubbleRegion, PageDocument, RenderedRegion, TextRegion


def test_box_area_and_document_import():
    box = Box(10, 20, 30, 50)
    doc = PageDocument(image_path="page.png", width=100, height=200)
    bubble = BubbleRegion(id="b1", box=box, confidence=0.9)
    text = TextRegion(id="t1", box=box, confidence=0.8)
    rendered = RenderedRegion(
        text_region_id="t1",
        bubble_id="b1",
        font_size=12,
        lines=["Hello"],
        overflow=False,
        render_box=box,
    )

    assert box.width == 20
    assert box.height == 30
    assert box.area == 600
    assert doc.text_regions == []
    assert bubble.text_region_ids == []
    assert text.metadata == {}
    assert rendered.lines == ["Hello"]
