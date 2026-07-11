from pipeline.caption import CAPTION_WORD_LIMIT, _enforce_word_limit, _needs_quality_repair, _word_count
from schemas import StyledCaptions


def test_word_count_handles_caption_punctuation():
    assert _word_count("A cable-filled desk, typing fast, and one very focused screen.") == 10


def test_quality_repair_flags_long_caption():
    captions = StyledCaptions(
        formal=" ".join(["word"] * (CAPTION_WORD_LIMIT + 1)),
        sarcastic="Short enough.",
        humorous_tech="Traffic latency is peaking at every lane.",
        humorous_non_tech="Short enough.",
    )

    assert "formal" in _needs_quality_repair(captions)


def test_quality_repair_flags_generic_ungrounded_tech_joke():
    captions = StyledCaptions(
        formal="Cars move through a city street.",
        sarcastic="Another grand parade of slow metal boxes.",
        humorous_tech="This scene runs on Java with extra garbage collection.",
        humorous_non_tech="Everyone brought a car to the slowest dance.",
    )

    assert "humorous_tech" in _needs_quality_repair(captions)


def test_quality_repair_accepts_visually_grounded_tech_joke():
    captions = StyledCaptions(
        formal="Cars move through a city street.",
        sarcastic="Another grand parade of slow metal boxes.",
        humorous_tech="Traffic latency spikes as every lane joins the same overloaded queue.",
        humorous_non_tech="Everyone brought a car to the slowest dance.",
    )

    assert _needs_quality_repair(captions) == []


def test_enforce_word_limit_truncates_long_caption():
    captions = StyledCaptions(
        formal=" ".join(f"word{i}" for i in range(CAPTION_WORD_LIMIT + 5)),
        sarcastic="Short enough.",
        humorous_tech="Traffic latency spikes as every lane joins the same overloaded queue.",
        humorous_non_tech="Short enough.",
    )

    repaired = _enforce_word_limit(captions)

    assert _word_count(repaired.formal) == CAPTION_WORD_LIMIT
    assert repaired.formal.endswith(".")
