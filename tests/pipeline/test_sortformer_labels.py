import pytest
from pyannote.core import Segment

from openbench.pipeline.diarization.nemo.sortformer_pipeline import _annotation_from_sortformer_labels


@pytest.mark.parametrize("speakers", [("speaker_1", "speaker_2"), ("speaker_2", "speaker_1")])
def test_sortformer_keeps_distinct_speakers_on_identical_intervals(speakers):
    labels = [f"193.440 193.600 {speaker}" for speaker in speakers]
    labels.append("192.720 195.840 speaker_3")

    annotation = _annotation_from_sortformer_labels(labels)

    assert annotation.uri == ""
    assert {(segment, label) for segment, _, label in annotation.itertracks(yield_label=True)} == {
        (Segment(193.44, 193.6), "speaker_1"),
        (Segment(193.44, 193.6), "speaker_2"),
        (Segment(192.72, 195.84), "speaker_3"),
    }


def test_sortformer_coalesces_exact_duplicate_rows():
    annotation = _annotation_from_sortformer_labels([" 0  1 speaker_0 ", "0 1 speaker_0", "1 2 speaker_0"])

    assert len(annotation.speakers) == 2
    assert annotation.label_duration("speaker_0") == 2


def test_sortformer_keeps_an_empty_prediction_empty():
    annotation = _annotation_from_sortformer_labels([])

    assert annotation.num_speakers == 0


def test_sortformer_rejects_malformed_rows():
    with pytest.raises(ValueError):
        _annotation_from_sortformer_labels(["0 1"])
