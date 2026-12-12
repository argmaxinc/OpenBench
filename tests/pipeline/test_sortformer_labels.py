import pytest
from pyannote.core import Segment
from pyannote.database.util import load_rttm

from openbench.pipeline.diarization.nemo.sortformer_pipeline import _annotation_from_sortformer_labels


@pytest.mark.parametrize("speakers", [("speaker_1", "speaker_2"), ("speaker_2", "speaker_1")])
def test_sortformer_keeps_distinct_speakers_on_identical_intervals(speakers, tmp_path):
    labels = [f"193.440 193.600 {speaker}" for speaker in speakers]
    labels.append("192.720 195.840 speaker_3")

    annotation = _annotation_from_sortformer_labels(labels, "vbjlx")

    assert annotation.uri == "vbjlx"
    expected = {
        (Segment(193.44, 193.6), "speaker_1"),
        (Segment(193.44, 193.6), "speaker_2"),
        (Segment(192.72, 195.84), "speaker_3"),
    }
    assert {(segment, label) for segment, _, label in annotation.itertracks(yield_label=True)} == expected

    rttm = annotation.to_annotation_file(str(tmp_path), "vbjlx")
    reloaded = load_rttm(rttm)["vbjlx"]
    assert {
        (Segment(round(segment.start, 3), round(segment.end, 3)), label)
        for segment, _, label in reloaded.itertracks(yield_label=True)
    } == expected


def test_sortformer_coalesces_exact_duplicate_rows():
    annotation = _annotation_from_sortformer_labels([" 0  1 speaker_0 ", "0 1 speaker_0", "1 2 speaker_0"], "sample")

    assert len(annotation.speakers) == 2
    assert annotation.label_duration("speaker_0") == 2


def test_sortformer_keeps_an_empty_prediction_empty():
    annotation = _annotation_from_sortformer_labels([], "sample")

    assert annotation.num_speakers == 0


@pytest.mark.parametrize("recording_id", ["meeting 01", "<NA>", "NA", "null"])
def test_sortformer_rttm_uri_is_not_split_or_treated_as_missing(recording_id, tmp_path):
    annotation = _annotation_from_sortformer_labels(["0 1 speaker_0"], recording_id)

    rttm = annotation.to_annotation_file(str(tmp_path), "prediction")
    reloaded = load_rttm(rttm)

    assert list(reloaded) == [annotation.uri]
    assert reloaded[annotation.uri].labels() == ["speaker_0"]


def test_sortformer_rejects_malformed_rows():
    with pytest.raises(ValueError):
        _annotation_from_sortformer_labels(["0 1"], "sample")
