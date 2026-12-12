"""Two speakers can have exactly the same time interval."""

import unittest

from pyannote.core import Annotation, Segment

from openbench.dataset.dataset_diarization import DiarizationDataset
from openbench.pipeline_prediction import DiarizationAnnotation


class TestCoincidentSpeakers(unittest.TestCase):
    def test_reference_order_independent(self):
        for labels in (["A", "B"], ["B", "A"]):
            with self.subTest(labels=labels):
                row = {"timestamps_start": [0.04, 0.04], "timestamps_end": [3.6, 3.6], "speakers": labels}
                annotation, _ = DiarizationDataset.prepare_sample(None, row)
                self.assertCountEqual(annotation.labels(), ["A", "B"])
                self.assertAlmostEqual(annotation.label_duration("A"), 3.56)
                self.assertAlmostEqual(annotation.label_duration("B"), 3.56)

    def test_conversion_keeps_tracks(self):
        source = Annotation(uri="demo")
        interval = Segment(2, 4)
        source[interval, "left"] = "A"
        source[interval, "right"] = "B"
        result = DiarizationAnnotation.from_pyannote_annotation(source)
        self.assertEqual(result.uri, source.uri)
        self.assertCountEqual(list(result.itertracks(yield_label=True)), list(source.itertracks(yield_label=True)))

    def test_gap_filling_can_create_equal_intervals(self):
        source = DiarizationAnnotation(uri="demo")
        source[Segment(0, 1)] = "A"
        source[Segment(1.05, 2)] = "A"
        source[Segment(0, 2)] = "B"
        result = source.fill_small_gaps(0.1)
        self.assertCountEqual(result.labels(), ["A", "B"])
        self.assertEqual(result.label_duration("A"), 2)
        self.assertEqual(result.label_duration("B"), 2)

    def test_ordinary_partial_overlap(self):
        row = {"timestamps_start": [0, 1], "timestamps_end": [2, 3], "speakers": ["A", "B"]}
        annotation, _ = DiarizationDataset.prepare_sample(None, row)
        self.assertCountEqual(annotation.labels(), ["A", "B"])
        self.assertAlmostEqual(annotation.get_overlap().duration(), 1)
