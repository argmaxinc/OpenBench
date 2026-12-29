from pathlib import Path
from typing import Callable

from argmaxtools.utils import get_logger
from pyannote.core import Segment
from pydantic import Field

from ...dataset import DiarizationSample
from ...engine import TrelisApi, TrelisApiResponse
from ...pipeline_prediction import DiarizationAnnotation
from ..base import Pipeline, PipelineType, register_pipeline
from .common import DiarizationOutput, DiarizationPipelineConfig


__all__ = ["TrelisDiarizationPipeline", "TrelisDiarizationPipelineConfig"]

TEMP_AUDIO_DIR = Path("audio_temp")

logger = get_logger(__name__)


class TrelisDiarizationPipelineConfig(DiarizationPipelineConfig):
    model: str = Field(
        default="multispeaker",
        description="The Trelis transcription model to use",
    )


@register_pipeline
class TrelisDiarizationPipeline(Pipeline):
    """Diarization from the speaker segments of the Trelis multi-speaker transcription API.

    The API takes no speaker-count hint, so `use_exact_num_speakers` and the speaker bounds are not used.
    """

    _config_class = TrelisDiarizationPipelineConfig
    pipeline_type = PipelineType.DIARIZATION

    def build_pipeline(self) -> Callable[[Path], TrelisApiResponse]:
        api = TrelisApi(model=self.config.model)

        def transcribe(audio_path: Path) -> TrelisApiResponse:
            response = api.transcribe(audio_path=audio_path)
            # Remove temporary audio path
            audio_path.unlink(missing_ok=True)
            return response

        return transcribe

    def parse_input(self, input_sample: DiarizationSample) -> Path:
        return input_sample.save_audio(output_dir=TEMP_AUDIO_DIR)

    def parse_output(self, output: TrelisApiResponse) -> DiarizationOutput:
        annotation = DiarizationAnnotation()
        for index, segment in enumerate(output.segments):
            # Overlapping speakers can share identical bounds, so each segment gets its own track.
            annotation[Segment(segment.start, segment.end), index] = f"SPEAKER_{segment.speaker}"

        return DiarizationOutput(prediction=annotation)
