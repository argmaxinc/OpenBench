from pathlib import Path
from typing import Callable

from argmaxtools.utils import get_logger
from pydantic import Field

from ...dataset import OrchestrationSample
from ...engine import TrelisApi, TrelisApiResponse
from ...pipeline import Pipeline, register_pipeline
from ...pipeline_prediction import Transcript
from ...types import PipelineType
from .common import OrchestrationConfig, OrchestrationOutput


logger = get_logger(__name__)

TEMP_AUDIO_DIR = Path("temp_audio_dir")


class TrelisOrchestrationPipelineConfig(OrchestrationConfig):
    model: str = Field(
        default="multispeaker",
        description="The Trelis transcription model to use",
    )
    include_fillers: bool = Field(
        default=True,
        description="Keep verbal fillers and repetitions (verbatim). False omits them.",
    )


@register_pipeline
class TrelisOrchestrationPipeline(Pipeline):
    _config_class = TrelisOrchestrationPipelineConfig
    pipeline_type = PipelineType.ORCHESTRATION

    def build_pipeline(self) -> Callable[[Path], TrelisApiResponse]:
        api = TrelisApi(model=self.config.model, include_fillers=self.config.include_fillers)

        def orchestrate(audio_path: Path) -> TrelisApiResponse:
            response = api.transcribe(audio_path=audio_path, language=self.current_language)
            # Remove temporary audio path
            audio_path.unlink(missing_ok=True)
            return response

        return orchestrate

    def parse_input(self, input_sample: OrchestrationSample) -> Path:
        """Override to extract language from sample before processing."""
        self.current_language = None
        if self.config.force_language:
            self.current_language = input_sample.language

        return input_sample.save_audio(TEMP_AUDIO_DIR)

    def parse_output(self, output: TrelisApiResponse) -> OrchestrationOutput:
        return OrchestrationOutput(
            prediction=Transcript.from_words_info(
                words=output.words,
                speaker=output.speakers,
                start=output.start,
                end=output.end,
            ),
            diarization_output=None,
            transcription_output=None,
        )
