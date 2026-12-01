import os
import time
from pathlib import Path

import requests
from argmaxtools.utils import get_logger
from pydantic import Field

from ...dataset import TranscriptionSample
from ...pipeline_prediction import Transcript
from ..base import Pipeline, PipelineType, register_pipeline
from .common import TranscriptionConfig, TranscriptionOutput


logger = get_logger(__name__)

TEMP_AUDIO_DIR = Path("./temp_audio")
YOOB_API_URL = "https://tts-api.yoob.com/v1/audio/transcriptions"
RETRY_STATUS_CODES = (408, 429, 500, 502, 503, 504)


class YoobEngine:
    def __init__(
        self,
        model_id: str,
        api_url: str = YOOB_API_URL,
        hint_language: bool = False,
        timeout: float = 600.0,
        max_retries: int = 5,
    ) -> None:
        if "YOOB_API_KEY" not in os.environ:
            raise ValueError("`YOOB_API_KEY` is not set. Please set it in the environment variables.")

        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {os.environ['YOOB_API_KEY']}"
        self.model_id = model_id
        self.api_url = api_url
        self.hint_language = hint_language
        self.timeout = timeout
        self.max_retries = max_retries

    def __call__(self, inputs: TranscriptionSample) -> str:
        audio_file = inputs.save_audio(TEMP_AUDIO_DIR)
        data = {"model": self.model_id, "response_format": "json"}
        if self.hint_language and inputs.language is not None:
            data["language"] = inputs.language

        for attempt in range(self.max_retries + 1):
            with open(audio_file, "rb") as f:
                response = self.session.post(
                    self.api_url,
                    files={"file": (Path(audio_file).name, f)},
                    data=data,
                    timeout=self.timeout,
                )
            if response.status_code not in RETRY_STATUS_CODES or attempt == self.max_retries:
                break
            logger.warning(f"Yoob API returned {response.status_code}, retrying ({attempt + 1}/{self.max_retries})")
            time.sleep(min(2**attempt, 30))
        response.raise_for_status()

        return response.json().get("text", "")


class YoobTranscriptionConfig(TranscriptionConfig):
    model_id: str = Field(
        default="yoob-asr-pro-v1",
        description="The ID of the Yoob model to use (`yoob-asr-pro-v1` or `yoob-asr-turbo-v1`)",
    )
    api_url: str = Field(
        default=YOOB_API_URL,
        description="The Yoob transcription endpoint",
    )


@register_pipeline
class YoobTranscriptionPipeline(Pipeline):
    _config_class = YoobTranscriptionConfig
    pipeline_type = PipelineType.TRANSCRIPTION

    def build_pipeline(self) -> YoobEngine:
        return YoobEngine(
            model_id=self.config.model_id,
            api_url=self.config.api_url,
            hint_language=self.config.force_language,
        )

    def parse_input(self, input_sample: TranscriptionSample) -> TranscriptionSample:
        return input_sample

    def parse_output(self, output: str) -> TranscriptionOutput:
        return TranscriptionOutput(prediction=Transcript.from_words_info(words=output.split()))
