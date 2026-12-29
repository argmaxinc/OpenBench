import os
import time
from pathlib import Path

import requests
from argmaxtools.utils import get_logger
from pydantic import BaseModel, model_validator


logger = get_logger(__name__)

TRELIS_API_URL = "https://api.trelis.com"


class TrelisApiSegment(BaseModel):
    """A stretch of speech by one speaker."""

    start: float
    end: float
    speaker: str


class TrelisApiResponse(BaseModel):
    """Response from the Trelis multi-speaker transcription API."""

    words: list[str]
    speakers: list[str]
    start: list[float]
    end: list[float]
    segments: list[TrelisApiSegment]

    @property
    def transcript(self) -> str:
        return " ".join(self.words)

    @model_validator(mode="after")
    def validate_lengths(self) -> "TrelisApiResponse":
        if (
            len(self.words) != len(self.speakers)
            or len(self.words) != len(self.start)
            or len(self.words) != len(self.end)
        ):
            raise ValueError("All lists must be of the same length")
        return self


class TrelisApi:
    """Trelis Speech API wrapper for speaker-attributed transcription.

    The multi-speaker model runs as an asynchronous batch job on whole recordings of up to four hours:
    the audio is uploaded to a presigned URL, a job is created, and the job is polled until it completes.
    """

    def __init__(
        self,
        model: str = "multispeaker",
        include_fillers: bool = True,
        timeout: float = 300,
        poll_interval: float = 5,
        job_timeout: float = 4 * 3600,
    ):
        self.model = model
        self.include_fillers = include_fillers
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.job_timeout = job_timeout
        self.base_url = (os.getenv("TRELIS_API_URL") or TRELIS_API_URL).rstrip("/")

        api_key = os.getenv("TRELIS_API_KEY")
        if not api_key:
            raise ValueError("`TRELIS_API_KEY` is not set")
        self.headers = {"Authorization": f"Bearer {api_key}"}

    def _request(self, method: str, url: str, authenticated: bool = True, **kwargs) -> requests.Response:
        headers = {**(self.headers if authenticated else {}), **kwargs.pop("headers", {})}
        response = requests.request(
            method, url, headers=headers, timeout=kwargs.pop("timeout", self.timeout), **kwargs
        )
        if not response.ok:
            raise RuntimeError(
                f"Trelis API {method} {url.split('?')[0]} returned {response.status_code}: {response.text[:300]}"
            )
        return response

    def transcribe(self, audio_path: Path | str, language: str | None = None) -> TrelisApiResponse:
        """Transcribe an audio file with speaker tags and word timestamps.

        Args:
            audio_path: Path to the audio file (WAV, FLAC, MP3 or Opus)
            language: ISO-639-1 language hint (e.g. 'en'); auto-detected when None

        Returns:
            TrelisApiResponse with words, speakers, word timestamps and speaker segments
        """
        audio_path = Path(audio_path)
        audio_data = audio_path.read_bytes()

        # The presigned PUT goes straight to object storage, so it does not carry the API key.
        upload = self._request(
            "POST",
            f"{self.base_url}/v1/uploads",
            json={"filename": audio_path.name, "size_bytes": len(audio_data)},
        ).json()
        self._request(
            upload.get("method", "PUT"),
            upload["upload_url"],
            authenticated=False,
            headers=upload["headers"],
            data=audio_data,
            timeout=900,
        )

        job = self._request(
            "POST",
            f"{self.base_url}/v1/audio/transcriptions",
            data={
                "model": self.model,
                "language": language or "auto",
                "include_fillers": "true" if self.include_fillers else "false",
                "upload_id": upload["upload_id"],
            },
        ).json()
        logger.debug(f"Trelis job {job['job_id']} created for {audio_path.name}")

        deadline = time.monotonic() + self.job_timeout
        while job["status"] in ("queued", "running"):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Trelis job {job['job_id']} did not finish within {self.job_timeout:.0f} s")
            time.sleep(self.poll_interval)
            job = self._request("GET", f"{self.base_url}/v1/jobs/{job['job_id']}").json()
        if job["status"] != "completed":
            raise RuntimeError(f"Trelis job {job['job_id']} ended with status {job['status']!r}: {job.get('error')}")

        artifact = next(a for a in job["artifacts"] if a["name"] == "transcript.json")
        transcript = self._request("GET", artifact["api_url"]).json()

        words = sorted(transcript["words"], key=lambda w: w["start_s"])
        return TrelisApiResponse(
            words=[w["word"] for w in words],
            speakers=[str(w["speaker"]) for w in words],
            start=[float(w["start_s"]) for w in words],
            end=[float(w["end_s"]) for w in words],
            segments=[
                TrelisApiSegment(start=float(s["start_s"]), end=float(s["end_s"]), speaker=str(s["speaker"]))
                for s in transcript["segments"]
            ],
        )
