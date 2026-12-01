from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from openbench.pipeline.pipeline_registry import PipelineRegistry
from openbench.pipeline.transcription.transcription_yoob import YOOB_API_URL, YoobEngine, YoobTranscriptionPipeline


def _response(status_code, payload=None):
    response = MagicMock(status_code=status_code)
    response.json.return_value = payload or {}
    if status_code >= 400:
        response.raise_for_status.side_effect = RuntimeError(status_code)
    return response


def _sample(tmp_path, language="en"):
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF....WAVE")
    return SimpleNamespace(save_audio=lambda _: audio, language=language)


def test_aliases_registered():
    from openbench.pipeline.pipeline_aliases import register_pipeline_aliases

    if "yoob-asr-pro-v1" not in PipelineRegistry._aliases:
        register_pipeline_aliases()
    for alias in ("yoob-asr-pro-v1", "yoob-asr-turbo-v1"):
        assert PipelineRegistry.get_pipeline_class(alias) is YoobTranscriptionPipeline


def test_requires_api_key(monkeypatch):
    monkeypatch.delenv("YOOB_API_KEY", raising=False)
    with pytest.raises(ValueError):
        YoobEngine(model_id="yoob-asr-pro-v1")


def test_request_shape_and_language_hint(monkeypatch, tmp_path):
    monkeypatch.setenv("YOOB_API_KEY", "test-key")
    engine = YoobEngine(model_id="yoob-asr-pro-v1", hint_language=True)
    engine.session.post = MagicMock(return_value=_response(200, {"text": "hello world"}))
    assert engine(_sample(tmp_path, "de")) == "hello world"
    args, kwargs = engine.session.post.call_args
    assert args[0] == YOOB_API_URL
    assert kwargs["data"] == {"model": "yoob-asr-pro-v1", "response_format": "json", "language": "de"}
    assert engine.session.headers["Authorization"] == "Bearer test-key"


def test_retries_rate_limit(monkeypatch, tmp_path):
    monkeypatch.setenv("YOOB_API_KEY", "test-key")
    engine = YoobEngine(model_id="yoob-asr-turbo-v1")
    engine.session.post = MagicMock(side_effect=[_response(429), _response(200, {"text": "ok"})])
    with patch("openbench.pipeline.transcription.transcription_yoob.time.sleep"):
        assert engine(_sample(tmp_path)) == "ok"
    assert "language" not in engine.session.post.call_args.kwargs["data"]


def test_parse_output_splits_words():
    pipeline = YoobTranscriptionPipeline.__new__(YoobTranscriptionPipeline)
    out = pipeline.parse_output("one two three")
    assert out.prediction.get_words() == ["one", "two", "three"]
