"""WAV decoding and the rule that keeps unreliable transcriptions from becoming commands."""

from __future__ import annotations

import numpy as np
import pytest

from speech.audio import decode_wav, encode_wav
from speech.intents import IntentKind
from speech.transcribe import Transcriber, rejection_reason


def test_a_wav_round_trips_and_is_resampled_to_16_khz() -> None:
    tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(44_100) / 44_100)).astype(
        np.float32
    )
    samples, duration_s = decode_wav(encode_wav(tone, 44_100))
    assert duration_s == pytest.approx(1.0, abs=1e-3)
    assert samples.size == pytest.approx(16_000, abs=2)
    assert float(np.abs(samples).max()) == pytest.approx(0.5, abs=0.01)


def test_bytes_that_are_not_a_wav_raise() -> None:
    with pytest.raises(ValueError, match="not a readable WAV"):
        decode_wav(b"not audio")


@pytest.mark.parametrize(
    ("text", "avg_logprob", "no_speech", "expected"),
    [
        ("stop", -0.3, 0.1, None),
        ("", None, None, "no_speech"),
        ("hello there", -1.4, 0.1, "low_confidence"),
        ("thanks for watching", -0.4, 0.9, "no_speech"),
    ],
)
def test_rejection_reason(
    text: str, avg_logprob: float | None, no_speech: float | None, expected: str | None
) -> None:
    assert rejection_reason(text, avg_logprob, no_speech) == expected


class _Segment:
    def __init__(self, text: str, avg_logprob: float, no_speech_prob: float) -> None:
        self.text, self.avg_logprob, self.no_speech_prob = (
            text,
            avg_logprob,
            no_speech_prob,
        )


class _FakeModel:
    """Stands in for faster-whisper: no model files, same call shapes."""

    def __init__(
        self, text: str, avg_logprob: float = -0.2, no_speech_prob: float = 0.05
    ) -> None:
        self._segments = [_Segment(text, avg_logprob, no_speech_prob)] if text else []

    def detect_language(
        self, audio: np.ndarray, vad_filter: bool
    ) -> tuple[str, float, list]:
        return "ru", 0.5, [("ru", 0.5), ("en", 0.3), ("es", 0.2)]

    def transcribe(self, audio: np.ndarray, **_: object) -> tuple[list[_Segment], None]:
        return self._segments, None


def _transcriber(model: _FakeModel, language: str = "auto") -> Transcriber:
    t = Transcriber.__new__(Transcriber)
    t._model = model  # noqa: SLF001
    t._languages = ("en", "es")  # noqa: SLF001
    t._forced = None if language == "auto" else language  # noqa: SLF001
    t._min_avg_logprob, t._max_no_speech_prob = -1.0, 0.6  # noqa: SLF001
    return t


_CLIP = encode_wav(np.zeros(16_000, dtype=np.float32), 16_000)


def test_the_language_is_chosen_among_the_operators_only() -> None:
    heard = _transcriber(_FakeModel("stop")).transcribe_wav(_CLIP)
    assert (
        heard.language == "en"
    ), "Russian scored highest but is not an operator language"
    assert heard.language_probability == pytest.approx(0.3)
    assert heard.intent is IntentKind.STOP and heard.rejected is None


def test_a_forced_language_and_a_rejected_clip() -> None:
    forced = _transcriber(_FakeModel("alto"), language="es").transcribe_wav(_CLIP)
    assert forced.language == "es" and forced.language_probability == 1.0
    silent = _transcriber(_FakeModel("")).transcribe_wav(_CLIP)
    assert silent.rejected == "no_speech" and silent.intent is IntentKind.NONE
    unsure = _transcriber(_FakeModel("hello", avg_logprob=-1.5)).transcribe_wav(_CLIP)
    assert unsure.rejected == "low_confidence" and unsure.intent is IntentKind.NONE
