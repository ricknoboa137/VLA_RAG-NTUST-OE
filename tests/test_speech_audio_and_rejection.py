"""WAV decoding and the rule that keeps unreliable transcriptions from becoming commands."""

from __future__ import annotations

import numpy as np
import pytest

from speech.audio import decode_wav, encode_wav
from speech.transcribe import rejection_reason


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
