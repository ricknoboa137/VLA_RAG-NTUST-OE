"""Offline speech-to-text with the safeguards a live microphone needs.

faster-whisper (MIT) running Whisper weights converted by Systran (MIT), loaded
from disk only, so nothing touches the network at run time. Two safeguards, both
learned the hard way on a live microphone, where short clips were detected as
Russian, Japanese or Italian and background talk became sentences nobody said:

* **Language is chosen among the operator's languages only.** Free detection
  over about a hundred languages misreads short clips.
* **Unreliable transcriptions are rejected** (:func:`rejection_reason`): kept
  for analysis, never turned into commands.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from speech.audio import decode_wav
from speech.intents import IntentKind, parse_utterance


def rejection_reason(
    text: str,
    avg_logprob: float | None,
    no_speech_prob: float | None,
    *,
    min_avg_logprob: float = -1.0,
    max_no_speech_prob: float = 0.6,
) -> str | None:
    """Why a transcription should not be trusted, or None when it can be.

    Args:
        text: The transcription, joined over segments.
        avg_logprob: Mean log-probability over segments; None with no segments.
        no_speech_prob: Largest no-speech probability over segments.
        min_avg_logprob: Below this the transcription is "low_confidence".
        max_no_speech_prob: Above this it is "no_speech".
    """
    if not text:
        return "no_speech"
    if avg_logprob is not None and avg_logprob < min_avg_logprob:
        return "low_confidence"
    if no_speech_prob is not None and no_speech_prob > max_no_speech_prob:
        return "no_speech"
    return None


@dataclass(frozen=True)
class Heard:
    """One transcribed utterance and how long it took to obtain."""

    text: str
    intent: IntentKind
    language: str
    rejected: str | None
    audio_s: float
    latency_s: float
    language_probability: float = 1.0
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


class Transcriber:
    """Transcribe WAV clips on the CPU.

    Args:
        model_path: Folder holding a faster-whisper model (``model.bin``).
        languages: The operator's languages; detection picks among these only.
        language: ``"auto"`` to choose per clip among ``languages``, or one code.
        compute_type: CTranslate2 compute type; ``int8`` suits a CPU.
        cpu_threads: Threads for inference.
        min_avg_logprob, max_no_speech_prob: Rejection thresholds.
    """

    def __init__(
        self,
        model_path: str | Path,
        languages: tuple[str, ...] = ("en", "es"),
        language: str = "auto",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        min_avg_logprob: float = -1.0,
        max_no_speech_prob: float = 0.6,
    ) -> None:
        from faster_whisper import WhisperModel

        path = Path(model_path)
        if not (path / "model.bin").is_file():
            msg = f"speech model not found at {path}; see docs/speech.md for how to fetch it"
            raise FileNotFoundError(msg)
        self._model = WhisperModel(
            str(path),
            device="cpu",
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            local_files_only=True,
        )
        self._languages = tuple(code.lower() for code in languages) or ("en",)
        self._forced = None if language.lower() in ("", "auto") else language.lower()
        self._min_avg_logprob = min_avg_logprob
        self._max_no_speech_prob = max_no_speech_prob

    def _pick_language(self, samples: np.ndarray) -> tuple[str, float]:
        """Most probable language among the operator's languages, with its probability."""
        if self._forced is not None:
            return self._forced, 1.0
        _, _, all_probs = self._model.detect_language(audio=samples, vad_filter=True)
        allowed = [(code, prob) for code, prob in all_probs if code in self._languages]
        if not allowed:
            return self._languages[0], 0.0
        code, prob = max(allowed, key=lambda item: item[1])
        return code, float(prob)

    def transcribe_wav(self, wav_bytes: bytes) -> Heard:
        """Transcribe one 16-bit PCM WAV clip."""
        started = time.monotonic()
        samples, audio_s = decode_wav(wav_bytes)
        language, language_prob = self._pick_language(samples)
        segments, _info = self._model.transcribe(
            samples,
            language=language,
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments).strip()
        avg = sum(s.avg_logprob for s in segments) / len(segments) if segments else None
        no_speech = max(s.no_speech_prob for s in segments) if segments else None
        rejected = rejection_reason(
            text,
            avg,
            no_speech,
            min_avg_logprob=self._min_avg_logprob,
            max_no_speech_prob=self._max_no_speech_prob,
        )
        intent = parse_utterance("" if rejected else text, language=language)
        return Heard(
            text=text,
            intent=intent.kind,
            language=language,
            rejected=rejected,
            audio_s=audio_s,
            latency_s=time.monotonic() - started,
            language_probability=language_prob,
            avg_logprob=avg,
            no_speech_prob=no_speech,
        )
