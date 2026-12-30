"""Listen on a microphone and print what was said and what it means.

The operator-speech front end, with no network and no broker: capture one
utterance (push-to-talk, or cut out by a level detector), transcribe it offline,
print the text and its intent. To feed another system, replace ``handle`` below.

    pip install -r speech/requirements.txt
    python scripts/listen.py --list-devices
    python scripts/listen.py --device 1 --mode ptt --model assets/faster-whisper-base
    python scripts/listen.py --wav clip.wav --model assets/faster-whisper-base

In a room with other voices prefer push-to-talk: the level detector cannot tell
the operator from a television.
"""

from __future__ import annotations

import argparse
import collections
import io
import sys
import threading
import wave
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from speech.transcribe import Transcriber

if TYPE_CHECKING:
    import sounddevice as sd

BLOCK_S = 0.03


def _wav(samples: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.astype("<i2").tobytes())
    return buf.getvalue()


def _level_dbfs(block: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(block.astype(np.float32) ** 2))) / 32768.0
    return 20.0 * np.log10(max(rms, 1e-6))


def handle(transcriber: Transcriber, wav_bytes: bytes) -> None:
    """Transcribe one clip and print the result. Replace to send it elsewhere."""
    heard = transcriber.transcribe_wav(wav_bytes)
    verdict = f"rejected ({heard.rejected})" if heard.rejected else heard.intent.value
    print(
        f'  heard [{heard.language}] "{heard.text}" -> {verdict} '
        f"({heard.audio_s:.1f} s audio, {heard.latency_s:.2f} s to text)",
        flush=True,
    )


def _vad_loop(
    stream: sd.InputStream, rate: int, args: argparse.Namespace, send: object
) -> None:
    block = int(rate * BLOCK_S)
    print("calibrating: stay quiet for one second…", flush=True)
    noise = [_level_dbfs(stream.read(block)[0]) for _ in range(int(1.0 / BLOCK_S))]
    threshold = (
        args.threshold
        if args.threshold is not None
        else max(np.median(noise) + 12, -50)
    )
    print(
        f"noise floor {np.median(noise):.0f} dBFS, speech threshold {threshold:.0f} dBFS",
        flush=True,
    )
    print("listening — speak a command (Ctrl+C to quit)", flush=True)

    pre_roll: collections.deque[np.ndarray] = collections.deque(
        maxlen=int(0.3 / BLOCK_S)
    )
    clip: list[np.ndarray] = []
    loud_blocks = quiet_blocks = 0
    while True:
        data = stream.read(block)[0][:, 0].copy()
        loud = _level_dbfs(data) > threshold
        if not clip:
            pre_roll.append(data)
            loud_blocks = loud_blocks + 1 if loud else 0
            if loud_blocks >= 2:
                clip = list(pre_roll)
                quiet_blocks = 0
            continue
        clip.append(data)
        quiet_blocks = 0 if loud else quiet_blocks + 1
        length_s = len(clip) * BLOCK_S
        if quiet_blocks * BLOCK_S >= args.silence_s or length_s >= args.max_clip_s:
            speech_s = length_s - quiet_blocks * BLOCK_S
            if speech_s >= args.min_speech_s:
                send(np.concatenate(clip), rate)  # type: ignore[operator]
            clip, loud_blocks = [], 0
            pre_roll.clear()


def _ptt_loop(
    stream: sd.InputStream, rate: int, args: argparse.Namespace, send: object
) -> None:
    block = int(rate * BLOCK_S)
    while True:
        input("press Enter to talk…")
        stop = threading.Event()
        chunks: list[np.ndarray] = []

        def record(stop: threading.Event, chunks: list[np.ndarray]) -> None:
            while not stop.is_set() and len(chunks) * BLOCK_S < args.max_clip_s:
                chunks.append(stream.read(block)[0][:, 0].copy())

        worker = threading.Thread(target=record, args=(stop, chunks))
        worker.start()
        input("  recording — press Enter to send")
        stop.set()
        worker.join()
        if chunks:
            send(np.concatenate(chunks), rate)  # type: ignore[operator]


def main() -> int:
    """Capture utterances and print them until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--list-devices", action="store_true", help="list microphones and exit"
    )
    parser.add_argument("--device", type=int, default=None, help="input device index")
    parser.add_argument("--mode", choices=("vad", "ptt"), default="ptt")
    parser.add_argument("--model", default="assets/faster-whisper-base")
    parser.add_argument(
        "--languages", default="en,es", help="operator languages, comma-separated"
    )
    parser.add_argument(
        "--wav", type=Path, default=None, help="transcribe this file and exit"
    )
    parser.add_argument(
        "--threshold", type=float, default=None, help="speech level in dBFS"
    )
    parser.add_argument(
        "--silence-s", type=float, default=0.8, help="silence that ends a clip"
    )
    parser.add_argument("--min-speech-s", type=float, default=0.3)
    parser.add_argument("--max-clip-s", type=float, default=10.0)
    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as sd

        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                api = sd.query_hostapis(d["hostapi"])["name"]
                print(
                    f"[{i:2}] {d['name']}  ({api}, {int(d['default_samplerate'])} Hz)"
                )
        return 0

    transcriber = Transcriber(args.model, languages=tuple(args.languages.split(",")))
    if args.wav is not None:
        handle(transcriber, args.wav.read_bytes())
        return 0

    import sounddevice as sd

    info = sd.query_devices(args.device, "input")
    rate = int(info["default_samplerate"])

    def send(samples: np.ndarray, sample_rate: int) -> None:
        handle(transcriber, _wav(samples, sample_rate))

    print(f"microphone: {info['name']} at {rate} Hz")
    try:
        with sd.InputStream(
            device=args.device, samplerate=rate, channels=1, dtype="int16"
        ) as stream:
            loop = _vad_loop if args.mode == "vad" else _ptt_loop
            loop(stream, rate, args, send)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
