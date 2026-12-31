"""Offline speech-to-text for operator utterances, as a ROS 2 node.

Receives one WAV clip per utterance on ``<prefix>/operator/audio`` (MQTT),
transcribes it with :class:`speech.transcribe.Transcriber` (faster-whisper on the
CPU, loaded from disk only), classifies it with ``speech.intents.parse_utterance``,
and publishes the result as JSON to ``<prefix>/operator/utterance`` (MQTT) and
``/carma/operator/utterance`` (ROS 2).

The two safeguards for a live microphone (language chosen among the operator's
languages only; unreliable transcriptions rejected) live in ``speech/``; see
``docs/speech.md``.

Transcription runs on a worker thread so a slow clip never stalls the MQTT
network thread. ``stt_latency_s`` in every result is measured from the clip's
arrival, not estimated: operator response time is a measurement.
"""

from __future__ import annotations

import json
import queue
import threading
import time

import rclpy
from carma_voice.mqtt_link import MqttLink
from rclpy.node import Node
from std_msgs.msg import String

from speech.transcribe import Transcriber


class SttNode(Node):
    """Transcribes queued utterance clips one at a time."""

    def __init__(self) -> None:
        super().__init__("carma_stt")
        self.declare_parameter("model_path", "assets/faster-whisper-base")
        self.declare_parameter(
            "languages", "en,es"
        )  # operator languages to choose among
        self.declare_parameter(
            "language", "auto"
        )  # "auto" picks from languages; else forced
        self.declare_parameter("compute_type", "int8")
        self.declare_parameter("cpu_threads", 4)
        self.declare_parameter("max_clip_s", 15.0)
        self.declare_parameter("min_avg_logprob", -1.0)
        self.declare_parameter("max_no_speech_prob", 0.6)
        self.declare_parameter("operator_id", "operator-0")
        self.declare_parameter("mqtt_host", "localhost")
        self.declare_parameter("mqtt_port", 1883)
        self.declare_parameter("mqtt_prefix", "carma")

        param = self.get_parameter
        started = time.monotonic()
        languages = tuple(
            code.strip().lower()
            for code in str(param("languages").value).split(",")
            if code.strip()
        )
        try:
            self._transcriber = Transcriber(
                str(param("model_path").value),
                languages=languages or ("en",),
                language=str(param("language").value),
                compute_type=str(param("compute_type").value),
                cpu_threads=int(param("cpu_threads").value),
                min_avg_logprob=float(param("min_avg_logprob").value),
                max_no_speech_prob=float(param("max_no_speech_prob").value),
            )
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc

        self._max_clip_s = float(param("max_clip_s").value)
        self._operator_id = param("operator_id").value
        prefix = param("mqtt_prefix").value
        self._out_topic = f"{prefix}/operator/utterance"
        self.get_logger().info(
            f"loaded {param('model_path').value} in {time.monotonic() - started:.1f} s; "
            f"language {param('language').value} among {','.join(languages)}"
        )

        self._pub = self.create_publisher(String, "/carma/operator/utterance", 10)
        self._clips: queue.Queue[tuple[bytes, float, float]] = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self._worker = threading.Thread(
            target=self._work, name="stt-worker", daemon=True
        )
        self._worker.start()

        self._mqtt = MqttLink(
            param("mqtt_host").value, param("mqtt_port").value, "carma-stt"
        )
        self._mqtt.subscribe(f"{prefix}/operator/audio", self._on_clip, qos=1)

    def _on_clip(self, _topic: str, payload: bytes) -> None:
        item = (payload, time.time(), time.monotonic())
        try:
            self._clips.put_nowait(item)
        except queue.Full:
            self.get_logger().warning("speech queue full; dropping the oldest clip")
            self._clips.get_nowait()
            self._clips.put_nowait(item)

    def _work(self) -> None:
        while not self._stop.is_set():
            try:
                payload, stamp, received = self._clips.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._transcribe(payload, stamp, received)
            except ValueError as exc:
                self.get_logger().warning(f"ignoring clip: {exc}")

    def _transcribe(self, payload: bytes, stamp: float, received: float) -> None:
        heard = self._transcriber.transcribe_wav(payload)
        if heard.audio_s > self._max_clip_s:
            msg = f"clip is {heard.audio_s:.1f} s, longer than max_clip_s={self._max_clip_s}"
            raise ValueError(msg)
        latency_s = time.monotonic() - received

        def rounded(value: float | None) -> float | None:
            return None if value is None else round(value, 3)

        result = {
            "stamp": stamp,
            "operator_id": self._operator_id,
            "text": heard.text,
            "intent": heard.intent.value,
            "rejected": heard.rejected,
            "language": heard.language,
            "language_probability": round(heard.language_probability, 3),
            "audio_s": round(heard.audio_s, 3),
            "stt_latency_s": round(latency_s, 3),
            "avg_logprob": rounded(heard.avg_logprob),
            "no_speech_prob": rounded(heard.no_speech_prob),
        }
        payload_json = json.dumps(result, ensure_ascii=False, sort_keys=True)
        self._pub.publish(String(data=payload_json))
        self._mqtt.publish(self._out_topic, payload_json, qos=1)
        verdict = (
            f"rejected ({heard.rejected})" if heard.rejected else heard.intent.value
        )
        self.get_logger().info(
            f"[{heard.language} {heard.language_probability:.2f}] {verdict}: {heard.text!r} "
            f"({heard.audio_s:.1f} s audio, {latency_s:.2f} s)"
        )

    def destroy_node(self) -> None:
        self._stop.set()
        self._worker.join(timeout=2.0)
        self._mqtt.close()
        super().destroy_node()


def main() -> None:
    """Entry point for ``ros2 run carma_voice stt_node``."""
    rclpy.init()
    node = SttNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
