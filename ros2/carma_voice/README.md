# carma_voice: the speech node for ROS 2

Offline speech-to-text for operator utterances, as an `ament_python` package
(ROS 2 Jazzy; Python 3.12). One WAV clip per utterance arrives on MQTT, the node
transcribes it with `speech/` (faster-whisper, offline), and publishes the text and
its intent.

| Direction | Topic | Content |
|---|---|---|
| in (MQTT) | `<prefix>/operator/audio` | one 16-bit PCM WAV clip (what `scripts/listen.py`'s capture loops produce; a sender such as a headset can use the same topic) |
| out (MQTT) | `<prefix>/operator/utterance` | JSON, below |
| out (ROS 2) | `/carma/operator/utterance` | the same JSON as `std_msgs/String` |

```json
{"stamp": 1798544900.1, "operator_id": "operator-0", "text": "stop", "intent": "stop",
 "rejected": null, "language": "en", "language_probability": 0.97, "audio_s": 1.2,
 "stt_latency_s": 0.41, "avg_logprob": -0.21, "no_speech_prob": 0.02}
```

A rejected clip keeps its `text` and a `rejected` reason, and its `intent` is `none`.
`stt_latency_s` is measured from the clip's arrival, never estimated.

## Run

The node imports the repository's `speech/` package and needs an MQTT broker.

```bash
pip install -r speech/requirements.txt paho-mqtt==2.1.0
huggingface-cli download Systran/faster-whisper-base --local-dir assets/faster-whisper-base
export PYTHONPATH=$PWD:$PYTHONPATH
colcon build --base-paths ros2 --packages-select carma_voice
source install/setup.bash
ros2 launch carma_voice voice.launch.py mqtt_host:=localhost languages:=en,es
```

Parameters (`config/voice.yaml`): `model_path`, `languages`, `language` (`auto`
picks per clip among `languages`), `compute_type`, `cpu_threads`, `max_clip_s`,
`min_avg_logprob`, `max_no_speech_prob`, `operator_id`, `mqtt_host`, `mqtt_port`,
`mqtt_prefix`. Change the topic prefix if `carma` collides with yours.
