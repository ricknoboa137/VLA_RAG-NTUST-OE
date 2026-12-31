# Operator speech

A person talks to a robot: commands ("stop"), answers to its questions ("yes"),
and advice worth remembering ("wet patch at 8 metres, stop at 6 metres"). This
folder is the speech front end from the CARMA project, offline, with no robot, no
broker and no ROS, so you can use it as it is or adapt it to your side.

```
microphone -> one WAV clip per utterance -> Transcriber (faster-whisper, CPU, offline)
           -> rejection check -> parse_utterance -> (text, intent, language, latency)
```

| Piece | File | What it does |
|---|---|---|
| Capture | `scripts/listen.py` | Push-to-talk (default) or a level detector cuts one utterance; `--wav` transcribes a file |
| Decode | `speech/audio.py` | 16-bit PCM WAV to mono 16 kHz float32, and back |
| Transcribe | `speech/transcribe.py` | faster-whisper loaded from disk only; language chosen among the operator's languages; unreliable results rejected |
| Meaning | `speech/intents.py` | A small English/Spanish keyword grammar: stop, go, turn left/right, yes, no, correction, none |

## Setup

```
pip install -r speech/requirements.txt
huggingface-cli download Systran/faster-whisper-base --local-dir assets/faster-whisper-base
python scripts/listen.py --list-devices
python scripts/listen.py --device <index> --mode ptt
```

`Systran/faster-whisper-base` is MIT-licensed (CTranslate2 conversion of Whisper).
It is fetched once; after that nothing touches the network. `faster-whisper-small`
is more accurate and slower. The tests need only numpy and pytest.

## Two safeguards, from a live microphone

- **Language is chosen among the operator's languages only** (`languages`, default
  `en,es`). Free detection misread short clips as Russian, Japanese or Italian and
  transcribed nonsense in that language.
- **Unreliable transcriptions are rejected**: nothing left after voice-activity
  filtering, mean log-probability below -1.0, or no-speech probability above 0.6.
  A rejected clip keeps its text and a `rejected` reason for analysis, but its
  intent is always `none`, so background talk and hallucinations never become
  commands.

## From words to intent

`parse_utterance` is deliberately not a language model: it must be predictable and
every case testable by hand (`tests/test_speech_intents.py`).

| Intent | Examples |
|---|---|
| `stop` | stop, halt, alto, detente, para (short utterances only) |
| `turn_left` / `turn_right` | turn left, left, gira a la derecha |
| `go` | go forward, continue, sigue adelante |
| `yes` / `no` | yes, si, that's right, no, negativo |
| `correction` | any longer utterance: advice, free text |
| `none` | nothing recognisable |

Commands are at most four words, so advice that mentions a direction is never read
as a steering command. Stop always wins.

## Adapting it

- **Send it somewhere:** replace `handle()` in `scripts/listen.py`; the result is a
  `Heard` (`text`, `intent`, `language`, `rejected`, `audio_s`, `latency_s`).
- **Another language or grammar:** edit the word sets at the top of
  `speech/intents.py` and add the code to `languages`.
- **A different recogniser:** keep `rejection_reason` and `parse_utterance`; only
  `Transcriber` is tied to faster-whisper.
- **Asking, not only listening:** to let a robot put a question and wait for the
  answer, publish the question to the operator, discard anything said before it,
  and take the next usable utterance of any intent, timing the wait. The time
  from question to answer is the measurement; see `docs/carma-overview.md`.

## As a ROS 2 node

`ros2/carma_voice/` wraps the same `Transcriber` as an `ament_python` package: it listens for WAV clips on `<prefix>/operator/audio` (MQTT) and publishes the result as JSON on `<prefix>/operator/utterance` and `/carma/operator/utterance`. Build and run steps and the message format are in `ros2/carma_voice/README.md`.

## Safety

Recognition takes a noticeable fraction of a second and can mishear. It is **not**
an emergency stop. A robot needs a physical or radio e-stop that does not depend
on this pipeline.

On a laptop, use a headset or push-to-talk when the robot's questions are spoken
aloud; otherwise the microphone hears the question and sends it back as the answer.
