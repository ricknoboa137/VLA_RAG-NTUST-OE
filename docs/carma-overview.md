# CARMA in brief

CARMA (Cost-Aware Retrieval Memory Arbitration) is a layer around a
vision-language-action policy. At each decision point it chooses one of three
options instead of always doing one of them:

| Choice | What happens |
|---|---|
| **ACT** | Emit the policy's action directly |
| **RETRIEVE** | Look up past operator advice for this place or situation, then act with it as context |
| **ASK** | Put a question to the human operator and wait for the answer |

The choice is made by pricing the three options in one currency, **expected extra
seconds**, and taking the cheapest. The prices combine the policy's own uncertainty
(how wrong acting blind may be), the time retrieval costs, and the time a person
needs to answer. The thing it measures is that last one: **operator attention is a
measured resource, not a free oracle.** An answer's latency is recorded on every
question, so a system that quietly asks more often shows up in the numbers.

An operator's answer is stored as memory at the place it was given, so the robot
need not ask twice about the same spot; a hygiene step retires entries that have
gone stale.

## The interfaces

Everything replaceable is a small protocol, so a condition in an experiment is a
config file rather than a code path:

```python
action, uncertainty = policy.act(observation, context)   # context: tuple[str, ...]
decision = arbiter.decide(observation, uncertainty)       # ACT, RETRIEVE or ASK, with all three prices
memory.retrieve(observation, k) / memory.ingest(correction)
operator.ask(question) -> (text, latency_s, refused)      # blocks for the answer
operator.poll_corrections(observation)                    # advice volunteered unasked
```

The memory and the policy never import each other; only the arbiter joins them.
That is what keeps the baselines honest: a no-memory baseline is a different
arbiter handed to the same loop, not an `if` inside the policy.

## Wrapping a manipulation policy

For a Meta-World policy (ACT, SmolVLA, X-VLA) the layer needs three things:

1. **An uncertainty in [0, 1] per step.** One option is the spread between several
   sampled action chunks, scaled to [0, 1]; calibrate it on held-out episodes.
2. **A way to give the policy context.** For a language-conditioned policy, fold
   the retrieved or spoken advice into its single task string (for example the task
   text, then `". operator: "` and the advice).
3. **An operator channel.** The speech front end in this repository
   (`docs/speech.md`) is one; a scripted operator that answers from the task's
   ground truth after a sampled latency is another, for reproducible studies.

With those, the five experimental conditions are the same policy, tasks and seeds
under five arbiters: act only (the floor), retrieve always (the published
retrieval-augmented pattern), ask when uncertain (no memory), the cost-aware
arbiter, and the cost-aware arbiter with hygiene off.

## Status

CARMA is a private research project; the full system (simulation, navigation policies, headset interface, study configs) is not released and its interfaces may change. Shared here: the decision layer itself (`carma_layer/`, `docs/decision-layer.md`), the speech front end (`speech/`, `ros2/carma_voice/`) and the SO-101 kinematics. Everything in this repository runs on its own and is tested.
