# The decision layer (`carma_layer/`)

The part of CARMA that chooses, at every step, between **ACT** (emit the policy's
action), **RETRIEVE** (act with remembered operator advice as context) and **ASK**
(put a question to the operator and wait). It is the study's code with the
simulator, scoring and logging taken out, so it can sit around any policy. See
`docs/carma-overview.md` for the idea.

```python
import numpy as np
from carma_layer import build_layer

layer = build_layer(
    policy,                                   # act(obs, context, *, rng) -> (action, uncertainty)
    operator,                                 # ask(query), poll_corrections(obs)
    condition="carma",                        # or no_memory, unconditional_retrieval, ask_only, carma_no_hygiene
    cost_model={"recovery_s": 45.0, "operator_s": 20.0},   # measure these for your task
    retriever="spatial", retriever_params={"radius_m": 0.3},
)
rng = np.random.default_rng(0)
layer.reset()                                 # start of an episode
step = layer.step(obs, rng=rng)               # one decision
env.step(step.action)
# step.decision.costs: all three prices; step.asked, step.operator_latency_s, step.retrieved_ids
```

## How the choice is made (`carma_layer/arbiter/`)

One currency: **expected extra seconds**. With `u` the policy's uncertainty in
[0, 1] and `g` the retriever's estimate that memory holds something relevant here:

| | |
|---|---|
| risk | `max(u, memory_risk * g)` |
| ACT | `risk * recovery_s` |
| RETRIEVE | `retrieval_s + risk * (1 - retrieval_efficacy * g) * recovery_s` |
| ASK | `operator_s + risk * (1 - ask_efficacy) * recovery_s`, infinite once `ask_budget` is used |

The cheapest wins; ties go to ACT, then RETRIEVE, then ASK. `g` comes from a cheap
probe of the memory before paying for a full retrieval, which is what separates
this from retrieving every step. The operator term is paid in full whatever the
uncertainty: interrupting a person costs the same whether or not the robot felt
sure. Consequences you will see: a confident policy never asks (ASK is priced above
ACT at low risk), and an unsure one keeps asking until memory holds an answer that
makes RETRIEVE cheaper, or the ask budget runs out.

Parameters are `recovery_s` (seconds lost when acting wrongly), `retrieval_s`,
`operator_s` (seconds for an operator to answer, including re-orienting),
`retrieval_efficacy`, `ask_efficacy` and `memory_risk`. **The defaults come from a
navigation study and are placeholders for yours**: measure `recovery_s` (time to
recover from a failed attempt) and `operator_s` (time from question to answer).
`memory_risk` (the chance a remembered warning here still marks a real risk) is a
stated placeholder, not an estimate.

### A threshold baseline

`condition="gain_threshold"` is not one of the five: it sees what `carma` sees
(the memory probe and the uncertainty) but uses no prices. It retrieves when the
probe's best score reaches 0.5, otherwise asks when the uncertainty reaches 0.5
(within the same ask budget), otherwise acts. Comparing it with `carma` isolates
what the pricing adds over fixed thresholds on the same information.

## The pieces

| Path | What it is |
|---|---|
| `carma_layer/layer.py` | `DecisionLayer.step` and `build_layer`; the five conditions (and a threshold baseline) are arbiters on the same loop |
| `carma_layer/arbiter/` | `cost_model.py` (the table above) and `policies.py` (the arbiters) |
| `carma_layer/memory/` | Embedder (offline hashing; a sentence-transformer is optional), in-memory store, similarity and spatial retrievers, hygiene (staleness from stage, age and distance) |
| `carma_layer/operator/scripted.py` | A reproducible stand-in operator: answers after a sampled latency, optionally volunteers advice |
| `carma_layer/types/` | The dataclasses and protocols shared by all of it |

Memory and policy never import each other; only the arbiter joins them. That keeps
the baselines honest: a no-memory baseline is a different arbiter handed to the same
loop, not an `if` inside the policy.

## Adapting it to manipulation

The types come from a navigation study, so three fields need a convention on
your side:

- **`Observation.pose`** (x, y, heading) is what the spatial retriever and the
  hygiene distance term use. Put the gripper's (x, y) there, or the object's, and
  heading 0.
- **`Observation.instruction`** is what the similarity retriever matches on: the
  task name or sentence.
- **`Observation.stage`** is a crop-growth stage used by hygiene. Hold it constant
  (hygiene then reduces to age and distance), or use `condition="carma_no_hygiene"`.

`rgb` may be any image array; the layer never looks at it. For a language-conditioned
policy, turn the `context` tuple into text in its task string (for example the task,
then `". operator: "` and the advice joined by `"; "`).

The uncertainty is yours to supply and to calibrate: one option is the spread
between several sampled action chunks, scaled to [0, 1]. A badly calibrated
uncertainty makes the arbiter ask too often or never.

## Operators

`operator.ask(OperatorQuery) -> OperatorResponse(text, latency_s, refused)` must
report honest latencies: they are the measurement. `poll_corrections(obs)` returns
advice volunteered unasked. The speech front end in `speech/` and `ros2/carma_voice/`
produces the text and timing for a spoken channel; a spoken `ask` publishes the
question, discards anything said earlier, and takes the next usable utterance of
any intent (yes, no, stop, or advice), timing the wait. Silence past a timeout is a
refusal that still costs the time waited.

## Known limits

- When an ask is answered, the review step retires one stale memory entry (never the
  answer just given) without the operator confirming it, which is what the design
  intends it for.
- Memory is in-process and in-memory; there is no persistence between runs.
- `ask_budget` models an operator's finite patience (default 10 per episode); set it
  to what your operator will really tolerate.
