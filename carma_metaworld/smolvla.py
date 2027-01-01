"""K action chunks from a trained SmolVLA for one Meta-World observation.

Needs the training environment and a GPU. The policy and its processors are
built by LeRobot's own ``lerobot-eval`` entry point with the protocol's
arguments (as ``training/metaworld/evaluate.py`` passes them), captured just
before it would start evaluating, so they are constructed exactly as in the
protocol evaluation. :class:`SmolVLASampler` then feeds one observation through
the same steps the evaluation loop uses, repeated K times along the batch, with
K noise draws taken from the caller's NumPy generator, and returns the K
unnormalised chunks.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from carma_metaworld.study import REPO, protocol_module


class _Captured(Exception):
    """Raised by the stand-in evaluation loop once LeRobot has built everything."""


def load_policy(
    checkpoint: Path, rename_map: dict[str, str], task: str, device: str = "cuda"
) -> dict[str, Any]:
    """Build the policy and processors as ``lerobot-eval`` does for ``checkpoint``.

    Returns a dict with ``policy``, ``preprocessor``, ``postprocessor``,
    ``env_preprocessor`` and ``env_postprocessor``. The environments
    ``lerobot-eval`` also builds are closed; the study makes its own.
    """
    protocol = protocol_module()
    protocol.set_offline_env()
    ev = protocol.load_protocol()["eval"]
    from lerobot.scripts import lerobot_eval

    captured: dict[str, Any] = {}

    def capture(envs: Any, policy: Any, **parts: Any) -> dict[str, Any]:
        captured.update(policy=policy, envs=envs, **parts)
        raise _Captured

    original_loop = lerobot_eval.eval_policy_all
    original_argv = sys.argv
    lerobot_eval.eval_policy_all = capture
    path = checkpoint.resolve()
    rel = (
        path.relative_to(REPO.resolve()).as_posix()
        if path.is_relative_to(REPO.resolve())
        else path.as_posix()
    )
    sys.argv = [
        "lerobot-eval",
        f"--policy.path={rel}",
        f"--env.type={ev['env_type']}",
        f"--env.task={task}",
        "--eval.n_episodes=1",
        "--eval.batch_size=1",
        "--eval.use_async_envs=false",
        f"--seed={ev['seed']}",
        f"--policy.device={device}",
        "--output_dir=runs/carma/_lerobot_eval_setup",
        f"--rename_map={json.dumps(rename_map)}",
    ]
    try:
        lerobot_eval.main()
    except _Captured:
        pass
    finally:
        lerobot_eval.eval_policy_all = original_loop
        sys.argv = original_argv
    if "policy" not in captured:
        msg = "lerobot-eval did not reach its evaluation loop"
        raise RuntimeError(msg)
    for suite in captured.pop("envs").values():
        for vec in suite.values():
            vec.close()
    return {
        key: captured[key]
        for key in (
            "policy",
            "preprocessor",
            "postprocessor",
            "env_preprocessor",
            "env_postprocessor",
        )
    }


class SmolVLASampler:
    """``sampler(obs, k, rng) -> (k, T, 4)`` for :class:`carma_metaworld.policy.ChunkPolicy`.

    Args:
        parts: What :func:`load_policy` returned.
        task_text: The instruction the evaluation gives this task.
    """

    def __init__(self, parts: dict[str, Any], task_text: str) -> None:
        self._p = parts
        self._task = task_text
        cfg = parts["policy"].config
        self._chunk = int(cfg.chunk_size)
        self._pad = int(cfg.max_action_dim)

    def __call__(self, obs: Any, k: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
        """Draw ``k`` chunks for ``obs.env_obs`` (``pixels`` HWC RGB uint8, ``agent_pos``)."""
        import torch
        from lerobot.envs.utils import preprocess_observation
        from lerobot.utils.constants import ACTION

        env_obs = obs.env_obs
        batch = preprocess_observation(
            {
                "pixels": np.asarray(env_obs["pixels"])[None],
                "agent_pos": np.asarray(env_obs["agent_pos"], dtype=np.float32)[None],
            }
        )
        batch["task"] = [self._task]
        batch = self._p["env_preprocessor"](batch)
        batch = self._p["preprocessor"](batch)
        batch = {key: _repeat(value, k) for key, value in batch.items()}
        policy = self._p["policy"]
        dtype = next(policy.parameters()).dtype
        device = next(policy.parameters()).device
        noise = torch.from_numpy(
            rng.standard_normal((k, self._chunk, self._pad)).astype(np.float32)
        ).to(device=device, dtype=dtype)
        with torch.inference_mode():
            chunks = policy.predict_action_chunk(batch, noise=noise)
            n, t, d = chunks.shape
            flat = self._p["postprocessor"](chunks.reshape(n * t, d).float())
            flat = self._p["env_postprocessor"]({ACTION: flat})[ACTION]
        return np.asarray(flat.reshape(n, t, d).float().cpu().numpy(), dtype=np.float64)


def _repeat(value: Any, k: int) -> Any:
    """Repeat a batch-of-one entry ``k`` times along the batch dimension."""
    import torch

    if isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape[0] == 1:
        return value.repeat(k, *([1] * (value.dim() - 1)))
    if isinstance(value, list) and len(value) == 1:
        return value * k
    return value
