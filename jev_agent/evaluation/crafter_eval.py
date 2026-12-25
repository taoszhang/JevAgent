"""Interactive Crafter benchmark evaluation following the BALROG protocol.

Default evaluation settings match the paper's Crafter evaluation:
- 10 fixed seeds: ``20000 .. 20009``
- Max episode steps: ``2000``
- Max input context length: ``16384`` tokens (16 text turns, 1 current RGB frame)
- Metric: Mean normalized achievement progression (unlocked / 22 achievements)
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import random
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from ..harness.crafter import ACTIONS, CrafterBalrogEnv, CrafterPolicyContext, fit_crafter_request
from ..inference.modeling_jev import load_decision_model
from ..inference.server import BatchingDecisionEngine


def _encode_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_selected_action(decision_output: dict[str, Any], action_list: list[str]) -> str:
    if "choice_index" in decision_output:
        idx = int(decision_output["choice_index"])
        if not 0 <= idx < len(action_list):
            raise ValueError(f"choice_index {idx} out of range for {len(action_list)} actions.")
        return action_list[idx]
    choice = decision_output.get("choice")
    if isinstance(choice, str):
        if choice in action_list:
            return choice
        if choice.startswith("option_"):
            idx = int(choice.split("_", 1)[1])
            return action_list[idx]
    raise ValueError(f"Cannot resolve Crafter action from decision output: {decision_output}")


def run_crafter_episode(
    *,
    seed: int,
    decide_fn: Callable[[dict[str, Any]], dict[str, Any]],
    processor: Any = None,
    codes: list[str] | None = None,
    max_steps: int = 2000,
    max_input_tokens: int = 16384,
    output_dir: Path | None = None,
    save_gif: bool = False,
) -> dict[str, Any]:
    """Run one deterministic Crafter episode and return detailed progress statistics."""
    random.seed(seed)
    np.random.seed(seed)

    env = CrafterBalrogEnv(seed=seed, max_episode_steps=max_steps)
    ctx = CrafterPolicyContext(task="default", actions=ACTIONS)
    started_at = time.time()

    frames: list[np.ndarray] = []
    trajectory_records: list[dict[str, Any]] = []
    action_counts: Counter[str] = Counter()
    total_reward = 0.0
    total_input_tokens = 0
    history_trimmed_steps = 0
    prev_action: str | None = None
    done = False
    steps_taken = 0

    try:
        obs, _ = env.reset()
        ctx.reset(instruction=env.get_instruction_prompt())
        if save_gif and obs.get("image") is not None:
            frames.append(np.asarray(obs["image"]))

        for step_idx in range(max_steps):
            ctx.observe(obs, previous_action=prev_action)
            req = ctx.build_request()
            budget_meta = {"history_messages_removed": 0}
            if processor is not None and codes is not None:
                req, budget_meta = fit_crafter_request(req, processor, codes, limit=max_input_tokens)
                if budget_meta["history_messages_removed"] > 0:
                    history_trimmed_steps += 1

            decision = decide_fn(req)
            chosen_action = _extract_selected_action(decision, ACTIONS)
            executed_action = env.check_action_validity(chosen_action)
            step_tokens = int(decision.get("input_tokens", budget_meta.get("exact_length", 0)))
            total_input_tokens += step_tokens
            action_counts[executed_action] += 1

            obs, reward, terminated, truncated, _ = env.step(executed_action)
            if save_gif and obs.get("image") is not None:
                frames.append(np.asarray(obs["image"]))

            done = bool(terminated or truncated)
            total_reward += float(reward)
            steps_taken = step_idx + 1
            prev_action = chosen_action

            stats_now = env.get_stats()
            trajectory_records.append(
                {
                    "step": steps_taken,
                    "action": executed_action,
                    "confidence": float(decision.get("confidence", 0.0)),
                    "input_tokens": step_tokens,
                    "reward": float(reward),
                    "cumulative_reward": total_reward,
                    "unlocked_count": int(stats_now["score"]),
                    "progression": float(stats_now["progression"]),
                    "done": done,
                }
            )
            if done:
                break

        final_stats = env.get_stats()
        elapsed = time.time() - started_at
        summary = {
            "status": "complete",
            "seed": seed,
            "steps": steps_taken,
            "stop_reason": "environment_done" if done else "max_steps_reached",
            "episode_return": total_reward,
            "unlocked_count": int(final_stats["score"]),
            "max_achievements": 22,
            "progression": float(final_stats["progression"]),
            "progression_percent": round(100.0 * float(final_stats["progression"]), 4),
            "unlocked_achievements": final_stats["unlocked_achievements"],
            "achievements": final_stats["achievements"],
            "action_frequency": dict(action_counts),
            "total_input_tokens": total_input_tokens,
            "history_trimmed_steps": history_trimmed_steps,
            "failed_candidates": list(env.failed_candidates),
            "seconds": round(elapsed, 3),
        }

        if output_dir is not None:
            ep_dir = output_dir / "episodes"
            traj_dir = output_dir / "trajectories"
            ep_dir.mkdir(parents=True, exist_ok=True)
            traj_dir.mkdir(parents=True, exist_ok=True)
            (ep_dir / f"seed_{seed}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
            with (traj_dir / f"seed_{seed}.jsonl").open("w", encoding="utf-8") as f:
                for row in trajectory_records:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if save_gif and frames:
                import imageio.v2 as imageio

                gif_dir = output_dir / "gifs"
                gif_dir.mkdir(parents=True, exist_ok=True)
                imageio.mimsave(gif_dir / f"seed_{seed}.gif", frames, fps=8)

        return summary
    finally:
        env.close()


def evaluate_crafter(
    *,
    model_name_or_path: str | None = None,
    endpoint: str | None = None,
    output_dir: Path,
    seed_start: int = 20000,
    episodes: int = 10,
    max_steps: int = 2000,
    max_input_tokens: int = 16384,
    workers: int = 1,
    dtype: str = "auto",
    use_fla_kernels: bool = True,
    save_gif: bool = False,
) -> dict[str, Any]:
    """Evaluate a JevAgent checkpoint across multiple Crafter seeds and write ``summary.json``."""
    if bool(model_name_or_path) == bool(endpoint):
        raise ValueError("Specify exactly one of --model or --endpoint.")
    if max_steps < 1:
        raise ValueError("max_steps must be positive.")
    if episodes < 1:
        raise ValueError("episodes must be >= 1.")
    workers = max(1, min(int(workers), episodes))
    if output_dir.is_symlink() or (output_dir.exists() and any(output_dir.iterdir())):
        raise FileExistsError("Use an empty output directory for each evaluation.")
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [seed_start + i for i in range(episodes)]

    engine: BatchingDecisionEngine | None = None
    processor = None
    codes = None

    if model_name_or_path is not None:
        model = load_decision_model(
            model_name_or_path,
            dtype=dtype,
            use_fla_kernels=use_fla_kernels,
        )
        processor = model.processor
        codes = model.codes
        if workers == 1:
            def _decide_local(req: dict[str, Any]) -> dict[str, Any]:
                return model.decide(
                    state=req["state"],
                    question=req["question"],
                    images=req["images"],
                    max_length=max_input_tokens,
                )

            decide_fn = _decide_local
        else:
            engine = BatchingDecisionEngine(model, max_batch_size=workers, batch_window_ms=10.0)

            def _decide_batched(req: dict[str, Any]) -> dict[str, Any]:
                if engine is None:
                    raise RuntimeError("Batching engine unavailable.")
                payload = {
                    "state": req["state"],
                    "question": req["question"],
                    "images_base64": [_encode_png_b64(im) for im in req["images"]],
                }
                code, res = engine.submit(payload)
                if code != 200:
                    raise RuntimeError(f"Batched decision failed ({code}): {res}")
                return res

            decide_fn = _decide_batched
    else:
        if not endpoint:
            raise ValueError("Missing HTTP decision endpoint.")

        def _decide_http(req: dict[str, Any]) -> dict[str, Any]:
            messages = list(req["state"]["native_messages"])
            while True:
                state = dict(req["state"], native_messages=messages)
                payload = {
                    "state": state,
                    "question": req["question"],
                    "images_base64": [_encode_png_b64(im) for im in req["images"]],
                }
                http_req = urllib.request.Request(
                    endpoint,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(http_req, timeout=600) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as exc:
                    exc.close()
                    if exc.code == 422 and len(messages) > 2:
                        n = min(2, len(messages) - 2)
                        del messages[1 : 1 + n]
                        continue
                    raise RuntimeError(f"Decision endpoint HTTP {exc.code}") from None
                return data["answer"] if "answer" in data and isinstance(data["answer"], dict) else data

        decide_fn = _decide_http

    started = time.time()
    episode_results: list[dict[str, Any]] = []
    try:
        if workers == 1:
            for seed in seeds:
                res = run_crafter_episode(
                    seed=seed,
                    decide_fn=decide_fn,
                    processor=processor,
                    codes=codes,
                    max_steps=max_steps,
                    max_input_tokens=max_input_tokens,
                    output_dir=output_dir,
                    save_gif=save_gif,
                )
                episode_results.append(res)
                print(
                    json.dumps(
                        {
                            "event": "episode_complete",
                            "seed": seed,
                            "steps": res["steps"],
                            "unlocked": f"{res['unlocked_count']}/22",
                            "progression_percent": res["progression_percent"],
                        }
                    ),
                    flush=True,
                )
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_seed = {
                    pool.submit(
                        run_crafter_episode,
                        seed=seed,
                        decide_fn=decide_fn,
                        processor=processor,
                        codes=codes,
                        max_steps=max_steps,
                        max_input_tokens=max_input_tokens,
                        output_dir=output_dir,
                        save_gif=save_gif,
                    ): seed
                    for seed in seeds
                }
                for fut in concurrent.futures.as_completed(future_to_seed):
                    res = fut.result()
                    episode_results.append(res)
                    print(
                        json.dumps(
                            {
                                "event": "episode_complete",
                                "seed": res["seed"],
                                "steps": res["steps"],
                                "unlocked": f"{res['unlocked_count']}/22",
                                "progression_percent": res["progression_percent"],
                            }
                        ),
                        flush=True,
                    )
    finally:
        if engine is not None:
            engine.close()

    episode_results.sort(key=lambda r: r["seed"])
    progressions = [r["progression"] for r in episode_results]
    steps_list = [r["steps"] for r in episode_results]
    returns_list = [r["episode_return"] for r in episode_results]
    ach_counter: Counter[str] = Counter()
    for r in episode_results:
        ach_counter.update(r["unlocked_achievements"])

    mean_prog = float(sum(progressions) / len(progressions))
    std_prog = float(np.std(progressions))
    aggregate = {
        "benchmark": "BALROG-Crafter",
        "protocol": "balrog_crafter",
        "model": ("local" if Path(model_name_or_path).is_dir() else str(model_name_or_path)) if model_name_or_path else "http",
        "episodes": len(episode_results),
        "seeds": seeds,
        "max_steps_per_episode": max_steps,
        "max_input_tokens": max_input_tokens,
        "mean_progression": round(mean_prog, 6),
        "mean_progression_percent": round(100.0 * mean_prog, 2),
        "std_progression_percent": round(100.0 * std_prog, 2),
        "mean_unlocked_achievements": round(sum(r["unlocked_count"] for r in episode_results) / len(episode_results), 2),
        "mean_steps": round(sum(steps_list) / len(steps_list), 2),
        "mean_episode_return": round(sum(returns_list) / len(returns_list), 2),
        "achievement_unlock_rates": {
            k: round(v / len(episode_results), 3) for k, v in sorted(ach_counter.items())
        },
        "total_wall_seconds": round(time.time() - started, 2),
        "per_episode": [
            {
                "seed": r["seed"],
                "steps": r["steps"],
                "unlocked_count": r["unlocked_count"],
                "progression_percent": r["progression_percent"],
                "episode_return": r["episode_return"],
            }
            for r in episode_results
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(aggregate, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"event": "crafter_eval_complete", **{k: aggregate[k] for k in ("episodes", "mean_progression_percent", "std_progression_percent", "mean_unlocked_achievements", "mean_steps", "total_wall_seconds")}}), flush=True)
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run interactive BALROG Crafter evaluation with a JevAgent checkpoint.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", help="Local checkpoint directory or Hugging Face repo ID (e.g. taoszhang/JevAgent-BALROG-Crafter-RL-27B)")
    group.add_argument("--endpoint", help="Running JevAgent HTTP decision endpoint (e.g. http://127.0.0.1:8786/decide)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write episode logs and summary.json")
    parser.add_argument("--seed-start", type=int, default=20000, help="Starting episode seed (default: 20000)")
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes to evaluate (default: 10)")
    parser.add_argument("--max-steps", type=int, default=2000, help="Maximum steps per episode (default: 2000)")
    parser.add_argument("--max-input-tokens", type=int, default=16384)
    parser.add_argument("--workers", type=int, default=4, help="Parallel Crafter environments sharing batched GPU inference")
    parser.add_argument("--dtype", default="auto", choices=("auto", "bfloat16", "float16", "float32"))
    parser.add_argument("--no-fla", action="store_true", help="Disable optional flash-linear-attention kernels")
    parser.add_argument("--save-gif", action="store_true", help="Save per-episode gameplay GIFs under <output-dir>/gifs/")
    args = parser.parse_args()

    evaluate_crafter(
        model_name_or_path=args.model,
        endpoint=args.endpoint,
        output_dir=args.output_dir,
        seed_start=args.seed_start,
        episodes=args.episodes,
        max_steps=args.max_steps,
        max_input_tokens=args.max_input_tokens,
        workers=args.workers,
        dtype=args.dtype,
        use_fla_kernels=not args.no_fla,
        save_gif=args.save_gif,
    )


if __name__ == "__main__":
    main()
