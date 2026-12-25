"""Self-contained BALROG Crafter observation wrapper and JevAgent choice harness.

Crafter observation verbalization and ``HistoryPromptBuilder`` are adapted from
the upstream BALROG benchmark (https://github.com/balrog-ai/BALROG, MIT License)
without requiring Gym or C++ environment dependencies.
"""

from __future__ import annotations

import itertools
import json
import re
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from ..inference.decision_io import decision_messages

LIMIT = 16384
MIN_PIXELS = 65536
MAX_PIXELS = 1638400

ACTION_INSTRUCTION = (
    "Choose the single best next game action using the supplied native goal, "
    "rules, current observation and action history. Candidate order is not a preference."
)

ACTIONS: list[str] = [
    "Noop",
    "Move West",
    "Move East",
    "Move North",
    "Move South",
    "Do",
    "Sleep",
    "Place Stone",
    "Place Table",
    "Place Furnace",
    "Place Plant",
    "Make Wood Pickaxe",
    "Make Stone Pickaxe",
    "Make Iron Pickaxe",
    "Make Wood Sword",
    "Make Stone Sword",
    "Make Iron Sword",
]

ACTION_DICT: dict[str, str] = {
    "Noop": "do nothing",
    "Move West": "move west on flat ground",
    "Move East": "move east on flat ground",
    "Move North": "move north on flat ground",
    "Move South": "move south on flat ground",
    "Do": "Multiuse action to collect material, drink from lake and hit creature in front",
    "Sleep": "sleep when energy level is below maximum",
    "Place Stone": "place a stone in front",
    "Place Table": "place a table",
    "Place Furnace": "place a furnace",
    "Place Plant": "place a plant",
    "Make Wood Pickaxe": "craft a wood pickaxe with a nearby table and wood in inventory",
    "Make Stone Pickaxe": "craft a stone pickaxe with a nearby table, wood, and stone in inventory",
    "Make Iron Pickaxe": "craft an iron pickaxe with a nearby table and furnace, wood, coal, and iron in inventory",
    "Make Wood Sword": "craft a wood sword with a nearby table and wood in inventory",
    "Make Stone Sword": "craft a stone sword with a nearby table, wood, and stone in inventory",
    "Make Iron Sword": "craft an iron sword with a nearby table and furnace, wood, coal, and iron in inventory",
}

VITALS = ["health", "food", "drink", "energy"]

_CRAFTER_ITEM_CACHE: tuple[list[Any], int] | None = None


def _crafter_item_table() -> tuple[list[Any], int]:
    global _CRAFTER_ITEM_CACHE
    if _CRAFTER_ITEM_CACHE is None:
        import crafter

        table: list[Any] = [0] * 19
        dummy = crafter.Env()
        for name, idx in itertools.chain(dummy._world._mat_ids.items(), dummy._sem_view._obj_ids.items()):
            raw = str(name)
            label = raw[raw.find("objects.") + len("objects.") : -2].lower() if "objects." in raw else raw
            table[idx] = label
        player_idx = table.index("player")
        del dummy
        _CRAFTER_ITEM_CACHE = (table, player_idx)
    return _CRAFTER_ITEM_CACHE


def get_instruction_prompt(task: str | None = None) -> str:
    del task
    action_strings = ",\n".join(f"{action}: {ACTION_DICT[action]}" for action in ACTIONS)
    return f"""
You are an agent playing Crafter. The following are the only valid actions you can take in the game, followed by a short description of each action:

{action_strings}.

These are the game achievements you can get:
1. Collect Wood
2. Place Table
3. Eat Cow
4. Collect Sapling
5. Collect Drink
6. Make Wood Pickaxe
7. Make Wood Sword
8. Place Plant
9. Defeat Zombie
10. Collect Stone
11. Place Stone
12. Eat Plant
13. Defeat Skeleton
14. Make Stone Pickaxe
15. Make Stone Sword
16. Wake Up
17. Place Furnace
18. Collect Coal
19. Collect Iron
20. Make Iron Pickaxe
21. Make Iron Sword
22. Collect Diamond

In a moment I will present a history of actions and observations from the game.
Your goal is to get as far as possible by completing all the achievements.

PLAY!
""".strip()


def describe_inventory(info: dict[str, Any]) -> str:
    status_str = "Your status:\n" + "\n".join(f"- {v}: {info['inventory'][v]}/9" for v in VITALS)
    inv_lines = [f"- {item}: {num}" for item, num in info["inventory"].items() if item not in VITALS and num != 0]
    inv_str = "Your inventory:\n" + "\n".join(inv_lines) if inv_lines else "You have nothing in your inventory."
    return (status_str + "\n\n" + inv_str).strip()


def _describe_loc_precise(ref: np.ndarray, pos: np.ndarray) -> str:
    desc = []

    def _fmt(distance: int, direction: str) -> str:
        return f"{abs(distance)} step{'s' if abs(distance) > 1 else ''} {direction}"

    if ref[1] > pos[1]:
        desc.append(_fmt(int(ref[1] - pos[1]), "north"))
    elif ref[1] < pos[1]:
        desc.append(_fmt(int(ref[1] - pos[1]), "south"))
    if ref[0] > pos[0]:
        desc.append(_fmt(int(ref[0] - pos[0]), "west"))
    elif ref[0] < pos[0]:
        desc.append(_fmt(int(ref[0] - pos[0]), "east"))
    return " and ".join(desc) if desc else "at your location"


def _describe_loc_coarse(ref: np.ndarray, pos: np.ndarray) -> str:
    desc = []
    if ref[1] > pos[1]:
        desc.append("north")
    elif ref[1] < pos[1]:
        desc.append("south")
    if ref[0] > pos[0]:
        desc.append("west")
    elif ref[0] < pos[0]:
        desc.append("east")
    distance = int(abs(ref[1] - pos[1]) + abs(ref[0] - pos[0]))
    return f"{distance} step{'s' if distance > 1 else ''} to your {'-'.join(desc)}"


def _get_edge_items(semantic: np.ndarray, item_idx: int) -> np.ndarray:
    from scipy import ndimage

    item_mask = semantic == item_idx
    not_item_mask = semantic != item_idx
    return ndimage.binary_dilation(not_item_mask) & item_mask


def describe_env(
    info: dict[str, Any],
    *,
    unique_items: bool = True,
    precise_location: bool = False,
    skip_items: Sequence[str] = (),
    edge_only_items: Sequence[str] = (),
) -> str:
    id_to_item, player_idx = _crafter_item_table()
    if info["semantic"][info["player_pos"][0], info["player_pos"][1]] != player_idx:
        raise ValueError("Player location differs from the semantic map.")
    semantic = info["semantic"][
        info["player_pos"][0] - info["view"][0] // 2 : info["player_pos"][0] + info["view"][0] // 2 + 1,
        info["player_pos"][1] - info["view"][1] // 2 + 1 : info["player_pos"][1] + info["view"][1] // 2,
    ]
    center = np.array([info["view"][0] // 2, info["view"][1] // 2 - 1])
    describe_loc = _describe_loc_precise if precise_location else _describe_loc_coarse
    obj_info_list: list[tuple[str, str]] = []

    facing = info["player_facing"]
    max_x, max_y = semantic.shape
    target_x = center[0] + facing[0]
    target_y = center[1] + facing[1]
    skip_ids = {id_to_item.index(o) for o in skip_items}

    if 0 <= target_x < max_x and 0 <= target_y < max_y:
        target_id = int(semantic[int(target_x), int(target_y)])
        target_item = "nothing" if target_id in skip_ids else id_to_item[target_id]
        obs = f"You face {target_item} at your front."
    else:
        obs = "You face nothing at your front."

    edge_masks = {id_to_item.index(name): _get_edge_items(semantic, id_to_item.index(name)) for name in edge_only_items}

    for i in range(semantic.shape[0]):
        for j in range(semantic.shape[1]):
            idx = int(semantic[i, j])
            if idx == player_idx or idx in skip_ids:
                continue
            if idx in edge_masks and not edge_masks[idx][i, j]:
                continue
            obj_info_list.append((id_to_item[idx], describe_loc(np.array([0, 0]), np.array([i, j]) - center)))

    if unique_items:
        def _nums(s: str) -> list[int]:
            return [int(num) for num in re.findall(r"\d+", s)]

        closest: dict[str, str] = defaultdict(str)
        for item_name, loc in obj_info_list:
            loc_dist = sum(_nums(loc))
            cur_dist = sum(_nums(closest[item_name])) if closest[item_name] else float("inf")
            if loc_dist < cur_dist:
                closest[item_name] = loc
        obj_info_list = list(closest.items())

    if obj_info_list:
        status_str = "You see:\n" + "\n".join(f"- {name} {loc}" for name, loc in obj_info_list)
    else:
        status_str = "You see nothing away from you."
    return (status_str + "\n\n" + obs.strip()).strip()


def describe_status(info: dict[str, Any]) -> str:
    if info["sleeping"]:
        return "You are sleeping, and will not be able take actions until energy is full.\n\n"
    if info["dead"]:
        return "You died.\n\n"
    return ""


def describe_frame(
    info: dict[str, Any],
    *,
    unique_items: bool = True,
    precise_location: bool = False,
    skip_items: Sequence[str] = (),
    edge_only_items: Sequence[str] = (),
) -> tuple[str, str]:
    try:
        env_text = (
            describe_status(info)
            + "\n\n"
            + describe_env(
                info,
                unique_items=unique_items,
                precise_location=precise_location,
                skip_items=skip_items,
                edge_only_items=edge_only_items,
            )
            + "\n\n"
        ).strip()
        return env_text, describe_inventory(info)
    except Exception:
        return "Error, you are out of the map.", describe_inventory(info)


class CrafterBalrogEnv:
    """BALROG-compatible Crafter environment wrapper without Gym dependencies."""

    def __init__(
        self,
        *,
        seed: int | None = None,
        area: tuple[int, int] = (64, 64),
        view: tuple[int, int] = (9, 9),
        size: tuple[int, int] = (256, 256),
        reward: bool = True,
        max_episode_steps: int = 2000,
        unique_items: bool = True,
        precise_location: bool = False,
        skip_items: Sequence[str] = (),
        edge_only_items: Sequence[str] = (),
    ) -> None:
        import crafter

        self.seed = seed
        self.env = crafter.Env(area=area, view=view, size=size, reward=reward, seed=seed)
        self.actions = list(ACTIONS)
        self._action_to_id = {name: idx for idx, name in enumerate(self.actions)}
        self.default_action = "Noop"
        self.max_steps = int(max_episode_steps)
        self.unique_items = unique_items
        self.precise_location = precise_location
        self.skip_items = tuple(skip_items)
        self.edge_only_items = tuple(edge_only_items)
        self.score_tracker = 0.0
        self.achievements: dict[str, int] | None = None
        self.failed_candidates: list[str] = []

    def _step_raw(self, action_idx: int) -> tuple[Any, float, bool, dict[str, Any]]:
        obs, reward, done, info = self.env.step(action_idx)
        aug = info.copy()
        aug["sleeping"] = self.env._player.sleeping
        aug["player_facing"] = self.env._player.facing
        aug["dead"] = self.env._player.health <= 0
        aug["unlocked"] = {
            name
            for name, count in self.env._player.achievements.items()
            if count > 0 and name not in self.env._unlocked
        }
        aug["view"] = self.env._view
        return obs, float(reward), bool(done), aug

    def _process_obs(self, raw_obs: Any, info: dict[str, Any]) -> dict[str, Any]:
        img = Image.fromarray(self.env.render()).convert("RGB")
        long_term, short_term = describe_frame(
            info,
            unique_items=self.unique_items,
            precise_location=self.precise_location,
            skip_items=self.skip_items,
            edge_only_items=self.edge_only_items,
        )
        return {
            "text": {
                "long_term_context": long_term,
                "short_term_context": short_term,
            },
            "image": img,
            "obs": raw_obs,
        }

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        self.env.reset()
        raw_obs, _, _, info = self._step_raw(0)
        self.score_tracker = 0.0
        self.achievements = None
        return self._process_obs(raw_obs, info), info

    def check_action_validity(self, candidate_action: str) -> str:
        if candidate_action in self._action_to_id:
            return candidate_action
        self.failed_candidates.append(candidate_action)
        return self.default_action

    def step(self, action_name: str) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        valid = self.check_action_validity(action_name)
        raw_obs, reward, done, info = self._step_raw(self._action_to_id[valid])
        self.achievements = dict(info["achievements"])
        self.score_tracker = float(sum(1.0 for v in self.achievements.values() if v > 0))
        return self._process_obs(raw_obs, info), reward, done, False, info

    def get_instruction_prompt(self) -> str:
        return get_instruction_prompt("default")

    def get_stats(self) -> dict[str, Any]:
        achievements = self.achievements or {}
        unlocked = sorted(k for k, v in achievements.items() if v > 0)
        return {
            "score": self.score_tracker,
            "progression": float(self.score_tracker) / 22.0,
            "achievements": achievements,
            "unlocked_achievements": unlocked,
        }

    def close(self) -> None:
        close_fn = getattr(self.env, "close", None)
        if callable(close_fn):
            close_fn()


@dataclass
class PromptMessage:
    role: str
    content: str
    attachment: Image.Image | None = None


class HistoryPromptBuilder:
    """Rolling BALROG observation/action history builder (16 text turns, 1 current image)."""

    def __init__(
        self,
        max_text_history: int = 16,
        max_image_history: int = 1,
        system_prompt: str | None = None,
    ) -> None:
        self.max_text_history = max_text_history
        self.max_image_history = max_image_history
        self.max_history = max(max_text_history, max_image_history)
        self.system_prompt = system_prompt
        self._events: deque[dict[str, Any]] = deque(maxlen=self.max_history * 2)
        self._last_short_term_obs: str | None = None

    def update_instruction_prompt(self, instruction: str) -> None:
        self.system_prompt = instruction

    def update_observation(self, obs: dict[str, Any]) -> None:
        self._last_short_term_obs = obs["text"].get("short_term_context", "")
        self._events.append(
            {
                "type": "observation",
                "text": obs["text"].get("long_term_context", ""),
                "image": obs.get("image", None),
            }
        )

    def update_action(self, action: str) -> None:
        self._events.append({"type": "action", "action": action})

    def reset(self) -> None:
        self._events.clear()
        self._last_short_term_obs = None

    def get_prompt(self) -> list[PromptMessage]:
        messages: list[PromptMessage] = []
        if self.system_prompt:
            messages.append(PromptMessage(role="user", content=self.system_prompt))

        text_needed = self.max_text_history
        for event in reversed(self._events):
            if event["type"] == "observation":
                if text_needed > 0 and event.get("text") is not None:
                    event["include_text"] = True
                    text_needed -= 1
                else:
                    event["include_text"] = False

        images_needed = self.max_image_history
        for event in reversed(self._events):
            if event["type"] == "observation":
                if images_needed > 0 and event.get("image") is not None:
                    event["include_image"] = True
                    images_needed -= 1
                else:
                    event["include_image"] = False

        for idx, event in enumerate(self._events):
            if event["type"] == "observation":
                parts: list[str] = []
                if idx == len(self._events) - 1:
                    parts.append("Current Observation:")
                    if self._last_short_term_obs:
                        parts.append(self._last_short_term_obs)
                else:
                    parts.append("Observation:")
                if event.get("include_text", False):
                    parts.append(event["text"])
                image = None
                if event.get("include_image", False):
                    image = event["image"]
                    parts.append("Image observation provided.")
                messages.append(PromptMessage(role="user", content="\n".join(parts), attachment=image))
                event.pop("include_text", None)
                event.pop("include_image", None)
            elif event["type"] == "action":
                messages.append(PromptMessage(role="assistant", content=event["action"]))
        return messages


def normalize_balrog_request(request: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize JSON key ordering in ``state`` and ``question`` to match BALROG SFT."""
    return {
        **request,
        "state": json.loads(json.dumps(request["state"], ensure_ascii=False, sort_keys=True)),
        "question": json.loads(json.dumps(request["question"], ensure_ascii=False, sort_keys=True)),
        "images": list(request.get("images") or []),
    }


def drop_oldest_history_pair(request: dict[str, Any]) -> int:
    messages = request["state"]["native_messages"]
    if len(messages) <= 2:
        raise ValueError("Current observation and game instruction alone exceed token budget.")
    n = min(2, len(messages) - 2)
    del messages[1 : 1 + n]
    return n


def fit_crafter_request(
    request: dict[str, Any],
    processor: Any,
    codes: Sequence[str],
    *,
    limit: int = LIMIT,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Trim oldest public observation/action pairs only if input exceeds ``limit`` tokens."""
    fitted = normalize_balrog_request(request)
    p = processor.image_processor
    vision_tokens = 0
    for img in fitted["images"]:
        width, height = img.size
        vision_tokens += p.get_number_of_image_patches(height, width, {}) // (p.merge_size ** 2)

    removed = 0
    while True:
        chat = decision_messages(fitted, codes)
        rendered = processor.tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        tokens = processor.tokenizer.encode(rendered, add_special_tokens=False)
        exact = len(tokens) - len(fitted["images"]) + vision_tokens
        if exact <= limit:
            return fitted, {
                "exact_length": exact,
                "vision_tokens": vision_tokens,
                "history_messages_removed": removed,
            }
        removed += drop_oldest_history_pair(fitted)


class CrafterPolicyContext:
    """Stateful step-by-step Crafter decision request constructor matching ``BALROG SFT``."""

    def __init__(self, task: str = "default", actions: Sequence[str] = ACTIONS) -> None:
        self.family = "crafter"
        self.task = task
        self.actions = tuple(actions)
        self.builder = HistoryPromptBuilder(max_text_history=16, max_image_history=1)
        self.ready = False
        self.messages: list[dict[str, str]] = []
        self.images: list[Image.Image] = []
        self.reset()

    def reset(self, instruction: str | None = None) -> None:
        self.builder.reset()
        self.builder.update_instruction_prompt(get_instruction_prompt(self.task) if instruction is None else instruction)
        self.ready = False
        self.messages = []
        self.images = []

    def observe(self, observation: dict[str, Any], previous_action: str | None = None) -> None:
        public = {k: observation[k] for k in ("text", "image") if k in observation}
        if not isinstance(public.get("text"), dict) or set(public["text"]) - {"long_term_context", "short_term_context"}:
            raise ValueError("Expected BALROG Crafter text observation with long_term_context and short_term_context.")
        if public.get("image") is None:
            raise ValueError("Current RGB frame is required for visual Crafter evaluation.")
        if self.ready and previous_action is None:
            raise ValueError("Missing executed previous_action after initial observation.")
        if not self.ready and previous_action is not None:
            raise ValueError("Cannot record previous_action before initial observation.")
        if previous_action is not None:
            self.builder.update_action(previous_action)
        self.builder.update_observation(public)
        self.messages = []
        self.images = []
        for m in self.builder.get_prompt():
            self.messages.append({"role": m.role, "content": m.content})
            if m.attachment is not None:
                self.images.append(m.attachment)
        self.ready = True

    def build_request(self) -> dict[str, Any]:
        if not self.ready:
            raise ValueError("Call observe(...) before building a decision request.")
        criteria = {f"option_{i:03d}": act for i, act in enumerate(self.actions)}
        return normalize_balrog_request(
            {
                "stage": "action",
                "state": {
                    "game": self.family,
                    "task": self.task,
                    "native_messages": deepcopy(self.messages),
                },
                "images": list(self.images),
                "question": {
                    "type": "choice",
                    "instructions": ACTION_INSTRUCTION,
                    "criteria": criteria,
                },
            }
        )

    def act(self, choose_fn: Callable[[dict[str, Any]], str]) -> str:
        req = self.build_request()
        selected = choose_fn(req)
        if selected not in req["question"]["criteria"].values():
            raise ValueError(f"Selected action {selected!r} is not in public Crafter candidates.")
        return selected
