"""Single-screen Mobile GUI candidate grounding and JevAgent decision demo.

Demonstrates the ``mobile_gui`` pipeline end-to-end on one screen:
1. Build up to 255 grounded GUI candidates from visible accessibility UI nodes.
2. Score all candidates in a single forward pass with ``JevAgent-GUI-RL-27B`` (or SFT).
3. Decode the executable GUI action (optionally completing ``input_text`` / ``open_app``
   via an OpenAI-compatible VLM endpoint).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from jev_agent import load_decision_model
from jev_agent.inference.modeling_jev import open_image
from jev_agent.harness.mobile_gui import OpenAIParameterHelper, build_model_input, candidate_action


def _synthetic_demo_screen() -> tuple[str, list[dict], list[dict], Image.Image]:
    img = Image.new("RGB", (1080, 2400), color=(245, 247, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([80, 220, 1000, 360], outline=(60, 100, 200), width=4, fill=(255, 255, 255))
    draw.rectangle([80, 440, 520, 620], outline=(80, 80, 80), width=3, fill=(230, 240, 255))

    nodes = [
        {
            "uid": "1:1",
            "box": [80, 220, 1000, 360],
            "cls": "android.widget.EditText",
            "text": "",
            "hint": "Search contacts",
            "package": "com.google.android.contacts",
            "enabled": True,
            "click": True,
            "editable": True,
            "leaf": True,
            "layer": 0,
        },
        {
            "uid": "1:2",
            "box": [80, 440, 520, 620],
            "cls": "android.widget.Button",
            "text": "Create contact",
            "package": "com.google.android.contacts",
            "enabled": True,
            "click": True,
            "leaf": True,
            "layer": 0,
        },
    ]
    goal = "Create a new contact in the Contacts app."
    history = [{"action_type": "open_app", "app_name": "Contacts"}]
    return goal, history, nodes, img


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-screen Mobile GUI grounding with JevAgent.")
    parser.add_argument("--model", default="taoszhang/JevAgent-GUI-RL-27B")
    parser.add_argument("--sample-json", type=Path, help="Optional JSON file with {goal, history, nodes, image}")
    parser.add_argument("--helper-base-url", help="Optional OpenAI-compatible VLM base URL for input_text/open_app")
    parser.add_argument("--helper-model", help="Optional OpenAI-compatible VLM model name")
    args = parser.parse_args()

    if args.sample_json is not None:
        data = json.loads(args.sample_json.read_text(encoding="utf-8"))
        goal = data["goal"]
        history = data.get("history") or []
        nodes = data["nodes"]
        image = open_image(data["image"], args.sample_json.parent)
    else:
        goal, history, nodes, image = _synthetic_demo_screen()

    req, choices, stats = build_model_input(goal=goal, nodes=nodes, previous_actions=history, image=image)
    model = load_decision_model(args.model)
    decision = model.decide(state=req["state"], question=req["question"], images=req["images"])

    selected = choices[decision["choice_index"]]
    payload = None
    if selected["action_type"] in ("input_text", "open_app"):
        if args.helper_base_url and args.helper_model:
            helper = OpenAIParameterHelper(args.helper_base_url, args.helper_model)
            try:
                payload = helper.complete(state=req["state"], operation=selected["action_type"], images=[image])["value"]
            finally:
                helper.close()
        else:
            payload = "<requires --helper-base-url and --helper-model>"

    executable = candidate_action(selected, payload=payload)
    print(
        json.dumps(
            {
                "candidate_count": len(choices),
                "candidate_stats": stats,
                "selected_choice": selected,
                "executable_action": executable,
                "confidence": round(decision["confidence"], 4),
                "input_tokens": decision["input_tokens"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
