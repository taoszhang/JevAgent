"""Minimal single-step and batch decision inference example with JevAgent."""

from __future__ import annotations

import argparse
import json

from PIL import Image

from jev_agent import load_decision_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-step and batch decisions with a JevAgent checkpoint.")
    parser.add_argument("--model", default="taoszhang/JevAgent-Base-27B", help="Local checkpoint path or Hugging Face repo ID")
    parser.add_argument("--image", help="Optional RGB image path for multimodal choice inference")
    args = parser.parse_args()

    model = load_decision_model(args.model)

    # 1. Text or multimodal Choice decision
    sample_image = [Image.open(args.image).convert("RGB")] if args.image else []
    choice_res = model.decide(
        state="User goal: Open Settings and enable Wi-Fi.\nVisible screen shows Settings icon at [120, 400, 260, 540].",
        options=[
            'Click "Settings" at [120, 400, 260, 540]',
            "Scroll down",
            "Go home",
            "Wait",
        ],
        instructions="Choose the next operation to advance the user goal.",
        images=sample_image,
    )
    print("=== Single Choice Decision ===")
    print(json.dumps({k: choice_res[k] for k in ("choice", "choice_index", "confidence", "input_tokens")}, indent=2))

    # 2. Batched heterogeneous decisions (Choice + Noul + Score)
    batch_res = model.decide_batch(
        [
            {
                "state": "Inventory: 3 wood, 1 wood_pickaxe. Facing: stone.",
                "options": ["Noop", "Move West", "Do", "Sleep"],
                "instructions": "Choose the best next game action.",
            },
            {
                "state": "The screen displays 'Wi-Fi: Connected to Home_5G'.",
                "question": {
                    "type": "noul",
                    "instructions": "Is Wi-Fi currently connected?",
                },
            },
            {
                "state": "Two items are visible.",
                "question": {
                    "type": "score",
                    "instructions": "How many items are visible?",
                    "criteria": ["0", "1", "2", "3"],
                },
            },
        ],
        batch_size=2,
    )
    print("\n=== Batch Decisions ===")
    print(json.dumps(batch_res, indent=2))


if __name__ == "__main__":
    main()
