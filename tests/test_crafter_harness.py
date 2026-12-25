"""Unit tests for the BALROG Crafter observation/history harness."""

from __future__ import annotations

from PIL import Image

from jev_agent.harness.crafter import (
    ACTION_INSTRUCTION,
    ACTIONS,
    CrafterPolicyContext,
    HistoryPromptBuilder,
    get_instruction_prompt,
    normalize_balrog_request,
)


def test_crafter_history_prompt_and_request_contract():
    ctx = CrafterPolicyContext(task="default", actions=ACTIONS)
    frame0 = Image.new("RGB", (256, 256), color=(30, 120, 40))
    obs0 = {
        "text": {
            "long_term_context": "You see:\n- tree 2 steps to your north\n\nYou face grass at your front.",
            "short_term_context": "Your status:\n- health: 9/9\n- food: 9/9\n- drink: 9/9\n- energy: 9/9\n\nYou have nothing in your inventory.",
        },
        "image": frame0,
    }
    ctx.observe(obs0)
    req0 = ctx.build_request()

    assert req0["state"]["game"] == "crafter"
    assert req0["state"]["task"] == "default"
    assert len(req0["images"]) == 1
    assert req0["question"]["instructions"] == ACTION_INSTRUCTION
    assert len(req0["question"]["criteria"]) == 17
    assert req0["question"]["criteria"]["option_000"] == "Noop"
    assert req0["question"]["criteria"]["option_016"] == "Make Iron Sword"

    msgs0 = req0["state"]["native_messages"]
    assert len(msgs0) == 2
    assert msgs0[0]["role"] == "user"
    assert "You are an agent playing Crafter." in msgs0[0]["content"]
    assert "Current Observation:" in msgs0[1]["content"]
    assert "Image observation provided." in msgs0[1]["content"]

    frame1 = Image.new("RGB", (256, 256), color=(40, 130, 50))
    obs1 = {
        "text": {
            "long_term_context": "You see:\n- tree 1 step to your north\n\nYou face tree at your front.",
            "short_term_context": "Your status:\n- health: 9/9\n- food: 9/9\n- drink: 9/9\n- energy: 9/9\n\nYou have nothing in your inventory.",
        },
        "image": frame1,
    }
    ctx.observe(obs1, previous_action="Move North")
    req1 = ctx.build_request()

    # Only the most recent frame is attached (max_image_history=1).
    assert len(req1["images"]) == 1
    assert req1["images"][0] is frame1
    msgs1 = req1["state"]["native_messages"]
    assert len(msgs1) == 4
    assert msgs1[1]["content"].startswith("Observation:\n")
    assert "Image observation provided." not in msgs1[1]["content"]
    assert msgs1[2] == {"role": "assistant", "content": "Move North"}
    assert msgs1[3]["content"].startswith("Current Observation:\n")
    assert "Image observation provided." in msgs1[3]["content"]


def test_history_window_cap_16_turns():
    builder = HistoryPromptBuilder(max_text_history=16, max_image_history=1, system_prompt=get_instruction_prompt())
    for step in range(25):
        if step > 0:
            builder.update_action("Do")
        builder.update_observation(
            {
                "text": {"long_term_context": f"obs_{step}", "short_term_context": f"inv_{step}"},
                "image": Image.new("RGB", (64, 64)),
            }
        )
    prompt = builder.get_prompt()
    attached_images = [m.attachment for m in prompt if m.attachment is not None]
    assert len(attached_images) == 1
    normalized = normalize_balrog_request(
        {
            "state": {"task": "default", "game": "crafter", "native_messages": [{"role": m.role, "content": m.content} for m in prompt]},
            "question": {"type": "choice", "instructions": ACTION_INSTRUCTION, "criteria": {"option_000": "Noop"}},
            "images": attached_images,
        }
    )
    assert list(normalized["state"].keys()) == ["game", "native_messages", "task"]
