"""Unit tests for Mobile GUI pixel-UI grounding, parameter helper prompts, and AndroidControl metrics."""

from __future__ import annotations

import pytest
from PIL import Image

from jev_agent.evaluation.android_control_metrics import (
    score_mobilerl,
    score_step,
    summarize_android_control,
    text_f1,
)
from jev_agent.harness.mobile_gui import (
    build_choices,
    build_model_input,
    build_parameter_messages,
    candidate_action,
    dense_ui,
    fit_mobile_request,
    node_lines,
    parse_parameter_response,
)


def _sample_nodes():
    return [
        {
            "uid": "1:0",
            "box": [0, 0, 1080, 2400],
            "cls": "android.widget.FrameLayout",
            "package": "com.example.app",
            "enabled": True,
            "click": False,
            "leaf": False,
            "layer": 0,
            "children": ["1:1", "1:2"],
        },
        {
            "uid": "1:1",
            "box": [100, 300, 980, 440],
            "cls": "android.widget.EditText",
            "text": "",
            "hint": "Enter city name",
            "package": "com.example.app",
            "enabled": True,
            "click": True,
            "editable": True,
            "leaf": True,
            "layer": 0,
        },
        {
            "uid": "1:2",
            "box": [40, 80, 160, 180],
            "cls": "android.widget.ImageButton",
            "description": "Navigate up",
            "package": "com.example.app",
            "enabled": True,
            "click": True,
            "leaf": True,
            "layer": 0,
        },
    ]


def test_mobile_gui_candidate_generation_and_dense_ui_roundtrip():
    nodes = _sample_nodes()
    choices, stats = build_choices(nodes)
    assert stats["dropped_by_capacity"] == 0
    # 2 explicit clickable point nodes + 7 fixed actions + 2 parameterized actions = 11
    assert len(choices) == 11
    assert choices[-2]["action_type"] == "input_text"
    assert choices[-1]["action_type"] == "open_app"

    plain = node_lines(nodes)
    compressed = dense_ui(plain)
    assert compressed.startswith("Lossless visible UI.")

    img = Image.new("RGB", (1080, 2400))
    req, _, _ = build_model_input("Check weather in Tokyo", nodes, [], image=img)
    assert "User goal: Check weather in Tokyo" in req["state"]
    assert len(req["question"]["criteria"]) == 11

    fitted, meta = fit_mobile_request(
        goal="Check weather in Tokyo",
        history=[{"action_type": "open_app", "app_name": "Weather"}] * 10,
        nodes=nodes,
        choices=choices,
        image=img,
        measure_fn=lambda r: len(r["state"]),
        limit=450,
    )
    assert meta["history_dropped"] > 0
    assert "User goal: Check weather in Tokyo" in fitted["state"]


def test_helper_prompt_and_response_parser():
    img = Image.new("RGB", (128, 128))
    field_text, msgs_text = build_parameter_messages("User goal: Type hello", "input_text", [img], prompt_version="auto")
    assert field_text == "text"
    assert "The text field contains what belongs" in msgs_text[1]["content"][-1]["text"]

    field_app, msgs_app = build_parameter_messages("User goal: Open Clock", "open_app", [img], prompt_version="auto")
    assert field_app == "app_name"
    assert 'Return only {"app_name": "<required value>"}' in msgs_app[1]["content"][-1]["text"]

    assert parse_parameter_response('```json\n{"text": "Tokyo"}\n```', "text") == "Tokyo"
    assert parse_parameter_response('<think>reasoning</think>{"app_name": "Clock"}', "app_name") == "Clock"
    with pytest.raises(ValueError):
        parse_parameter_response('{"wrong_key": "Clock"}', "app_name")


def test_android_control_strict_and_mobilerl_metrics():
    nodes = _sample_nodes()
    choices, _ = build_choices(nodes)
    edit_choice = next(c for c in choices if c.get("target") == "1:1")
    pred_click = candidate_action(edit_choice)
    ref_click = {"action_type": "click", "x": 250, "y": 350}

    assert score_step(pred_click, ref_click, nodes)["correct"] is True
    assert score_mobilerl(pred_click, ref_click, edit_choice)["correct"] is True

    # Cross-type Navigate up button click vs navigate_back
    back_choice = next(c for c in choices if c.get("target") == "1:2")
    pred_back_click = candidate_action(back_choice)
    ref_nav_back = {"action_type": "navigate_back"}
    strict_back = score_step(pred_back_click, ref_nav_back, nodes)
    assert strict_back["same_type_correct"] is False
    assert strict_back["correct"] is True

    assert pytest.approx(text_f1("tokyo weather", "tokyo"), abs=1e-6) == 2 / 3
    input_choice = {"id": 10, "action_type": "input_text"}
    ref_type = {"action_type": "input_text", "text": "alpha beta"}
    pred_half = {"action_type": "input_text", "text": "alpha gamma"}  # set F1 = 2*1 / (2+2) = 0.5
    half = score_mobilerl(pred_half, ref_type, input_choice)
    assert half["f1"] == 0.5
    assert half["correct"] is False
    assert score_mobilerl({**pred_half, "text": "alpha"}, ref_type, input_choice)["correct"] is True
    assert score_mobilerl({**pred_half, "text": "gamma"}, ref_type, input_choice)["correct"] is False

    summary = summarize_android_control(
        [
            {
                "id": "s1",
                "prediction": pred_click,
                "reference": ref_click,
                "subsplits": ["app_unseen", "task_unseen", "category_unseen"],
                "helper": {"skipped": True},
                "error": None,
                "strict_score": score_step(pred_click, ref_click, nodes),
                "mobilerl_score": score_mobilerl(pred_click, ref_click, edit_choice),
                "mobilerl_f1_gt_score": score_mobilerl(pred_click, ref_click, edit_choice),
            }
        ],
        expected=1,
    )
    assert summary["complete"] is True
    assert summary["succeeded"] == 1
    assert summary["failed"] == 0
    assert summary["groups"]["all"]["helper_calls"] == 0
    assert summary["overall_mobilerl_percent"] == 100.0
    assert summary["ood_mean_mobilerl_percent"] == 100.0

    # Empty nodes strict scoring for non-spatial operations
    scroll_pred = {"action_type": "scroll", "direction": "left"}
    scroll_ref = {"action_type": "scroll", "direction": "left"}
    assert score_step(scroll_pred, scroll_ref, [])["correct"] is True
    assert score_step(scroll_pred, scroll_ref, [])["same_type_correct"] is True
