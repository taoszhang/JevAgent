"""AndroidControl offline step-accuracy metrics (strict raw-step and MobileRL Table-8 rules)."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence


def _point(action: Mapping[str, Any]) -> tuple[float, float] | None:
    x, y = action.get("x"), action.get("y")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (x, y)):
        return None
    return float(x), float(y)


def _inside_half_open(box: Sequence[int | float], point: tuple[float, float]) -> bool:
    return box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3]


def reference_target(action: Mapping[str, Any], observation_nodes: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """Resolve the smallest visible UI node enclosing the reference point."""
    point = _point(action)
    if point is None:
        return None
    matches = [
        n
        for n in observation_nodes
        if n["box"][0] < n["box"][2] and n["box"][1] < n["box"][3] and _inside_half_open(n["box"], point)
    ]
    return min(
        matches,
        key=lambda n: (
            (n["box"][2] - n["box"][0]) * (n["box"][3] - n["box"][1]),
            tuple(n["box"]),
            str(n.get("uid", n.get("id", ""))),
        ),
        default=None,
    )


def match_same_type(
    prediction: Mapping[str, Any],
    reference: Mapping[str, Any],
    observation_nodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Strict raw-step matching without cross-type equivalences or fuzzy text thresholds."""
    kind = reference.get("action_type")
    if prediction.get("action_type") != kind:
        return {"correct": False, "reason": "action_type_mismatch"}
    if kind in ("click", "long_press"):
        predicted, target_point = _point(prediction), _point(reference)
        if predicted is None or target_point is None:
            return {"correct": False, "reason": "invalid_point"}
        target = reference_target(reference, observation_nodes)
        exact = predicted == target_point
        correct = exact or (target is not None and _inside_half_open(target["box"], predicted))
        return {
            "correct": bool(correct),
            "exact_point": exact,
            "reference_box": list(target["box"]) if target else None,
            "reason": "smallest_reference_box" if target else "no_reference_box_exact_only",
        }
    field = {"input_text": "text", "open_app": "app_name", "scroll": "direction"}.get(str(kind))
    if field:
        correct = isinstance(reference.get(field), str) and prediction.get(field) == reference[field]
        return {"correct": bool(correct), "reason": f"exact_{field}"}
    if kind in ("navigate_back", "navigate_home", "wait"):
        return {"correct": True, "reason": "action_type_match"}
    return {"correct": False, "reason": "unsupported_action"}


def score_step(
    prediction: Mapping[str, Any],
    reference: Mapping[str, Any],
    observation_nodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Score strict raw-step match plus documented Back/open-app UI label equivalences."""
    result = match_same_type(prediction, reference, observation_nodes)
    result["same_type_correct"] = result["correct"]
    if result["correct"]:
        return result

    def _labels(act: Mapping[str, Any]) -> set[str]:
        target = reference_target(act, observation_nodes)
        if target is None:
            return set()
        return {
            str(target.get(k, "")).strip().casefold()
            for k in ("text", "description", "hint")
            if str(target.get(k, "")).strip()
        }

    a, b = prediction.get("action_type"), reference.get("action_type")
    if {a, b} == {"click", "navigate_back"}:
        click = prediction if a == "click" else reference
        if _labels(click) & {"back", "navigate back", "navigate up"}:
            result.update(correct=True, reason="back_button_equivalence")
    elif {a, b} == {"click", "open_app"}:
        click = prediction if a == "click" else reference
        app = reference if a == "click" else prediction
        name = str(app.get("app_name", "")).strip().casefold()
        if name and name in _labels(click):
            result.update(correct=True, reason="app_label_equivalence")
    return result


def text_f1(predicted: Any, reference: Any) -> float:
    """Case-insensitive whitespace-token set F1 (UI-AGILE / MobileRL convention)."""
    if not isinstance(predicted, str) or not isinstance(reference, str):
        return 0.0
    a, b = set(predicted.lower().split()), set(reference.lower().split())
    if not a and not b:
        return 1.0
    return 2.0 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


def _contains_box(box: Any, reference: Mapping[str, Any], *, closed: bool = True) -> bool:
    pt = _point(reference)
    if pt is None or not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
        return False
    l, t, r, b = box
    x, y = pt
    if l >= r or t >= b:
        return False
    return (l <= x <= r and t <= y <= b) if closed else (l <= x < r and t <= y < b)


def score_mobilerl(
    prediction: Mapping[str, Any],
    reference: Mapping[str, Any],
    selected_choice: Mapping[str, Any],
    *,
    technical_error: bool = False,
    app_f1: bool = False,
    closed_box: bool = True,
) -> dict[str, Any]:
    """MobileRL Table-8 AndroidControl step scoring rule."""
    if technical_error:
        return {"correct": False, "reason": "technical_error"}
    kind = reference["action_type"]
    if prediction.get("action_type") != kind:
        return {"correct": False, "reason": "action_type_mismatch"}
    if kind in ("click", "long_press"):
        return {
            "correct": _contains_box(selected_choice.get("box"), reference, closed=closed_box),
            "reason": "gt_point_inside_selected_box",
        }
    if kind == "input_text" or (kind == "open_app" and app_f1):
        field = "text" if kind == "input_text" else "app_name"
        f1 = text_f1(prediction.get(field), reference.get(field))
        return {
            "correct": f1 > 0.5,
            "reason": "set_token_f1",
            "f1": f1,
        }
    if kind in ("scroll", "open_app"):
        field = "direction" if kind == "scroll" else "app_name"
        return {
            "correct": isinstance(reference.get(field), str) and prediction.get(field) == reference[field],
            "reason": f"exact_{field}",
        }
    if kind in ("navigate_home", "navigate_back", "wait"):
        return {"correct": True, "reason": "action_type_match"}
    raise ValueError(f"Unsupported AndroidControl reference action: {kind!r}")


def summarize_android_control(records: Sequence[Mapping[str, Any]], expected: int | None = None) -> dict[str, Any]:
    """Aggregate overall, per-action, and OOD sub-split step accuracies."""
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for rec in records:
        ref = rec["reference"]
        pred = rec.get("prediction") or {}
        err = bool(rec.get("error"))
        type_ok = (not err) and (pred.get("action_type") == ref.get("action_type"))
        strict_ok = bool(rec.get("strict_score", {}).get("same_type_correct"))
        relaxed_ok = bool(rec.get("strict_score", {}).get("correct"))
        mrl_ok = bool(rec.get("mobilerl_f1_gt_score", rec.get("mobilerl_score", {})).get("correct"))

        keys = ["all", f"action:{ref['action_type']}"] + [f"split:{s}" for s in (rec.get("subsplits") or [])]
        for k in keys:
            g = groups[k]
            g["count"] += 1
            g["technical_errors"] += int(err)
            g["type_correct"] += int(type_ok)
            g["strict_same_type_correct"] += int(strict_ok)
            g["strict_relaxed_correct"] += int(relaxed_ok)
            g["mobilerl_correct"] += int(mrl_ok)
            g["mobilerl_f1_gt_correct"] += int(mrl_ok)
            h_info = rec.get("helper")
            if isinstance(h_info, Mapping):
                skipped = bool(h_info.get("skipped", False))
                failed_h = bool(h_info.get("failed", False))
                attempted = bool(h_info.get("attempted", not skipped))
                g["helper_calls"] += int(attempted)
                g["helper_attempts"] += int(attempted)
                g["helper_succeeded"] += int(attempted and not failed_h)
                g["helper_failed"] += int(attempted and failed_h)
                g["helper_skipped"] += int(skipped)

    formatted_groups: dict[str, dict[str, Any]] = {}
    metric_keys = (
        "type_correct",
        "strict_same_type_correct",
        "strict_relaxed_correct",
        "mobilerl_correct",
        "mobilerl_f1_gt_correct",
    )
    for k, g in sorted(groups.items()):
        n = g["count"]
        formatted_groups[k] = dict(g) | {
            f"{m}_percent": round(100.0 * g[m] / n, 2) if n else None for m in metric_keys
        }

    ood_splits = ("split:app_unseen", "split:task_unseen", "split:category_unseen")
    ood_mean = None
    if all(s in formatted_groups and formatted_groups[s]["count"] > 0 for s in ood_splits):
        ood_mean = round(sum(formatted_groups[s]["mobilerl_correct_percent"] for s in ood_splits) / 3.0, 2)

    total = len(records)
    target_expected = expected if expected is not None else total
    tech_errors = int(formatted_groups.get("all", {}).get("technical_errors", 0))
    succeeded = total - tech_errors
    return {
        "completed": total,
        "processed": total,
        "succeeded": succeeded,
        "failed": tech_errors,
        "technical_errors": tech_errors,
        "expected": target_expected,
        "complete": (total == target_expected) and (tech_errors == 0),
        "overall_mobilerl_percent": formatted_groups.get("all", {}).get("mobilerl_correct_percent"),
        "overall_type_accuracy_percent": formatted_groups.get("all", {}).get("type_correct_percent"),
        "overall_strict_percent": formatted_groups.get("all", {}).get("strict_same_type_correct_percent"),
        "ood_mean_mobilerl_percent": ood_mean,
        "groups": formatted_groups,
    }
