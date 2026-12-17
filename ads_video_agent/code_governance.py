"""Phase 2 L4 Closed-Loop Governance: AST Parameterization (M14), Patch Regression (M15),
Refinement Tuning Step Size (M16), and Early-Stop Handoff Policy (M17).

Pure Python stdlib + metrics_config (zero third-party dependencies).
"""

from __future__ import annotations

import ast
import difflib
import statistics
from typing import Any

from . import metrics_config

_PARAM_DICT_NAMES = {"SCENE_PARAMS", "PARAMS", "CONFIG"}
_BOILERPLATE_NUMBERS = {0, 1, -1, 2, 0.0, 1.0, -1.0}


def _extract_number(node: ast.AST) -> float | None:
    """Return numeric value for int/float Constant or UnaryOp(+/-, Constant), excluding bool."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, (int, float)):
            return float(node.value)
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _extract_number(node.operand)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    return None


def _collect_numeric_leaves(node: ast.AST, prefix: str, out: dict[str, float]) -> int:
    """Recursively collect numeric leaves inside a named value (scalar, tuple, list, dict)."""
    val = _extract_number(node)
    if val is not None:
        out[prefix] = val
        return 1
    if isinstance(node, (ast.Tuple, ast.List)):
        count = 0
        for idx, elt in enumerate(node.elts):
            count += _collect_numeric_leaves(elt, f"{prefix}.{idx}", out)
        return count
    if isinstance(node, ast.Dict):
        count = 0
        for k_node, v_node in zip(node.keys, node.values):
            if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                key_label = k_node.value
            else:
                key_label = "k"
            count += _collect_numeric_leaves(v_node, f"{prefix}.{key_label}", out)
        return count
    return 0


def _target_name(target: ast.AST) -> str | None:
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        base = _target_name(target.value)
        return f"{base}.{target.attr}" if base else target.attr
    if isinstance(target, ast.Subscript):
        base = _target_name(target.value)
        if isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, str):
            return f"{base}[{target.slice.value}]" if base else target.slice.value
        return base
    return None


def extract_named_numeric_map(script: str) -> dict[str, float]:
    """Extract a canonical map of named numeric parameters from a Python scene script."""
    try:
        tree = ast.parse(script)
    except SyntaxError:
        return {}

    params: dict[str, float] = {}

    def _visit_block(stmts: list[ast.stmt], scope: str) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    tname = _target_name(tgt)
                    if not tname:
                        continue
                    key = f"{scope}.{tname}" if scope else tname
                    _collect_numeric_leaves(stmt.value, key, params)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                tname = _target_name(stmt.target)
                if tname:
                    key = f"{scope}.{tname}" if scope else tname
                    _collect_numeric_leaves(stmt.value, key, params)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_scope = f"{scope}.{stmt.name}" if scope else stmt.name
                args = stmt.args
                pos_args = list(args.posonlyargs) + list(args.args)
                default_offset = len(pos_args) - len(args.defaults)
                for idx, d_node in enumerate(args.defaults):
                    arg_name = pos_args[default_offset + idx].arg
                    _collect_numeric_leaves(d_node, f"{fn_scope}.default.{arg_name}", params)
                for kw_arg, d_node in zip(args.kwonlyargs, args.kw_defaults):
                    if d_node is not None:
                        _collect_numeric_leaves(d_node, f"{fn_scope}.default.{kw_arg.arg}", params)
                _visit_block(stmt.body, fn_scope)
            elif isinstance(stmt, ast.ClassDef):
                cls_scope = f"{scope}.{stmt.name}" if scope else stmt.name
                _visit_block(stmt.body, cls_scope)
            else:
                for child_body_attr in ("body", "orelse", "finalbody"):
                    child_body = getattr(stmt, child_body_attr, None)
                    if isinstance(child_body, list):
                        _visit_block(child_body, scope)

        # Also extract keyword arguments in calls within this scope
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call):
                    call_name = _target_name(sub.func) or "call"
                    short_call = call_name.split(".")[-1]
                    for kw in sub.keywords:
                        if kw.arg:
                            key = (
                                f"{scope}.{short_call}.{kw.arg}"
                                if scope
                                else f"{short_call}.{kw.arg}"
                            )
                            _collect_numeric_leaves(kw.value, key, params)

    _visit_block(tree.body, "")
    return params


def analyze_parameterization(
    script: str,
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """M14: Compute named numeric parameter ratio & SCENE_PARAMS presence via Python AST."""
    target_min = float(
        metrics_config.get_metric_gate("M14_named_numeric_param_ratio_min", 0.7, config=config)
    )
    try:
        tree = ast.parse(script)
    except SyntaxError as exc:
        return {
            "syntax_valid": False,
            "error": str(exc),
            "has_scene_params": False,
            "scene_params_count": 0,
            "named_numeric_params": 0,
            "magic_numeric_literals": 0,
            "named_numeric_param_ratio": 0.0,
            "target_min": target_min,
            "passed": False,
        }

    has_scene_params = False
    scene_params_count = 0
    named_node_ids: set[int] = set()
    ignored_node_ids: set[int] = set()

    def _mark_numeric_subtree(node: ast.AST, target_set: set[int]) -> int:
        val = _extract_number(node)
        if val is not None:
            target_set.add(id(node))
            if isinstance(node, ast.UnaryOp):
                target_set.add(id(node.operand))
            return 1
        if isinstance(node, (ast.Tuple, ast.List)):
            return sum(_mark_numeric_subtree(e, target_set) for e in node.elts)
        if isinstance(node, ast.Dict):
            total = 0
            for k_n, v_n in zip(node.keys, node.values):
                if isinstance(k_n, ast.Constant) and isinstance(k_n.value, str):
                    total += _mark_numeric_subtree(v_n, target_set)
            return total
        return 0

    # Check top-level SCENE_PARAMS / PARAMS / CONFIG dicts and module constants
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and tgt.id in _PARAM_DICT_NAMES:
                    if isinstance(stmt.value, ast.Dict):
                        has_scene_params = True
                        scene_params_count += _mark_numeric_subtree(stmt.value, named_node_ids)
                elif isinstance(tgt, ast.Name) and tgt.id.isupper():
                    scene_params_count += _mark_numeric_subtree(stmt.value, named_node_ids)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            if isinstance(stmt.target, ast.Name) and stmt.target.id in _PARAM_DICT_NAMES:
                if isinstance(stmt.value, ast.Dict):
                    has_scene_params = True
                    scene_params_count += _mark_numeric_subtree(stmt.value, named_node_ids)
            elif isinstance(stmt.target, ast.Name) and stmt.target.id.isupper():
                scene_params_count += _mark_numeric_subtree(stmt.value, named_node_ids)

    # Walk full AST to mark all named numeric contexts & subscript indices
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            _mark_numeric_subtree(node.value, named_node_ids)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            _mark_numeric_subtree(node.value, named_node_ids)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d_node in node.args.defaults:
                _mark_numeric_subtree(d_node, named_node_ids)
            for d_node in node.args.kw_defaults:
                if d_node is not None:
                    _mark_numeric_subtree(d_node, named_node_ids)
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg is not None:
                    _mark_numeric_subtree(kw.value, named_node_ids)
        elif isinstance(node, ast.Dict):
            for k_n, v_n in zip(node.keys, node.values):
                if isinstance(k_n, ast.Constant) and isinstance(k_n.value, str):
                    _mark_numeric_subtree(v_n, named_node_ids)
        elif isinstance(node, ast.Subscript):
            # Ignore numeric index slices like arr[0], bounds[2]
            for sub in ast.walk(node.slice):
                if _extract_number(sub) is not None:
                    ignored_node_ids.add(id(sub))
                    if isinstance(sub, ast.UnaryOp):
                        ignored_node_ids.add(id(sub.operand))

    # Count all numeric literals across AST, distinguishing named vs magic
    named_count = 0
    magic_count = 0
    unary_operands: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            if _extract_number(node.operand) is not None:
                unary_operands.add(id(node.operand))

    for node in ast.walk(tree):
        if id(node) in unary_operands:
            continue
        val = _extract_number(node)
        if val is None:
            continue
        if id(node) in named_node_ids:
            named_count += 1
        elif id(node) in ignored_node_ids:
            continue
        elif val in _BOILERPLATE_NUMBERS:
            continue
        else:
            magic_count += 1

    denom = named_count + magic_count
    ratio = round(named_count / denom, 3) if denom > 0 else 1.0
    return {
        "syntax_valid": True,
        "has_scene_params": has_scene_params,
        "scene_params_count": scene_params_count,
        "named_numeric_params": named_count,
        "magic_numeric_literals": magic_count,
        "named_numeric_param_ratio": ratio,
        "target_min": target_min,
        "passed": bool(ratio >= target_min),
    }


def analyze_refinement_step(
    prev_script: str,
    new_script: str,
    diff_text: str | None = None,
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """M16: Compute median numeric parameter tuning step size (%) & line diff locality."""
    gates = metrics_config.get_core_gates(config)
    step_range = gates.get("M16_refinement_median_step_size_pct_range", [10.0, 25.0])
    lo_pct = float(step_range[0]) if isinstance(step_range, list) and len(step_range) >= 2 else 10.0
    hi_pct = float(step_range[1]) if isinstance(step_range, list) and len(step_range) >= 2 else 25.0
    max_diff_ratio = float(gates.get("M16_patch_line_diff_ratio_max", 0.4))

    prev_map = extract_named_numeric_map(prev_script)
    new_map = extract_named_numeric_map(new_script)

    changed_params: list[dict[str, Any]] = []
    steps: list[float] = []
    for key in sorted(set(prev_map.keys()) & set(new_map.keys())):
        old_v = prev_map[key]
        new_v = new_map[key]
        if abs(new_v - old_v) <= 1e-9:
            continue
        step_pct = min(1000.0, abs(new_v - old_v) / max(abs(old_v), 1e-6) * 100.0)
        steps.append(step_pct)
        if len(changed_params) < 25:
            changed_params.append(
                {
                    "name": key,
                    "old": round(old_v, 6),
                    "new": round(new_v, 6),
                    "step_pct": round(step_pct, 2),
                }
            )

    median_step: float | None = round(statistics.median(steps), 2) if steps else None

    if diff_text is None:
        diff_text = "".join(
            difflib.unified_diff(
                prev_script.splitlines(keepends=True),
                new_script.splitlines(keepends=True),
                fromfile="prev/scene.py",
                tofile="new/scene.py",
            )
        )

    changed_lines = 0
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith(("+", "-")):
            changed_lines += 1
    denom_lines = max(1, len(new_script.splitlines()))
    diff_ratio = round(changed_lines / denom_lines, 4)

    in_target = (
        bool(lo_pct <= median_step <= hi_pct) if median_step is not None else None
    )
    coarse_jump = bool(median_step is not None and median_step > hi_pct)
    diff_locality_ok = bool(diff_ratio <= max_diff_ratio)

    return {
        "changed_param_count": len(steps),
        "changed_params": changed_params,
        "median_step_size_pct": median_step,
        "target_step_range_pct": [lo_pct, hi_pct],
        "in_target_step_range": in_target,
        "coarse_jump_detected": coarse_jump,
        "line_diff_changed": changed_lines,
        "line_diff_ratio": diff_ratio,
        "max_diff_ratio": max_diff_ratio,
        "diff_locality_ok": diff_locality_ok,
    }


def _extract_gate_checks(telemetry: dict[str, Any] | None) -> dict[str, bool]:
    """Flatten boolean True/False checks from downstream_readiness and spec_gate."""
    flat: dict[str, bool] = {}
    if not isinstance(telemetry, dict):
        return flat
    dr = telemetry.get("downstream_readiness")
    if isinstance(dr, dict) and isinstance(dr.get("checks"), dict):
        for k, v in dr["checks"].items():
            if isinstance(v, bool):
                flat[f"readiness.{k}"] = v
    sg = telemetry.get("spec_gate")
    if isinstance(sg, dict) and isinstance(sg.get("checks"), dict):
        for k, v in sg["checks"].items():
            if isinstance(v, bool):
                flat[f"spec.{k}"] = v
    return flat


def compare_regression_gates(
    parent_rev: dict[str, Any],
    new_result: dict[str, Any],
) -> dict[str, Any]:
    """M15: Compare parent vs patched revision L1/L2/Spec gates to detect regressions."""
    parent_meta = parent_rev.get("meta") or {}
    parent_status = str(parent_meta.get("status") or "")
    new_status = str(new_result.get("status") or "")

    parent_checks = _extract_gate_checks(parent_rev.get("telemetry"))
    new_checks = _extract_gate_checks(new_result.get("telemetry"))

    previously_passed = [k for k, v in parent_checks.items() if v is True]
    regressed_checks: list[str] = []
    newly_passed_checks: list[str] = []

    if parent_status == "success" and new_status != "success":
        regressed_checks.append("execution_success")

    for k in previously_passed:
        new_val = new_checks.get(k)
        if new_val is False or (new_val is None and new_status != "success"):
            regressed_checks.append(k)

    for k, new_val in new_checks.items():
        if new_val is True and parent_checks.get(k) is False:
            newly_passed_checks.append(k)

    denom = len(previously_passed) + (1 if parent_status == "success" else 0)
    if denom > 0:
        reg_rate = round(len(regressed_checks) / denom, 4)
    else:
        reg_rate = 0.0

    return {
        "recheck_executed": True,
        "parent_revision": parent_rev.get("revision"),
        "parent_status": parent_status,
        "new_status": new_status,
        "previously_passed_count": len(previously_passed),
        "regressed_checks": regressed_checks,
        "newly_passed_checks": newly_passed_checks,
        "regression_failure_rate": reg_rate,
        "regression_detected": len(regressed_checks) > 0,
    }


def evaluate_early_stop_policy(
    *,
    evaluation_issues: list[Any],
    overall_score: float,
    passed: bool,
    critic_round: int,
    max_rounds: int,
    previous_scores: list[float],
    downstream_readiness: dict[str, Any] | None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """M17: Decide next_action, early-stop saturation, and downstream handoff routing."""
    gates = metrics_config.get_core_gates(config)
    min_delta = float(gates.get("M17_early_stop_min_score_delta", 0.25))
    patience = max(1, int(gates.get("M17_early_stop_patience_rounds", 2)))
    handoff_on_vp = bool(gates.get("M17_handoff_on_visual_prior_only_defects", True))

    def _get(item: Any, field: str, default: Any = None) -> Any:
        if isinstance(item, dict):
            return item.get(field, default)
        return getattr(item, field, default)

    structural_blocking = 0
    structural_total = 0
    visual_prior_total = 0
    vp_categories: set[str] = set()

    for issue in evaluation_issues:
        d_cls = str(_get(issue, "defect_class", "structural_code") or "structural_code")
        sev = str(_get(issue, "severity", "minor") or "minor")
        cat = str(_get(issue, "category", "") or "")
        if d_cls == "visual_prior_only":
            visual_prior_total += 1
            if cat:
                vp_categories.add(cat)
        else:
            structural_total += 1
            if sev in ("critical", "major"):
                structural_blocking += 1

    dr = downstream_readiness or {}
    if "overall_ready" in dr:
        l2_passed = bool(dr.get("overall_ready"))
    else:
        l2_passed = bool(dr.get("cycles_ready", False))

    score_history = [float(s) for s in previous_scores] + [float(overall_score)]
    score_delta_from_prev = (
        round(score_history[-1] - score_history[-2], 2) if len(score_history) >= 2 else None
    )

    def _pick_handoff_target() -> str:
        needs_cycles = bool(vp_categories & {"lighting", "materials", "reference_fidelity"})
        needs_i2v = bool(vp_categories & {"motion"})
        if needs_cycles and needs_i2v:
            return "cycles_and_i2v"
        if needs_i2v:
            return "generative_i2v"
        return "cycles_gpu"

    if passed:
        return {
            "next_action": "render_final",
            "early_stop_triggered": False,
            "early_stop_reason": None,
            "recommended_downstream_handoff": "none",
            "score_delta_from_prev": score_delta_from_prev,
            "structural_issue_count": structural_total,
            "visual_prior_issue_count": visual_prior_total,
        }

    if critic_round >= max_rounds:
        return {
            "next_action": "max_rounds_reached",
            "early_stop_triggered": False,
            "early_stop_reason": None,
            "recommended_downstream_handoff": _pick_handoff_target() if l2_passed else "none",
            "score_delta_from_prev": score_delta_from_prev,
            "structural_issue_count": structural_total,
            "visual_prior_issue_count": visual_prior_total,
        }

    # Trigger 1: L2 passed & zero blocking structural issues & remaining issues are visual_prior_only
    if handoff_on_vp and l2_passed and structural_blocking == 0 and visual_prior_total > 0:
        handoff = _pick_handoff_target()
        return {
            "next_action": "handoff_downstream_early_stop",
            "early_stop_triggered": True,
            "early_stop_reason": (
                "All L2 structural gates passed and remaining defects are visual_prior_only "
                f"({visual_prior_total} issue(s)); early-stopping code refinement and routing to {handoff}."
            ),
            "recommended_downstream_handoff": handoff,
            "score_delta_from_prev": score_delta_from_prev,
            "structural_issue_count": structural_total,
            "visual_prior_issue_count": visual_prior_total,
        }

    # Trigger 2: L2 passed & marginal score plateau over `patience` consecutive rounds
    if l2_passed and len(score_history) >= patience + 1:
        recent_deltas = [
            round(score_history[i] - score_history[i - 1], 4)
            for i in range(len(score_history) - patience, len(score_history))
        ]
        if all(d < min_delta for d in recent_deltas):
            handoff = _pick_handoff_target()
            return {
                "next_action": "handoff_downstream_early_stop",
                "early_stop_triggered": True,
                "early_stop_reason": (
                    f"Marginal score gain plateaued ({recent_deltas} < {min_delta} for {patience} "
                    f"consecutive rounds) with L2 gates passing; early-stopping and routing to {handoff}."
                ),
                "recommended_downstream_handoff": handoff,
                "score_delta_from_prev": score_delta_from_prev,
                "structural_issue_count": structural_total,
                "visual_prior_issue_count": visual_prior_total,
            }

    return {
        "next_action": "revise_and_repreview",
        "early_stop_triggered": False,
        "early_stop_reason": None,
        "recommended_downstream_handoff": "none",
        "score_delta_from_prev": score_delta_from_prev,
        "structural_issue_count": structural_total,
        "visual_prior_issue_count": visual_prior_total,
    }
