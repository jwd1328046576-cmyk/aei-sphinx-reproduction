"""Compare the archived and submitted centralized rules on a frozen case."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


THRESHOLD = 0.98
ROUND_LIMIT = 50
TOLERANCE = 1e-12
RUN_RULES = {
    "archived": ("archived", "archived"),
    "submitted_weights_only": ("archived", "submitted"),
    "submitted_preferences_only": ("submitted", "archived"),
    "submitted": ("submitted", "submitted"),
}


def simulate(
    initial_preferences,
    initial_alphas,
    kappa,
    preference_rule="submitted",
    weight_rule="submitted",
    *,
    gamma=0.6,
    lam=2.0,
    nu=1.0,
    threshold=THRESHOLD,
    horizon=ROUND_LIMIT,
    keep_states=False,
):
    """Record the initial state and up to horizon completed updates."""
    preferences = initial_preferences.copy()
    initial_weights = initial_alphas / initial_alphas.sum()
    weight_state = initial_alphas.copy() if weight_rule == "archived" else initial_weights
    prior_preferences = preferences
    prior_weights = initial_weights
    history = []
    fixed_reference_consensus = None
    max_budget_ratio = 0.0
    first_hit = None

    for t in range(horizon + 1):
        weights = weight_state
        if weight_rule == "archived":
            alphas = np.maximum(weight_state, 1e-12)
            weights = alphas / alphas.sum()
        center = np.tensordot(weights, preferences, axes=(0, 0))
        if weight_rule == "archived":
            center = np.sort(np.clip(center, 0, 1), axis=-1)
        cell_distance = np.abs(preferences - center).mean(axis=-1)
        divergences = cell_distance.mean(axis=(1, 2))
        movement = np.abs(preferences - prior_preferences).mean(axis=(1, 2, 3))
        cl = float(1 - np.sum(weights * divergences))
        span = float(np.ptp(preferences, axis=0).max())
        if cl >= THRESHOLD and first_hit is None:
            first_hit = t
        state = {
            "t": t,
            "CL": cl,
            "component_span": span,
            "preference_movement": float(movement.sum()),
            "weight_movement_l1": float(np.abs(weights - prior_weights).sum()),
            "weight_distance_from_uniform_l1": float(np.abs(weights - 1 / len(weights)).sum()),
            "weights": weights.tolist(),
            "fixed_reference_CL": fixed_reference_consensus,
        }
        if keep_states:
            state["preferences"] = preferences.tolist()
            state["center"] = center.tolist()
        history.append(state)
        if t == horizon or (threshold is not None and cl >= threshold):
            break

        if preference_rule == "archived":
            relative_distance = cell_distance / (divergences[:, None, None] + 1e-12)
            step = np.clip(kappa[:, None, None] * relative_distance**2, 0.0, 0.25)
        else:
            total_distance = cell_distance.sum(axis=(1, 2), keepdims=True)
            shares = np.divide(
                cell_distance, total_distance, out=np.zeros_like(cell_distance), where=total_distance > 0
            )
            step = kappa[:, None, None] * shares

        used_budget = step.sum(axis=(1, 2))
        positive_budget = kappa > 0
        if positive_budget.any():
            max_budget_ratio = max(max_budget_ratio, float((used_budget[positive_budget] / kappa[positive_budget]).max()))

        fixed_reference_consensus = cl + float(
            np.sum(weights * (step * cell_distance).mean(axis=(1, 2)))
        )
        performance = (1 - divergences) ** lam * (1 - movement) ** nu
        if weight_rule == "archived":
            positive_alpha = np.maximum(weight_state, 1e-8)
            target = positive_alpha * np.maximum(performance, 1e-8)
            target /= target.mean()
            weight_state = np.maximum((1 - gamma) * positive_alpha + gamma * target, 1e-8)
        else:
            target = performance / performance.sum()
            weight_state = (1 - gamma) * weights + gamma * target

        prior_preferences = preferences
        prior_weights = weights
        preferences = (1 - step[..., None]) * preferences + step[..., None] * center
        if preference_rule == "archived":
            preferences = np.sort(np.clip(preferences, 0, 1), axis=-1)

    changes = np.diff([state["CL"] for state in history])
    score = ((center[..., 0] + 2 * center[..., 1] + center[..., 2]) / 4).mean(axis=1)
    stats = {
        "rounds": history[-1]["t"],
        "first_round_at_0_98": first_hit,
        "initial_CL": history[0]["CL"],
        "final_CL": history[-1]["CL"],
        "CL_decreases": int(np.count_nonzero(changes < -TOLERANCE)),
        "smallest_CL_change": float(changes.min()) if changes.size else None,
        "initial_span": history[0]["component_span"],
        "final_span": history[-1]["component_span"],
        "cumulative_preference_movement": sum(s["preference_movement"] for s in history),
        "maximum_weight_move_l1": max(s["weight_movement_l1"] for s in history),
        "final_weight_CV": float(weights.std() / weights.mean()),
        "final_weight_distance_from_uniform_l1": history[-1]["weight_distance_from_uniform_l1"],
        "max_used_step_sum_over_kappa": max_budget_ratio,
        "alternative_scores": score.tolist(),
    }
    return stats, history


def validate_main_runs(runs, case):
    archived = runs["archived"]
    for candidate, reference in zip(archived["history"], case["archived_trace"], strict=True):
        if candidate["t"] != reference["t"]:
            raise ValueError("Archived round indices differ")
        np.testing.assert_allclose(candidate["CL"], reference["CL"], atol=TOLERANCE, rtol=0)
        np.testing.assert_allclose(candidate["weights"], reference["weights"], atol=TOLERANCE, rtol=0)
        np.testing.assert_allclose(candidate["preferences"], reference["preferences"], atol=TOLERANCE, rtol=0)
    for name, run in runs.items():
        for field in ("CL", "weights", "preferences"):
            np.testing.assert_allclose(run["history"][0][field], archived["history"][0][field], atol=TOLERANCE, rtol=0)
        if RUN_RULES[name][0] == "submitted":
            assert run["stats"]["max_used_step_sum_over_kappa"] <= 1 + TOLERANCE
        spans = [state["component_span"] for state in run["history"]]
        assert np.all(np.diff(spans) <= TOLERANCE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=Path(__file__).with_name("central_case.json"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    case = json.loads(args.case.read_text(encoding="utf-8"))
    preferences = np.array(case["preferences"], dtype=float)
    alphas = np.array(case["initial_alphas"], dtype=float)
    kappa = np.array(case["kappa"], dtype=float)
    args.out.mkdir(parents=True, exist_ok=True)

    main_runs = {}
    for name, (pref_rule, weight_rule) in RUN_RULES.items():
        stats, history = simulate(preferences, alphas, kappa, pref_rule, weight_rule, keep_states=True)
        order = np.argsort(-np.array(stats["alternative_scores"]))
        stats["ranking"] = [case["alternatives"][i] for i in order]
        main_runs[name] = {"stats": stats, "history": history}
    validate_main_runs(main_runs, case)
    (args.out / "central_runs.json").write_text(json.dumps(main_runs, indent=2) + "\n", encoding="utf-8")

    grid = []
    for scale in (0.0, 0.25, 0.5, 1.0):
        for gamma in (0.0, 0.3, 0.6, 1.0):
            for lam in (0.0, 2.0, 4.0):
                for nu in (0.0, 1.0, 2.0):
                    stats, _ = simulate(preferences, alphas, scale * kappa, gamma=gamma, lam=lam, nu=nu)
                    grid.append({"kappa_scale": scale, "gamma": gamma, "lambda": lam, "nu": nu, **stats})
    with (args.out / "sensitivity.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(grid[0]))
        writer.writeheader()
        writer.writerows(grid)

    _, extended = simulate(preferences, alphas, kappa, threshold=None, horizon=500)
    example_preferences = np.array([[[[0.1, 0.2, 0.3]]], [[[0.4, 0.5, 0.6]]]])
    _, example = simulate(
        example_preferences, np.array([0.6, 0.4]), np.array([0.01, 0.01]), threshold=None, horizon=400
    )
    checkpoints = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500)
    diagnostics = {
        "extended": [extended[t] for t in checkpoints],
        "two_agent_example": [example[t] for t in (0, 1, 2, 5, 10, 20, 50, 100, 200, 400)],
    }
    (args.out / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    for name, run in main_runs.items():
        stats = run["stats"]
        print(f"{name:29s}  t={stats['rounds']:2d}  CL={stats['final_CL']:.12f}  {' > '.join(stats['ranking'])}")


if __name__ == "__main__":
    main()
