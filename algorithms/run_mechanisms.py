"""Run the three manuscript mechanisms on frozen inputs and shared subsets."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from central_rules import simulate


THRESHOLD = 0.98


def global_state(preferences, weights, *, phase, operative_cl=None, decision_center=None):
    center = np.tensordot(weights, preferences, axes=(0, 0))
    distances = np.abs(preferences - center).mean(axis=(1, 2, 3))
    cl = float(1 - weights @ distances)
    return {
        "phase": phase,
        "CL": cl,
        "operative_CL": cl if operative_cl is None else float(operative_cl),
        "weights": weights.tolist(),
        "preferences": preferences.tolist(),
        "individual_center": center.tolist(),
        "decision_center": center.tolist() if decision_center is None else np.asarray(decision_center).tolist(),
    }


def summarize(states, *, actors, representative_actors=0):
    final = states[-1]
    rounds = len(states) - 1
    weights = np.asarray(final["weights"])
    center = np.asarray(final["decision_center"])
    scores = ((center[..., 0] + 2 * center[..., 1] + center[..., 2]) / 4).mean(axis=1)
    pa = []
    wm = []
    for old, new in zip(states[:-1], states[1:]):
        pa.append(float(np.abs(np.asarray(new["preferences"]) - np.asarray(old["preferences"])).mean()))
        wm.append(float(np.abs(np.asarray(new["weights"]) - np.asarray(old["weights"])).sum()))
    return {
        "rounds": rounds,
        "initial_global_CL": states[0]["CL"],
        "final_global_CL": final["CL"],
        "stopping_CL": final["operative_CL"],
        "operative_threshold_reached": final["operative_CL"] >= THRESHOLD,
        "global_threshold_reached": final["CL"] >= THRESHOLD,
        "global_first_hit": next((r for r, state in enumerate(states) if state["CL"] >= THRESHOLD), None),
        "CL_at_original_50_limit": states[min(50, rounds)]["CL"],
        "global_gain_per_round": (final["CL"] - states[0]["CL"]) / rounds if rounds else 0.0,
        "CPA": sum(pa),
        "mean_PA": float(np.mean(pa)) if pa else 0.0,
        "max_PA": max(pa, default=0.0),
        "CWM": sum(wm),
        "mean_WM": float(np.mean(wm)) if wm else 0.0,
        "weight_CV": float(weights.std() / weights.mean()),
        "CL_decreases": sum(new["CL"] < old["CL"] - 1e-12 for old, new in zip(states[:-1], states[1:])),
        "scores": scores.tolist(),
        "ranking": [f"A{i + 1}" for i in np.argsort(-scores)],
        "member_preference_updates": actors,
        "representative_preference_updates": representative_actors,
    }


def run_central(preferences, alphas, kappa, horizon):
    _, rows = simulate(preferences, alphas, kappa, horizon=horizon, keep_states=True)
    states = [
        global_state(np.asarray(r["preferences"]), np.asarray(r["weights"]), phase="global")
        for r in rows
    ]
    return {"summary": summarize(states, actors=len(alphas) * (len(states) - 1)), "states": states}


def pair_steps(cell_distances, kappa_pair):
    total = float(cell_distances.sum())
    shares = np.zeros_like(cell_distances) if total == 0 else cell_distances / total
    bounds = kappa_pair[:, None, None] * shares
    return bounds / np.maximum(1.0, bounds.sum(axis=0))[None, ...]


def run_bilateral(preferences, alphas, kappa, horizon, gamma=0.6, lam=2.0, nu=1.0):
    preferences = preferences.copy()
    alphas = alphas.copy()
    n = len(alphas)
    pair_i, pair_j = np.triu_indices(n, 1)
    states = []
    pair_history = []
    for t in range(horizon + 1):
        weights = alphas / alphas.sum()
        state = global_state(preferences, weights, phase="pairwise")
        state["alphas"] = alphas.tolist()
        states.append(state)
        if state["CL"] >= THRESHOLD or t == horizon:
            break
        differences = np.abs(preferences[pair_i] - preferences[pair_j])
        selected = int(np.argmax(differences.mean(axis=(1, 2, 3))))
        idx = np.array([pair_i[selected], pair_j[selected]])
        old_pair = preferences[idx].copy()
        cell_distance = differences[selected].mean(axis=-1)
        steps = pair_steps(cell_distance, kappa[idx])
        new_pair = (1 - steps[..., None]) * old_pair + steps[..., None] * old_pair[::-1]
        post_distance = np.abs(new_pair[0] - new_pair[1]).mean(axis=-1)
        np.testing.assert_allclose(post_distance, (1 - steps.sum(axis=0)) * cell_distance, atol=1e-12, rtol=0)
        local_consistency = float(1 - post_distance.mean())
        stability = 1 - np.abs(new_pair - old_pair).mean(axis=(1, 2, 3))
        intensity = local_consistency**lam * stability**nu
        next_alphas = (1 - gamma) * alphas[idx] + gamma * intensity
        preferences[idx] = new_pair
        alphas[idx] = next_alphas
        if alphas.sum() <= 0:
            raise ValueError("The pair update produced an undefined zero total weight")
        pair_history.append({
            "t": t, "pair_indices": idx.tolist(),
            "pre_pair_CL": float(1 - cell_distance.mean()), "post_pair_CL": local_consistency,
            "steps": steps.tolist(), "stability": stability.tolist(),
        })
    return {
        "summary": summarize(states, actors=2 * (len(states) - 1)),
        "states": states,
        "pair_history": pair_history,
    }


def run_hierarchical(preferences, alphas, kappa, groups, horizon):
    group_ids = sorted(set(groups))
    members = [np.flatnonzero(groups == group) for group in group_ids]
    masses = np.array([alphas[idx].sum() for idx in members])
    group_kappa = np.array([kappa[idx].mean() for idx in members])
    local_runs = []
    for idx in members:
        _, local = simulate(preferences[idx], alphas[idx], kappa[idx], horizon=horizon, keep_states=True)
        local_runs.append(local)
    max_local = max(len(rows) - 1 for rows in local_runs)
    states = []
    for t in range(max_local + 1):
        assembled = preferences.copy()
        weights = np.zeros(len(alphas))
        local_cls = []
        for idx, mass, rows in zip(members, masses, local_runs, strict=True):
            state = rows[min(t, len(rows) - 1)]
            assembled[idx] = state["preferences"]
            weights[idx] = mass / masses.sum() * np.asarray(state["weights"])
            local_cls.append(state["CL"])
        states.append(global_state(assembled, weights, phase="intra", operative_cl=min(local_cls)))
    local_summary = [
        {"group": int(group), "initial_CL": rows[0]["CL"], "final_CL": rows[-1]["CL"],
         "rounds": len(rows) - 1, "threshold_reached": rows[-1]["CL"] >= THRESHOLD,
         "evidence_mass": float(mass), "representative_kappa": float(compromise)}
        for group, rows, mass, compromise in zip(group_ids, local_runs, masses, group_kappa, strict=True)
    ]
    actors = sum(len(idx) * (len(rows) - 1) for idx, rows in zip(members, local_runs, strict=True))
    if not all(item["threshold_reached"] for item in local_summary):
        return {"summary": summarize(states, actors=actors), "states": states, "local_summary": local_summary,
                "inter_states": [], "status": "intra_round_limit"}

    representatives = np.array([rows[-1]["center"] for rows in local_runs])
    _, inter = simulate(representatives, masses, group_kappa, horizon=horizon, keep_states=True)
    frozen_members = np.asarray(states[-1]["preferences"])
    inter_states = []
    for t, top in enumerate(inter):
        weights = np.zeros(len(alphas))
        for g, idx, rows in zip(range(len(members)), members, local_runs, strict=True):
            weights[idx] = top["weights"][g] * np.asarray(rows[-1]["weights"])
        state = global_state(
            frozen_members, weights, phase="inter",
            operative_cl=top["CL"], decision_center=top["center"],
        )
        inter_states.append({
            "t": t, "representative_CL": top["CL"], "individual_global_CL": state["CL"],
            "representatives": top["preferences"], "group_weights": top["weights"],
        })
        if t == 0:
            states[-1]["operative_CL"] = top["CL"]
            states[-1]["decision_center"] = top["center"]
        else:
            states.append(state)
    summary = summarize(states, actors=actors, representative_actors=len(members) * (len(inter) - 1))
    summary["intra_parallel_rounds"] = max_local
    summary["inter_rounds"] = len(inter) - 1
    summary["representative_CPA"] = sum(row["preference_movement"] / len(members) for row in inter)
    summary["decision_individual_center_max_difference"] = float(
        np.abs(np.asarray(states[-1]["decision_center"]) - np.asarray(states[-1]["individual_center"])).max()
    )
    return {"summary": summary, "states": states, "local_summary": local_summary, "local_histories": local_runs,
            "inter_states": inter_states, "status": "completed"}


def run_suite(preferences, alphas, kappa, groups, horizon):
    runs = {
        "Centralized": run_central(preferences, alphas, kappa, horizon),
        "Bilateral": run_bilateral(preferences, alphas, kappa, horizon),
        "Hierarchical": run_hierarchical(preferences, alphas, kappa, groups, horizon),
    }
    for name, run in runs.items():
        for state in run["states"]:
            w = np.asarray(state["weights"])
            x = np.asarray(state["preferences"])
            assert np.isfinite(x).all() and np.isfinite(w).all(), name
            assert np.all(w >= 0) and abs(w.sum() - 1) < 1e-12, name
            assert x.min() >= -1e-12 and x.max() <= 1 + 1e-12, name
            assert np.diff(x, axis=-1).min() >= -1e-12, name
    starts = [run["states"][0] for run in runs.values()]
    for state in starts[1:]:
        np.testing.assert_allclose(state["weights"], starts[0]["weights"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(state["preferences"], starts[0]["preferences"], atol=1e-12, rtol=0)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=Path(__file__).with_name("central_case.json"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--round-limit", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    case = json.loads(args.case.read_text(encoding="utf-8"))
    x = np.asarray(case["preferences"])
    alphas = np.asarray(case["initial_alphas"])
    kappa = np.asarray(case["kappa"])
    groups = np.repeat(np.arange(1, 5), 5)
    args.out.mkdir(parents=True, exist_ok=True)
    runs = run_suite(x, alphas, kappa, groups, args.round_limit)
    (args.out / "main_runs.json").write_text(json.dumps(runs, indent=2) + "\n")
    for name, run in runs.items():
        print(name, json.dumps(run["summary"]))

    random = np.random.default_rng(args.seed)
    scale_rows = []
    samples = []
    for n in (8, 12, 16, 20):
        for replicate in range(1 if n == 20 else 10):
            idx = np.arange(20) if n == 20 else np.concatenate([
                np.sort(random.choice(np.flatnonzero(groups == g), n // 4, replace=False))
                for g in range(1, 5)
            ])
            subset = runs if n == 20 else run_suite(x[idx], alphas[idx], kappa[idx], groups[idx], args.round_limit)
            samples.append({"n": n, "replicate": replicate, "agents": [case["agents"][i] for i in idx]})
            for name, run in subset.items():
                scale_rows.append({"n": n, "replicate": replicate, "mechanism": name, **run["summary"]})
    # Heterogeneous summaries have additional hierarchical fields.
    columns = list(dict.fromkeys(key for row in scale_rows for key in row))
    with (args.out / "scale_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(scale_rows)
    (args.out / "sample_plan.json").write_text(json.dumps({"seed": args.seed, "samples": samples}, indent=2) + "\n")
    protocol = {
        "threshold": THRESHOLD, "round_limit_per_stage": args.round_limit,
        "lambda": 2.0, "nu": 1.0, "gamma": 0.6,
        "bilateral_optimizer": "proportional allocation if the two cell bounds sum above one",
        "pair_ties": "first unordered pair in ascending original agent order",
        "group_initial_mass": "sum of original member initial alpha coefficients",
        "group_compromise": "arithmetic mean of member kappa",
        "inter_stage": "coordinate representatives with frozen local member states and within-group weights",
        "individual_weights_in_inter_stage": "current group weight times final within-group weight",
        "hierarchical_ranking": "aggregate of final representative matrices",
        "sampling": f"shared stratified subsets, seed {args.seed}, 10 at n=8/12/16 and one full baseline",
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()
