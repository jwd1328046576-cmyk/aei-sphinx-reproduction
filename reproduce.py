#!/usr/bin/env python3
"""Recompute Tables 11 and 12 and the rankings from the archived data."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "algorithms"))

from numeric_metrics import ALTERNATIVES, CORE, alpha, common_cl, defuzz, fcm_state, matrix, ranking
from run_mechanisms import run_suite

ADAPTED = "FCM feedback (adapted)"
TABLE_11_HEADER = ["Method", "Rounds", "Native metric", "Native stop value",
                   "Common member CL", "Cumulative adjustment", "Extra calls"]
TABLE_12_HEADER = ["Criterion", "Assessor", "Centralized", "Bilateral", "Hierarchical", ADAPTED]
RANKING_HEADER = ["Method", "SPX_A1 on 0-10", "SPX_A2 on 0-10", "Ranking"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def verify_inputs():
    manifest = read_json(ROOT / "manifest_sha256.json")
    for name, expected in manifest["files"].items():
        path = ROOT / name
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Archive checksum mismatch: {name}")


def compute():
    panel_history = read_json(DATA / "panels.json")
    if tuple(panel_history["criterion_order"]) != CORE or tuple(panel_history["alternative_order"]) != ALTERNATIVES:
        raise ValueError("Unexpected criterion or alternative order.")

    config = read_json(DATA / "configuration.json")
    q = np.asarray(read_json(DATA / "reviewed_eqr.json")["values"])
    cw = np.asarray(config["criterion_weights"])
    panels = panel_history["rounds"]
    numeric = [matrix([{"job": {"agent": role}, "parsed": item} for role, item in panel.items()])
               for panel in panels]
    x, confidence = numeric[0]
    weights, _ = alpha(confidence, q, config, "reviewed_eqr7")

    runs = run_suite(x, weights, np.asarray(config["kappa"]), np.asarray(config["groups"]),
                     config["round_limit_per_stage"])
    centers = {}
    table_11 = []
    for method, run in runs.items():
        final = run["states"][-1]
        summary = run["summary"]
        centers[method] = np.asarray(final["decision_center"])
        metric = "Representative CL" if method == "Hierarchical" else "CL"
        table_11.append([
            method, summary["rounds"], metric, f"{summary['stopping_CL']:.6f}",
            f"{common_cl(final['preferences']):.6f}", f"{summary['CPA']:.6f}", 0,
        ])

    with (DATA / "event_ledger.csv").open(encoding="utf-8", newline="") as handle:
        ledger = list(csv.DictReader(handle))
    counts = Counter(event["phase"] for event in ledger)
    if counts["initial"] != len(x) or any(event["status"] != "VALID_COMPLETE" for event in ledger):
        raise ValueError("Unexpected archive completion statuses or initial call count.")

    fcm = [fcm_state(panel, config["fcm_tau"]) for panel in panels]
    for number, previous in enumerate(fcm[:-1], start=1):
        expected = Counter((phase, role) for phase in ("feedback", "revision") for role in previous["targets"])
        actual = Counter((event["phase"], event["virtual_role"]) for event in ledger
                         if int(event["round"]) == number and event["phase"] in ("feedback", "revision"))
        if expected != actual:
            raise ValueError(f"FCM target roles and archived events differ for round {number}.")
    rounds = len(panels) - 1
    if rounds != config["fcm_max_rounds"] or fcm[-1]["native_cr"] >= config["fcm_native_cr_threshold"]:
        raise ValueError("The recorded feedback-stop condition does not reproduce.")
    last = numeric[-1][0]
    centers[ADAPTED] = last.mean(axis=0)
    cpa = sum(float(np.abs(b[0] - a[0]).mean()) for a, b in zip(numeric[:-1], numeric[1:]))
    table_11.append([
        ADAPTED, rounds, "cr", f"{fcm[-1]['native_cr']:.6f}", f"{common_cl(last):.6f}",
        f"{cpa:.6f}", counts["feedback"] + counts["revision"],
    ])

    scores = {name: 10 * defuzz(center) for name, center in centers.items()}
    assessor = read_json(DATA / "assessor_scores.json")
    human = np.asarray([assessor["score_by_alternative"][a] for a in ALTERNATIVES])
    labels = read_json(DATA / "criterion_labels.json")
    table_12 = [
        [labels[c], f"{human[1,i] - human[0,i]:.2f}",
         *(f"{score[1,i] - score[0,i]:.3f}" for score in scores.values())]
        for i, c in enumerate(CORE)
    ]
    summaries = []
    for name, score in [*scores.items(), ("Independent assessor", human)]:
        utility = score @ cw
        order = ranking(utility / 10)
        if name == "Independent assessor" and order[0] != assessor["declared_first_choice"]:
            raise ValueError("The assessor's mean ranking differs from the recorded first choice.")
        summaries.append([name, *(f"{value:.6f}" for value in utility), " > ".join(order)])

    return {
        "table_11.csv": (TABLE_11_HEADER, table_11),
        "table_12.csv": (TABLE_12_HEADER, table_12),
        "rankings.csv": (RANKING_HEADER, summaries),
    }, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="Output directory for the computed CSV files.")
    args = parser.parse_args()
    verify_inputs()
    tables, counts = compute()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (header, rows) in tables.items():
        result = args.out / name
        write_csv(result, header, rows)
        expected = read_csv(ROOT / "expected" / name)
        actual = read_csv(result)
        if actual != expected:
            for number, (left, right) in enumerate(zip(actual, expected), start=1):
                if left != right:
                    raise SystemExit(f"{name}, row {number}: expected {right}, computed {left}")
            raise SystemExit(f"{name}: expected {len(expected)} rows, computed {len(actual)}")
    verification = {
        "matching_outputs": list(tables),
        "table_11_data_rows": len(tables["table_11.csv"][1]),
        "table_12_data_rows": len(tables["table_12.csv"][1]),
        "ranking_rows": len(tables["rankings.csv"][1]),
        "archived_model_events": dict(counts),
        "model_calls_during_reproduction": 0,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    (args.out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print("Verified Table 11, Table 12 and rankings. Model calls during reproduction: 0.")


if __name__ == "__main__":
    main()
