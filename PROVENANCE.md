# Data and computation

The twenty virtual roles evaluated two alternatives on eight criteria for the retrospective Sphinx ERP case. The model feedback run used the `gpt-5.4-nano-2026-03-17` snapshot. The calculations start from the saved numerical outputs, including the accepted ratings after each of the two feedback rounds.

| Input | Use |
| --- | --- |
| `data/panels.json` | Accepted ratings and role self-confidence. Each triangular fuzzy number gives lower, modal, and upper values on a 0–10 scale. |
| `data/configuration.json` | Criterion weights, initial-weight settings, group assignments, and coordination limits |
| `data/reviewed_eqr.json` | Seven-dimensional evidence-quality scores from the shared AI-assisted review |
| `data/assessor_scores.json` | De-identified scores for the two alternatives and the practitioner's stated first choice |
| `data/event_ledger.csv` | Phase, round, virtual role, and completion status for the 20 initial requests and 26 feedback and revision requests |
| `expected/` | Reference outputs used to check the reproduced tables and rankings |

Table 11 reports each method's own stopping measure and a common member-level consensus measure. Table 12 reports scores for SPX A2 minus SPX A1 on the original 0–10 scale. The practitioner assessment provides a reference for this case.
