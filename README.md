# Sphinx ERP case reproduction

The scripts reproduce Tables 11 and 12 of the revised manuscript and the rankings for the four decision methods and the independent practitioner. The inputs are the saved triangular fuzzy ratings, the numerical settings, the evidence-quality scores, and the de-identified practitioner scores.

## Run the reproduction

From the repository root, install the pinned NumPy dependency and run the script. We verified the reproduction with Python 3.12.14 and NumPy 2.3.5.

~~~bash
python -m pip install -r requirements.txt
python -B reproduce.py
~~~

Once the dependency is installed, the reproduction runs offline. It checks the archive checksums and compares each output row with the reference CSVs in `expected/`. Use `--out PATH` to choose a different output directory.

| Output in `results/` | Contents |
| --- | --- |
| `table_11.csv` | Consensus, adjustment, and model-call counts for the four methods in Section 6.10 |
| `table_12.csv` | Differences between the two ERP alternatives on each criterion in Section 6.11 |
| `rankings.csv` | Scores and ordering for the four methods and the independent practitioner |
| `verification.json` | Row counts, software versions, and reproduction status |

[PROVENANCE.md](PROVENANCE.md) describes the input files and the comparison.
