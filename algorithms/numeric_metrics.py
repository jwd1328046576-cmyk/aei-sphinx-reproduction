"""Numerical functions extracted from the frozen analyses."""


from itertools import combinations
from statistics import mean


import numpy as np
from run_mechanisms import global_state


CORE = ('SC01', 'SC02', 'SC04', 'SC06', 'SC07', 'SC09', 'SC10', 'SC11')
ALTERNATIVES = ('SPX_A1', 'SPX_A2')
EPSILON = 1e-12


def matrix(records):
    ordered = sorted(records, key=lambda r: r['job']['agent'])
    if len(ordered) != 20 or len({r['job']['agent'] for r in ordered}) != 20:
        raise ValueError('A full panel requires all twenty distinct role IDs')
    result = np.empty((20, 2, 8, 3), dtype=float)
    for i, record in enumerate(ordered):
        values = {(r['alternative'], r['criterion']): r['tfn'] for r in record['parsed']['ratings']}
        for a, alternative in enumerate(ALTERNATIVES):
            for c, criterion in enumerate(CORE):
                v = values[(alternative, criterion)]
                if v is None:
                    raise ValueError('Core8 abstention: retain in audit, do not impute or filter')
                result[i, a, c] = v
    if not np.isfinite(result).all() or result.min() < 0 or result.max() > 10 or (np.diff(result, axis=-1) < 0).any():
        raise ValueError('Invalid core8 numerical matrix')
    return result/10, np.array([r['parsed']['self_confidence'] for r in ordered])


def alpha(confidence, q, config, setting):
    item = q[:, :6].mean(axis=1) if setting == 'drop_novelty' else q.mean(axis=1)
    phi = float(np.quantile(item, .75))
    psi = float(1-np.exp(-item.sum()))
    n = len(confidence)
    # A global scalar per role gives RE_i = scalar_i. Do not invent item confidences.
    score = np.column_stack([np.full(n, phi), np.full(n, psi), np.zeros(n), confidence]) @ np.array(config['fusion_coefficients'])
    low, high = config['alpha_bounds']
    a = low + (high-low)*score**config['rho']
    if setting == 'uniform_initial':
        a[:] = a.mean()
    return a, {'setting': setting, 'quality_assessors': 1, 'common_quality_shape': list(q.shape),
               'dimensions_used': 6 if setting == 'drop_novelty' else 7,
               'common_item_EQR': item.tolist(), 'phi_common': phi, 'psi_common': psi,
               'DI_common': 0, 'RE_role_global_scalar_approximation': confidence.tolist(),
               'initial_alphas': a.tolist(), 'normalized_weights': (a/a.sum()).tolist(),
               'limitation': 'Shared AI-assisted reviewed EQR; global model self-confidence is not calibrated reliability.'}


def defuzz(x): return (x[...,0]+2*x[...,1]+x[...,2])/4


def choose(scores,labels,tol=1e-10):
    scores=np.asarray(scores)
    if abs(scores[0]-scores[1])<=tol: return 'TIE'
    return labels[int(np.argmax(scores))]


def rating_value(row):
    low, mode, high = row["tfn"]
    return (low + 2 * mode + high) / 4


def fcm_state(panel, tau):
    values = {
        agent: {(r["alternative"], r["criterion"]): rating_value(r)
                for r in record["ratings"]}
        for agent, record in panel.items()
    }
    preferences = {
        agent: {
            c: 0.5 + (row[ALTERNATIVES[0], c] - row[ALTERNATIVES[1], c]) / 20
            for c in CORE
        }
        for agent, row in values.items()
    }
    centers = {c: mean(row[c] for row in preferences.values()) for c in CORE}
    consensus = {
        c: 1 - mean(abs(a[c] - b[c]) for a, b in combinations(preferences.values(), 2))
        for c in CORE
    }
    targets = {
        agent: [c for c in CORE if abs(row[c] - centers[c]) > tau + EPSILON]
        for agent, row in preferences.items()
    }
    return {
        "native_cr": mean(consensus.values()),
        "criterion_cr": consensus,
        "group_preference_a1_over_a2": centers,
        "role_preference_a1_over_a2": preferences,
        "targets": {agent: criteria for agent, criteria in targets.items() if criteria},
    }


def common_cl(preferences):
    weights = np.full(len(preferences), 1 / len(preferences))
    return global_state(np.asarray(preferences), weights, phase="comparison")["CL"]


def ranking(scores):
    return ["TIE"] if choose(scores, ALTERNATIVES) == "TIE" else [
        ALTERNATIVES[i] for i in np.argsort(-np.asarray(scores))
    ]
