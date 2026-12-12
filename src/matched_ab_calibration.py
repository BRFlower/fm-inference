"""Calibrate matched-query solver and route policies on independent FID panels."""

import numpy as np
import torch

from matched_ab import METHODS
from midpoint_router import SIGNALS, panel_assign, train_snapshots


def _check_panels(train_features, train_signals, select_features, select_signals, actions):
    feature_count = len(actions)
    for name, features, signals in (
        ("training", train_features, train_signals),
        ("selection", select_features, select_signals),
    ):
        if features.ndim != 3 or features.shape[0] != feature_count or features.shape[1] < 2:
            raise ValueError(f"Expected at least two samples per action in the {name} feature panel")
        if signals.shape != (features.shape[1], len(SIGNALS)) or not np.isfinite(signals).all():
            raise ValueError(f"The {name} panel needs {len(SIGNALS)} finite signals per sample")
    if train_features.shape[2] != select_features.shape[2]:
        raise ValueError("Training and selection must use the same feature dimension")


def _index_actions(actions):
    by_family = {method: {} for method in METHODS}
    for index, action in enumerate(actions):
        method, route = action["method"], tuple(action["route"])
        if method not in by_family or len(route) != 3 or not np.isfinite(route).all():
            raise ValueError(f"Invalid matched-time action at index {index}")
        if route in by_family[method]:
            raise ValueError(f"Duplicate {method} action for route {route}")
        by_family[method][route] = index
    return by_family


def _fixed_scores(features, metric):
    results = []
    for candidate in features:
        if not np.isfinite(candidate).all():
            raise ValueError("Non-finite Inception features in an action panel")
        score = float(metric(candidate))
        if not np.isfinite(score):
            raise ValueError("Non-finite FID for a fixed action")
        results.append(score)
    return results


def _fixed_policy(name, action):
    return dict(name=name, kind="fixed", nfe=6, route=action)


def _selection_score(metric, features, signals, method, batch, fixed_scores, cache):
    assignments = panel_assign(method, signals, batch)
    if np.all(assignments == assignments[0]):
        return fixed_scores[int(assignments[0])]
    # Distinct snapshots or assignment rules can produce identical hard outputs.
    key = assignments.tobytes()
    if key not in cache:
        score = float(metric(features[assignments, np.arange(len(assignments))]))
        if not np.isfinite(score):
            raise ValueError("Non-finite FID for a selected action policy")
        cache[key] = score
    return cache[key]


def _fit_policy(name, kind, shortlist, train, selection, metric, batch, device, cache):
    train_features, train_signals, train_scores = train
    select_features, select_signals, select_scores = selection
    if len(shortlist) == 1:
        return _fixed_policy(name, shortlist[0]), dict(
            shortlist=shortlist, selection_fid=select_scores[shortlist[0]], candidates=[]
        )
    with torch.inference_mode(False), torch.enable_grad():
        training = train_snapshots(
            train_features, train_signals, metric, shortlist, train_scores, kind, device
        )
    rules = ("cdf",) if kind == "mixture" else ("cdf", "argmax")
    candidates = []
    for snapshot in training["snapshots"]:
        for rule in rules:
            policy = dict(snapshot, name=name, assignment=rule)
            score = _selection_score(
                metric, select_features, select_signals, policy, batch, select_scores, cache
            )
            candidates.append((score, policy))
    score, winner = min(candidates, key=lambda candidate: candidate[0])
    return winner, dict(
        shortlist=shortlist,
        selection_fid=score,
        candidates=[
            dict(step=policy["step"], assignment=policy["assignment"], selection_fid=value)
            for value, policy in candidates
        ],
        relaxed_trace=training["trace"],
        training_seconds=training["seconds"],
    )


def calibrate(train_features, train_signals, select_features, select_signals, metric,
              actions, batch, device, shortlist_size=5):
    """Return JSON-ready policies whose route IDs index the original action list.

    Callers supply distinct noise panels. Shortlists use training FID and policy
    selection uses independent, hard-assigned selection FID.
    """
    if batch < 1 or shortlist_size < 1:
        raise ValueError("Batch and shortlist size must both be positive")
    _check_panels(train_features, train_signals, select_features, select_signals, actions)
    by_family = _index_actions(actions)
    rk2, ab3 = by_family["rk2"], by_family["ab3"]
    common = rk2.keys() & ab3.keys()
    if not common:
        raise ValueError("Calibration needs an RK2 and an AB3 action on the same route")
    train_scores = _fixed_scores(train_features, metric)
    select_scores = _fixed_scores(select_features, metric)
    train = train_features, train_signals, train_scores
    selection = select_features, select_signals, select_scores
    policies = {}
    for method, entries in by_family.items():
        if entries:
            name = f"fixed_{method}"
            policies[name] = _fixed_policy(name, min(entries.values(), key=select_scores.__getitem__))
    policies["fixed_overall"] = _fixed_policy(
        "fixed_overall", min(range(len(actions)), key=select_scores.__getitem__)
    )

    # Choose a shared timetable symmetrically using the calibration panel.
    common_route = min(common, key=lambda route: (train_scores[rk2[route]] + train_scores[ab3[route]], route))
    common_pair = [rk2[common_route], ab3[common_route]]
    for method, action in zip(("rk2", "ab3"), common_pair):
        name = f"fixed_common_{method}"
        policies[name] = _fixed_policy(name, action)

    single_shortlists = {}
    for method in ("rk2", "ab3"):
        ranked = sorted(by_family[method].values(), key=train_scores.__getitem__)
        single_shortlists[method] = ranked[:shortlist_size]
    pooled = sorted(single_shortlists["rk2"] + single_shortlists["ab3"])
    specs = (
        ("router_rk2", "router", single_shortlists["rk2"]),
        ("router_ab3", "router", single_shortlists["ab3"]),
        ("router_solver_only", "router", common_pair),
        ("router_pooled", "router", pooled),
        ("mixture_pooled", "mixture", pooled),
    )
    fit_details, cache = {}, {}
    for name, kind, shortlist in specs:
        policies[name], fit_details[name] = _fit_policy(
            name, kind, shortlist, train, selection, metric, batch, device, cache
        )
    if batch > 1:
        name = "router_pooled_shuffle"
        policies[name] = dict(policies["router_pooled"], name=name, shift=1)
    details = dict(train_fixed_fid=train_scores, select_fixed_fid=select_scores,
                   common_route=list(common_route), common_actions=common_pair, fitted=fit_details)
    return dict(policies=policies, details=details)
