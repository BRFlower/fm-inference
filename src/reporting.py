"""Write auditable raw tables and optional PNG figures."""
import csv
import json
import math
from pathlib import Path

import numpy as np


def json_clean(value):
    if isinstance(value, dict):
        return {k: json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_clean(v) for v in value]
    if isinstance(value, np.generic):
        return json_clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, obj):
    Path(path).write_text(json.dumps(json_clean(obj), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(directory, summaries, sampling, points, history, config):
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except ImportError:
        return False
    primary = str(config["probe_steps"][0])
    data = summaries[primary]["test"]
    t = np.asarray(summaries[primary]["times"])
    fig, axs = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    ax = axs[0, 0]
    for key, name in [("local_mean", "Local L2"), ("terminal_mean", "Endpoint L2")]:
        ax.plot(t, data[key], "o-", label=name)
    ax.set(xlabel="Probe interval midpoint", ylabel="Mean error", title="Held-out single-step intervention")
    ax.legend()
    ax = axs[0, 1]
    ax.plot(t, data["equal_norm_amplification_mean"], "o-", label="Mean")
    ax.fill_between(t, data["equal_norm_amplification_q25"], data["equal_norm_amplification_q75"],
                    color="C0", alpha=0.18, label="25-75%")
    ax.axhline(1, color="0.55", linestyle="--")
    ax.set(xlabel="Probe interval midpoint", ylabel="Terminal / injected norm", title="Equal-norm directional probe")
    ax.legend()
    labels = {"uniform": "Uniform Euler", "local": "Local calibration", "terminal": "Endpoint calibration"}
    for ax, metric, title in [
        (axs[1, 0], "endpoint_l2_mean", "Paired error vs fine RK4"),
        (axs[1, 1], "swd_target", "SWD vs independently sampled target"),
    ]:
        for method, label in labels.items():
            rows = [r for r in sampling if r["method"] == method]
            ax.plot([r["nfe"] for r in rows], [r[metric] for r in rows], "o-", label=label)
        ax.set(xlabel="NFE", ylabel=metric, title=title)
        ax.legend(fontsize=8)
    fig.savefig(directory / "diagnostics.png", dpi=150)
    plt.close(fig)

    budget = min(config["budgets"], key=lambda n: abs(n - 8))
    fig, axs = plt.subplots(1, 5, figsize=(13, 3), sharex=True, sharey=True, layout="constrained")
    for ax, (key, title) in zip(axs, [
        ("target", "True target"), ("reference", "Fine RK4"),
        (f"uniform_{budget}", f"Uniform ({budget})"), (f"local_{budget}", f"Local ({budget})"),
        (f"terminal_{budget}", f"Endpoint ({budget})"),
    ]):
        v = points[key]
        ax.scatter(v[:, 0], v[:, 1], s=4, alpha=0.55)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal", adjustable="box")
    fig.savefig(directory / "samples.png", dpi=150)
    plt.close(fig)
    if history:
        fig, ax = plt.subplots(figsize=(5.5, 3.5), layout="constrained")
        ax.plot([r["step"] for r in history], [r["val_loss"] for r in history], "o-")
        ax.set(xlabel="Optimizer step", ylabel="Held-out MSE", title="Flow Matching validation loss")
        fig.savefig(directory / "training.png", dpi=150)
        plt.close(fig)
    return True
