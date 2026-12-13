"""Export readable tables from the archived results. Only Python stdlib needed."""
import argparse
import csv
import io
import json
import math
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
SOURCES = {
    "solvers": ("rk-audit", "summary"),
    "paired": ("rk-audit", "paired"),
    "routing": ("midpoint-frontier", "full_frontier"),
    "frontier": ("midpoint-crossbudget", "full_frontier"),
    "mixture": ("midpoint-context-mixture", "full_context_ablations"),
    "allocation": ("adaptive-v8.7", "summary"),
    "oracle": ("adaptive-v8.7", "oracle"),
}


def rows(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name + ".csv").decode("utf-8-sig"))))


def verify_audit(z):
    status = json.loads(z.read("status.json"))
    if status["smoke"] or status["stage"] != "complete_full":
        raise ValueError("Expected a completed GPU audit")
    counts = json.loads(z.read("verified_nfe.json"))
    runs = [{r["name"]: r for r in rows(z, f"metrics_{s}")} for s in (205001, 205002)]
    summary = rows(z, "summary")
    if len(summary) != 6 or set(counts) != {r["name"] for r in summary}:
        raise ValueError("Incomplete solver table")
    for row in summary:
        name = row["name"]
        times = []
        for i, run in enumerate(runs, 1):
            r = run[name]
            if int(r["n"]) != 50000 or float(r["actual_nfe"]) != counts[name] or counts[name] != int(row["nfe"]):
                raise ValueError(f"Budget mismatch for {name}")
            if float(r["fid"]) != float(row[f"fid{i}"]):
                raise ValueError(f"FID mismatch for {name}")
            times.append(float(r["ms_image"]))
        for key, values in [("mean_fid", [float(row["fid1"]), float(row["fid2"])]), ("mean_ms", times)]:
            if not math.isclose(statistics.mean(values), float(row[key]), abs_tol=1e-9):
                raise ValueError(f"{name}: {key}")
    for row in rows(z, "paired"):
        name = row["reference"]
        raw = json.loads(z.read(f"time_RK32_{name}_4096.json"))["raw"]
        gain = [100 * (1 - x["left"] / x["right"]) for x in raw]
        if len(gain) != 6 or not math.isclose(statistics.median(gain), float(row["median_pct"]), abs_tol=1e-9):
            raise ValueError(f"Paired time mismatch for {name}")


def chart(data):
    # Use actual per-image time, with a separate label for each of the clustered points.
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="860" height="402" viewBox="0 0 860 402">',
             '<title>OT-CFM on CIFAR-10: two runs of 50,000 samples per solver</title>',
             '<rect width="860" height="402" fill="#fbfcfe"/>',
             '<g font-family="Arial, sans-serif" font-size="15" fill="#203350">',
             '<text x="34" y="33" font-size="19" font-weight="bold">FID-50K vs. generation time</text>',
             '<text x="826" y="33" text-anchor="end">Lower left is better</text>']
    def x(t):
        return 236 + (t - 6.8) * 290

    def y(fid):
        return 315 - (fid - 8) * 16

    for f in (8, 12, 16, 20, 24):
        lines.append(f'<path d="M72 {y(f)} H818" stroke="#d8e1ed"/>')
        lines.append(f'<text x="57" y="{y(f)+5}" text-anchor="end">{f}</text>')
    for i in range(5):
        t = 6.6 + i * .5
        lines.append(f'<text x="{x(t)}" y="349" text-anchor="middle">{t:.1f}</text>')
    lines.append('<text x="445" y="383" text-anchor="middle">Generation time (ms / image, H100)</text>')
    labels = {"Euler5": ("Euler · 5", 0), "Euler6": ("Euler · 6", 0),
              "RK32": ("RK3 + RK2 · 5", 0), "midpoint6": ("Midpoint · 6", -5),
              "route1": ("RK2 route 1 · 6", -18), "tuned6": ("Tuned RK2 · 6", 6)}
    for row in data:
        name = row["name"]
        label, offset = labels[name]
        a, b = x(float(row["mean_ms"])), y(float(row["mean_fid"]))
        color = "#b5450e" if name == "RK32" else "#166384"
        sign = -1 if int(row["nfe"]) == 5 else 1
        anchor = "end" if sign < 0 else "start"
        lines.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="5" fill="{color}"/>')
        lines.append(f'<path d="M{a:.2f} {b:.2f} l{sign*17} {offset}" stroke="{color}"/>')
        lines.append(f'<text x="{a+sign*22:.2f}" y="{b+offset+5:.2f}" text-anchor="{anchor}" fill="{color}">{label}</text>')
    return "\n".join(lines + ["</g></svg>", ""])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check

    def save(path, content):
        if check:
            if path.read_text(encoding="utf-8") != content:
                raise ValueError(f"Out of date: {path.name}")
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content.encode("utf-8"))

    for table, (archive, member) in SOURCES.items():
        with zipfile.ZipFile(ROOT / f"fm-{archive}-results.zip") as z:
            data = rows(z, member)
            if table == "solvers":
                verify_audit(z)
                save(ROOT / "figures" / "solvers.svg", chart(data))
            if table == "frontier":
                r = json.loads(z.read("full_metrics.json"))["router"]
                data.append(dict(name=r["name"], average_nfe=r["nfe"], fid=r["fid"], fid_n=r["fid_n"],
                                 grouped_ms_per_image=r["generation_ms_per_image"]))
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
            save(ROOT / "tables" / (table + ".csv"), buf.getvalue())
            print(table, len(data))


if __name__ == "__main__":
    main()
