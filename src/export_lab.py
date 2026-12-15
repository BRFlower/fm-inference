"""Verify formal evaluations and export slide assets using the standard library."""
import argparse
import csv
import io
import json
import statistics
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1] / "results"


def export(name, payload):
    dest = ROOT / name
    if isinstance(payload, str):
        payload = payload.encode()
    if CHECK:
        existing = dest.read_bytes()
        if dest.suffix in (".svg", ".csv"):
            existing = existing.replace(b"\r\n", b"\n")
        if existing != payload:
            raise ValueError(f"Stale asset: {name}")
    else:
        dest.write_bytes(payload)


def table(z, name, output):
    data = z.read(name + ".csv").decode().replace("\r", "")
    export("tables/" + output + ".csv", data)
    return list(csv.DictReader(io.StringIO(data)))


def verify(z, seeds, name, size):
    status = json.loads(z.read("status.json"))
    assert status["stage"] == "complete_full" and not status["smoke"]
    rows = table(z, "summary", name)
    assert len({r["name"] for r in rows}) == len(rows) == size
    for r in rows:
        key = r["name"]
        records = [json.loads(z.read(f"eval_{s}_{key}.json")) for s in seeds]
        for i, record in enumerate(records):
            assert record["n"] == 50000 and record["seed"] == seeds[i]
            assert record["fid"] == float(r[f"fid{i + 1}"])
        for field, target in [("fid", "mean_fid"), ("ms_image", "mean_ms")]:
            assert statistics.mean(x[field] for x in records) == float(r[target])
    return rows


def figure(file, title, panels, note):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 640" width="1280" height="640">',
             '<rect width="1280" height="640" fill="white"/>',
             '<g font-family="Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def label(x, y, value, size=26, color="#142F49", anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{value}</text>')

    label(48, 67, title, 40)
    for i, (heading, rows) in enumerate(panels):
        x = 48 + 610 * i
        label(x, 139, heading, 30, "#136C75")
        top = max(FID[k] for _, k in rows)
        for j, (desc, key) in enumerate(rows):
            y = 201 + j * 92
            color = "#087E77" if FID[key] == min(FID[k] for _, k in rows) else "#7393B1"
            label(x, y, desc)
            label(x + 542, y, f"{FID[key]:.3f}", 28, "#142F49", "end")
            parts.append(f'<rect x="{x}" y="{y+14}" width="{542*FID[key]/top:.2f}" height="19" rx="4" fill="{color}"/>')
    label(48, 591, note, 22, "#425D75")
    export("figures/" + file + ".svg", "\n".join(parts + ["</g></svg>"]) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    CHECK = parser.parse_args().check
    if not __debug__:
        raise RuntimeError("Run without -O to enable validation")
    with ZipFile(ROOT / "fm-lab-results.zip") as z:
        rows = verify(z, [205001, 205002], "lab", 24)
        FID = {r["name"]: float(r["mean_fid"]) for r in rows}
        counts = json.loads(z.read("verified_nfe.json"))
        assert all(counts[r["name"]] == int(r["nfe"]) for r in rows)
        pairs = table(z, "paired", "lab-paired")
        assert len(pairs) == 15
        for p in pairs:
            raw = json.loads(z.read("time_{candidate}_{reference}_4096.json".format(**p)))["raw"]
            gains = [100 * (1 - t["left"] / t["right"]) for t in raw]
            assert len(gains) == 6 and sum(g > 0 for g in gains) == int(p["wins"])
            assert abs(statistics.median(gains) - float(p["median_pct"])) < 1e-9
        export("figures/lab-samples.png", z.read("samples.png"))
    with ZipFile(ROOT / "fm-adaptive-v8.8-results.zip") as z:
        verify(z, [204102, 204103], "budget88", 23)
        assert not any(r["passed"] == "True" for r in table(z, "comparisons", "budget88-pairs"))
    figure("lab-stages", "末段 RK2 的采样位置影响最大", [
        ("5 NFE   /   RK3 → RK2", [("等分时间，标准中点", "half_mid"), ("只改分界点", "split_mid"),
                                  ("只改末段系数", "half_825"), ("同时改两项", "RK32")]),
        ("6 NFE   /   RK2 × 3", [("等分时间，标准中点", "midpoint6"), ("只改时间网格", "grid6"),
                                 ("只改末段系数", "stage6"), ("同时改两项", "tuned6")])],
        "FID ↓    每个种子 50,000 张，取两轮均值。各栏从零起，按栏内最大值缩放，绿色标出栏内最低值。")
    figure("lab-routing", "相同调用次数下，按样本选择路径能否改善 FID？", [
        ("5 NFE   /   分界点固定为 0.4631", [("固定系数", "bestStage5"), ("全局混合", "global5"),
                                        ("批内错位", "shuffle5"), ("动态选择", "adaptive5")]),
        ("6 NFE   /   选择后两段路径", [("调优固定 RK2", "tuned6"), ("批内错位", "shuffle6"),
                                    ("动态选择", "adaptive6")])],
        "FID ↓    两轮均值。各栏从零起，独立缩放。相对批内错位，动态选择在 5 / 6 NFE 下分别降低 0.043 / 0.149。")
    print("OK: lab, timing pairs, budget study and presentation assets")
