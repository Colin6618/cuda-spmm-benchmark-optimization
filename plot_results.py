#!/usr/bin/env python3
import argparse
import csv
import os
from collections import defaultdict

import matplotlib.pyplot as plt


def to_num(s):
    if "." in s or "e" in s or "E" in s:
        return float(s)
    return int(s)


def load_rows(csv_path):
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                {
                    "impl": r["impl"],
                    "M": int(r["M"]),
                    "K": int(r["K"]),
                    "N": int(r["N"]),
                    "density": float(r["density"]),
                    "nnz": int(r["nnz"]),
                    "time_ms": float(r["time_ms"]),
                    "gflops": float(r["gflops"]),
                    "max_err": float(r["max_err"]),
                }
            )
    return rows


def aggregate_duplicates(rows):
    grouped = defaultdict(list)
    for r in rows:
        key = (r["impl"], r["M"], r["K"], r["N"], r["density"])
        grouped[key].append(r)

    out = []
    for (impl, m, k, n, d), vals in grouped.items():
        out.append(
            {
                "impl": impl,
                "M": m,
                "K": k,
                "N": n,
                "density": d,
                "nnz": sum(v["nnz"] for v in vals) / len(vals),
                "time_ms": sum(v["time_ms"] for v in vals) / len(vals),
                "gflops": sum(v["gflops"] for v in vals) / len(vals),
                "max_err": max(v["max_err"] for v in vals),
                "samples": len(vals),
            }
        )
    return out


def plot_density_sweep(rows, out_dir):
    target = [r for r in rows if r["M"] == 2048 and r["K"] == 2048 and r["N"] == 128]
    if not target:
        return None

    by_impl = {"baseline": [], "opt": []}
    for r in sorted(target, key=lambda x: x["density"]):
        by_impl[r["impl"]].append(r)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for impl, marker in [("baseline", "o"), ("opt", "s")]:
        xs = [r["density"] for r in by_impl[impl]]
        ys = [r["time_ms"] for r in by_impl[impl]]
        axes[0].plot(xs, ys, marker=marker, label=impl)
    axes[0].set_title("Time vs Density (M=K=2048, N=128)")
    axes[0].set_xlabel("Density")
    axes[0].set_ylabel("Time (ms)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    for impl, marker in [("baseline", "o"), ("opt", "s")]:
        xs = [r["density"] for r in by_impl[impl]]
        ys = [r["gflops"] for r in by_impl[impl]]
        axes[1].plot(xs, ys, marker=marker, label=impl)
    axes[1].set_title("GFLOPS vs Density (M=K=2048, N=128)")
    axes[1].set_xlabel("Density")
    axes[1].set_ylabel("GFLOPS")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    out_path = os.path.join(out_dir, "density_sweep.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_speedup_mnk(rows, out_dir):
    pair = defaultdict(dict)
    for r in rows:
        key = (r["M"], r["K"], r["N"], r["density"])
        pair[key][r["impl"]] = r

    labels = []
    speedups = []
    for key in sorted(pair.keys()):
        d = pair[key]
        if "baseline" not in d or "opt" not in d:
            continue
        b = d["baseline"]["time_ms"]
        o = d["opt"]["time_ms"]
        if o <= 0:
            continue
        m, k, n, den = key
        labels.append(f"{m}x{k}x{n}\nd={den:g}")
        speedups.append(b / o)

    if not labels:
        return None

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(range(len(labels)), speedups)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Speedup (baseline / opt)")
    ax.set_title("Speedup Across MNK and Density")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    out_path = os.path.join(out_dir, "speedup_mnk_density.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_speedup_grouped_by_mnk(rows, out_dir):
    pair = defaultdict(dict)
    for r in rows:
        key = (r["M"], r["K"], r["N"], r["density"])
        pair[key][r["impl"]] = r

    mnk_to_density_speedup = defaultdict(dict)
    for (m, k, n, den), d in pair.items():
        if "baseline" not in d or "opt" not in d:
            continue
        b = d["baseline"]["time_ms"]
        o = d["opt"]["time_ms"]
        if o <= 0:
            continue
        mnk_to_density_speedup[(m, k, n)][den] = b / o

    if not mnk_to_density_speedup:
        return None

    mnk_keys = sorted(mnk_to_density_speedup.keys())
    density_sets = [set(v.keys()) for v in mnk_to_density_speedup.values()]
    common_densities = sorted(set.intersection(*density_sets)) if density_sets else []
    densities = common_densities if common_densities else sorted(set().union(*density_sets))
    if not densities:
        return None

    x = list(range(len(mnk_keys)))
    width = 0.8 / len(densities)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, den in enumerate(densities):
        vals = [mnk_to_density_speedup[mnk].get(den, 0.0) for mnk in mnk_keys]
        offs = [xi - 0.4 + (i + 0.5) * width for xi in x]
        ax.bar(offs, vals, width=width, label=f"d={den:g}")

    labels = [f"{m}x{k}x{n}" for (m, k, n) in mnk_keys]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Speedup (baseline / opt)")
    ax.set_title("Speedup Grouped by MNK")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Density")
    fig.tight_layout()

    out_path = os.path.join(out_dir, "speedup_grouped_mnk.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Plot SpMM benchmark results.")
    parser.add_argument(
        "--csv",
        default="results/spmm_results.csv",
        help="Input CSV path (default: results/spmm_results.csv)",
    )
    parser.add_argument(
        "--out-dir",
        default="results/plots",
        help="Output directory for plots (default: results/plots)",
    )
    args = parser.parse_args()

    rows = load_rows(args.csv)
    agg = aggregate_duplicates(rows)

    os.makedirs(args.out_dir, exist_ok=True)
    p1 = plot_density_sweep(agg, args.out_dir)
    p2 = plot_speedup_mnk(agg, args.out_dir)
    p3 = plot_speedup_grouped_by_mnk(agg, args.out_dir)

    print(f"Loaded rows: {len(rows)}")
    print(f"Unique config rows (after averaging duplicates): {len(agg)}")
    print(f"Max error observed: {max(r['max_err'] for r in agg):.3e}")
    if p1:
        print(f"Wrote: {p1}")
    if p2:
        print(f"Wrote: {p2}")
    if p3:
        print(f"Wrote: {p3}")


if __name__ == "__main__":
    main()
