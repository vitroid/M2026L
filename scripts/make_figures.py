#!/usr/bin/env python3
"""
Generate self-contained white-background publication figures for the 2-page Letter (M2026L).
Reads exclusively from local data/ and cifs/ inside this repository.
"""

import csv
import json
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Line3DCollection

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_DIR, "data")
CIF_DIR = os.path.join(REPO_DIR, "cifs")
FIG_DIR = os.path.join(REPO_DIR, "figures")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "xtick.color": "#1e293b",
    "ytick.color": "#1e293b",
    "text.color": "#0f172a",
    "pdf.fonttype": 42,
})


def load_cif(path):
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    vals = {
        k: float(re.search(rf"{k}\s+([\d.]+)", txt).group(1))
        for k in (
            "_cell_length_a",
            "_cell_length_b",
            "_cell_length_c",
            "_cell_angle_alpha",
            "_cell_angle_beta",
            "_cell_angle_gamma",
        )
    }
    fracs = np.array(
        [
            [float(p[2]), float(p[3]), float(p[4])]
            for ln in txt.splitlines()
            for p in [ln.split()]
            if len(p) >= 5 and p[0].startswith("O") and p[1] == "O"
        ],
        dtype=np.float64,
    )
    a, b, c = vals["_cell_length_a"], vals["_cell_length_b"], vals["_cell_length_c"]
    al, be, ga = np.deg2rad(
        [vals["_cell_angle_alpha"], vals["_cell_angle_beta"], vals["_cell_angle_gamma"]]
    )
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz = np.sqrt(max(0.0, c**2 - cx**2 - cy**2))
    M = np.vstack([[a, 0.0, 0.0], [b * np.cos(ga), b * np.sin(ga), 0.0], [cx, cy, cz]])
    return M, fracs


def xrd_curve(M, fr, q_max=4.2):
    B = 2.0 * np.pi * np.linalg.inv(M).T
    hmax, kmax, lmax = [min(10, int(np.ceil(q_max / np.linalg.norm(B[i]))) + 1) for i in range(3)]
    H, K, L = np.meshgrid(
        np.arange(-hmax, hmax + 1),
        np.arange(-kmax, kmax + 1),
        np.arange(-lmax, lmax + 1),
        indexing="ij",
    )
    hkl = np.stack([H.ravel(), K.ravel(), L.ravel()], axis=1)
    hkl = hkl[np.any(hkl != 0, axis=1)]
    q = np.linalg.norm(hkl @ B, axis=1)
    ok = q <= q_max
    ph = 2.0 * np.pi * (hkl[ok] @ fr.T)
    F2 = (np.cos(ph).sum(axis=1) ** 2 + np.sin(ph).sum(axis=1) ** 2) / (len(fr) ** 2)
    qg = np.linspace(0.5, q_max, 741)
    I = np.zeros_like(qg)
    for qi, fi in zip(q[ok][F2 > 1e-4], F2[F2 > 1e-4]):
        I += fi * np.exp(-0.5 * ((qg - qi) / 0.018) ** 2)
    return qg, I / max(I.max(), 1e-9)


def style_3d_white(ax):
    ax.set_facecolor("#ffffff")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#e2e8f0")
        axis.line.set_color("#cbd5e1")
        axis._axinfo["grid"]["color"] = "#f1f5f9"
        axis._axinfo["grid"]["linewidth"] = 0.4
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])


def make_fig1():
    with open(os.path.join(DATA_DIR, "z25_cluster_hb.json"), encoding="utf-8") as f:
        d = json.load(f)
    pos = np.array(d["pos"])
    is_c = np.array(d["is_center"])
    is_r = np.array(d["is_rotor"])
    is_n = (~is_c) & (~is_r)
    hb_segs = d["hb_segs"]
    nh_segs = d["nonhb_segs"]

    fig = plt.figure(figsize=(10.2, 3.65), dpi=300, facecolor="#ffffff")
    gs = GridSpec(1, 3, left=0.015, right=0.985, top=0.87, bottom=0.145, wspace=0.17, width_ratios=[1.0, 1.0, 1.18])
    lim = 6.2

    # Panel (a): All O-O < 3.20 A
    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    style_3d_white(ax1)
    ax1.add_collection3d(Line3DCollection(nh_segs, colors="#ea580c", linewidths=0.85, alpha=0.55, zorder=1))
    ax1.add_collection3d(Line3DCollection(hb_segs, colors="#0284c7", linewidths=1.35, alpha=0.92, zorder=2))
    ax1.scatter(pos[is_n, 0], pos[is_n, 1], pos[is_n, 2], s=26, c="#10b981", edgecolors="#0f172a", linewidths=0.35, depthshade=False)
    if np.any(is_r):
        ax1.scatter(pos[is_r, 0], pos[is_r, 1], pos[is_r, 2], s=58, c="#eab308", edgecolors="#0f172a", linewidths=0.5, depthshade=False)
    ax1.scatter(pos[is_c, 0], pos[is_c, 1], pos[is_c, 2], s=92, c="#f59e0b", edgecolors="#0f172a", linewidths=0.8, depthshade=False)
    ax1.set_xlim(-lim, lim); ax1.set_ylim(-lim, lim); ax1.set_zlim(-lim, lim)
    ax1.set_box_aspect((1, 1, 1))
    ax1.view_init(elev=22, azim=36)
    ax1.set_title("(a) All O–O < 3.20 Å", fontsize=9.6, fontweight="bold", pad=2)
    ax1.text2D(
        0.5, -0.09,
        f"CN = {d['cn32_mean']:.2f}  |  non-HB: {d['nonhb_pct']:.1f}%\ntriangles/mol = {d['tri_32_per_mol']:.2f}",
        transform=ax1.transAxes, ha="center", va="top", fontsize=7.6, color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff7ed", edgecolor="#ea580c", lw=0.7),
    )

    # Panel (b): True H-bonds only
    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    style_3d_white(ax2)
    ax2.add_collection3d(Line3DCollection(hb_segs, colors="#0284c7", linewidths=1.55, alpha=0.96, zorder=2))
    ax2.scatter(pos[is_n, 0], pos[is_n, 1], pos[is_n, 2], s=28, c="#10b981", edgecolors="#0f172a", linewidths=0.35, depthshade=False)
    if np.any(is_r):
        ax2.scatter(pos[is_r, 0], pos[is_r, 1], pos[is_r, 2], s=60, c="#eab308", edgecolors="#0f172a", linewidths=0.5, depthshade=False)
    ax2.scatter(pos[is_c, 0], pos[is_c, 1], pos[is_c, 2], s=96, c="#f59e0b", edgecolors="#0f172a", linewidths=0.8, depthshade=False)
    ax2.set_xlim(-lim, lim); ax2.set_ylim(-lim, lim); ax2.set_zlim(-lim, lim)
    ax2.set_box_aspect((1, 1, 1))
    ax2.view_init(elev=22, azim=36)
    ax2.set_title("(b) True O–H···O H-bonds only", fontsize=9.6, fontweight="bold", pad=2)
    ax2.text2D(
        0.5, -0.09,
        f"HB deg = {d['hb_deg_mean']:.2f}  |  q_tet(HB4) = {d['q_hb4']:.3f}\ntriangles/mol = {d['tri_hb_per_mol']:.3f} (single net)",
        transform=ax2.transAxes, ha="center", va="top", fontsize=7.6, color="#075985",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f0f9ff", edgecolor="#0284c7", lw=0.7),
    )

    # Panel (c): Slab-by-slab APB deviation profile along c (Z=50 I-conv)
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("#ffffff")
    slabs = d["apb_slabs"]
    zc = np.array([0.5 * (s["z_lo"] + s["z_hi"]) for s in slabs])
    ds1 = np.array([s["d_slab1_A"] for s in slabs])
    ds2 = np.array([s["d_slab2_A"] for s in slabs])
    dm1 = np.array([s["d_mirror1_A"] for s in slabs])
    dm2 = np.array([s["d_mirror2_A"] for s in slabs])

    ax3.axvspan(0.15, 0.42, color="#0284c7", alpha=0.10, label="Slab A (same-hand Ice R)")
    ax3.axvspan(0.58, 0.85, color="#10b981", alpha=0.11, label="Slab B (+0.5a_R, +0.5c_R)")
    ax3.axvline(0.50, color="#ea580c", ls="--", lw=1.0, alpha=0.85)
    ax3.axvline(0.02, color="#ea580c", ls="--", lw=1.0, alpha=0.85)
    ax3.plot(zc, ds1, "-o", color="#0284c7", lw=1.8, markersize=5.2, label="vs Ice R @ slab A")
    ax3.plot(zc, ds2, "-s", color="#059669", lw=1.8, markersize=4.8, label="vs Ice R @ slab B")
    ax3.plot(zc, np.minimum(dm1, dm2), ":^", color="#64748b", lw=1.4, markersize=4.6, label="vs mirror-inverted Ice R")
    ax3.text(0.50, 1.38, "APB\n(+4 mol)", color="#c2410c", fontsize=6.9, ha="center", va="top", fontweight="bold")
    ax3.text(0.30, 0.08, "0.19 Å", color="#0369a1", fontsize=7.2, ha="center", fontweight="bold")
    ax3.text(0.70, 0.08, "0.19 Å", color="#047857", fontsize=7.2, ha="center", fontweight="bold")
    ax3.set_xlim(0.0, 1.0)
    ax3.set_ylim(0.0, 1.82)
    ax3.set_xlabel("Fractional coordinate z along I-conv c axis", fontsize=8.5)
    ax3.set_ylabel("Median O deviation to Ice R (Å)", fontsize=8.5)
    ax3.set_title("(c) Same-hand Ice R APB superlattice", fontsize=9.6, fontweight="bold", pad=6)
    ax3.grid(color="#e2e8f0", lw=0.6)
    ax3.legend(loc="upper center", ncol=2, fontsize=6.0, columnspacing=0.8, handletextpad=0.4,
               facecolor="#ffffff", edgecolor="#cbd5e1", framealpha=0.96)

    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"fig1_structure.{ext}")
        fig.savefig(out, facecolor="#ffffff", dpi=300)
        print(f"Wrote {out}")
    plt.close(fig)


def make_fig2():
    # Read cell timeseries
    series = {}
    with open(os.path.join(DATA_DIR, "cell_timeseries.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            nm = row["run"]
            series.setdefault(nm, {"t": [], "a": [], "b": [], "c": []})
            series[nm]["t"].append(float(row["t_ns"]))
            series[nm]["a"].append(float(row["a_A"]))
            series[nm]["b"].append(float(row["b_A"]))
            series[nm]["c"].append(float(row["c_A"]))

    # Load TIP4P/2005 4.5 GPa stress-free CIFs for XRD panel
    Mz, fz = load_cif(os.path.join(CIF_DIR, "tip4p_z25_280K_4.5GPa_Z50_SG1.cif"))
    Mr, fr = load_cif(os.path.join(CIF_DIR, "tip4p_iceR_280K_4.5GPa_Z21_SG148.cif"))
    qg, Iz = xrd_curve(Mz, fz)
    _, Ir = xrd_curve(Mr, fr)

    # Also compute density-matched SPC/E vs TIP4P cosine for annotation
    Ms, fs = load_cif(os.path.join(CIF_DIR, "spce_z25_280K_6.4GPa_Z50_SG2.cif"))
    vz = abs(np.linalg.det(Mz)) / len(fz)
    vs = abs(np.linalg.det(Ms)) / len(fs)
    _, Iz_sc = xrd_curve(Ms * ((vz / vs) ** (1.0 / 3.0)), fs)
    cos_st = float(np.dot(Iz, Iz_sc) / (np.linalg.norm(Iz) * np.linalg.norm(Iz_sc)))

    fig = plt.figure(figsize=(10.2, 3.85), dpi=300, facecolor="#ffffff")
    gs = GridSpec(1, 2, left=0.068, right=0.98, top=0.87, bottom=0.16, wspace=0.22, width_ratios=[1.0, 1.12])

    # Panel (a): Stress-free anisotropic cell lengths
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#ffffff")
    cfg = [
        ("spce_z25_280K_6.4GPa", "#0284c7", "SPC/E 280 K, 6.4 GPa"),
        ("spce_z25_320K_7.0GPa", "#059669", "SPC/E 320 K, 7.0 GPa"),
        ("tip4p_z25_280K_4.5GPa", "#d97706", "TIP4P/2005 280 K, 4.5 GPa"),
    ]
    for key, col, lbl in cfg:
        s = series[key]
        t = np.array(s["t"])
        ax1.plot(t, s["a"], color=col, lw=1.35, ls="-", label=lbl)
        ax1.plot(t, s["b"], color=col, lw=1.1, ls="--", alpha=0.82)
        ax1.plot(t, np.array(s["c"]) / 2.0, color=col, lw=1.1, ls=":", alpha=0.9)
    ax1.text(0.03, 0.56, "solid: a   dash: b   dot: c/2\n(α, β ≈ 89.5°, γ ≈ 91.9°, |P_xy| ≤ 0.023 GPa)",
             transform=ax1.transAxes, fontsize=7.0, color="#334155",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.6))
    ax1.set_xlim(0.0, 1.5)
    ax1.set_ylim(7.02, 8.90)
    ax1.set_xlabel("Production time t (ns)", fontsize=8.8)
    ax1.set_ylabel("I-conv lattice length (Å)", fontsize=8.8)
    ax1.set_title("(a) Stress-free anisotropic relaxation (Z = 50)", fontsize=9.8, fontweight="bold", pad=7)
    ax1.grid(color="#e2e8f0", lw=0.6)
    ax1.legend(loc="upper right", fontsize=7.2, facecolor="#ffffff", edgecolor="#cbd5e1", framealpha=0.95)

    # Panel (b): Powder XRD with diagnostic peaks highlighted
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#ffffff")
    ax2.plot(qg, Iz, color="#0284c7", lw=1.55, label="Z = 50 (TIP4P/2005, 4.5 GPa)")
    ax2.plot(qg, Ir - 0.58, color="#7e22ce", lw=1.35, label="Ice R (Z = 21, shifted −0.58)")
    ax2.axhline(-0.58, color="#cbd5e1", lw=0.6, ls="-")
    ax2.axhline(0.0, color="#cbd5e1", lw=0.6, ls="-")

    diag_annots = [
        (3.355, 0.069, (3.30, 0.44), "q = 3.36\n(d = 1.87 Å)"),
        (3.720, 0.280, (3.62, 0.72), "q = 3.72\n(d = 1.69 Å)"),
        (3.980, 0.161, (4.00, 0.53), "q = 3.98\n(d = 1.58 Å)"),
    ]
    for qv, iv, xy_t, txt in diag_annots:
        ax2.annotate(
            txt, xy=(qv, iv + 0.015), xytext=xy_t,
            fontsize=6.9, color="#0369a1", ha="center", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#0284c7", lw=0.9),
        )
    ax2.text(
        0.025, 0.52,
        f"SPC/E vs TIP4P:\ncos = {cos_st:.3f}\n(σ = 0.018 Å⁻¹)\nvs Ice R: 0.91",
        transform=ax2.transAxes, fontsize=6.5, color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.6),
    )
    ax2.set_xlim(1.8, 4.2)
    ax2.set_ylim(-0.68, 1.28)
    ax2.set_xlabel("Scattering vector q (Å⁻¹)", fontsize=8.8)
    ax2.set_ylabel("Normalized O-sublattice intensity", fontsize=8.8)
    ax2.set_title("(b) Predicted powder XRD & diagnostic peaks", fontsize=9.8, fontweight="bold", pad=7)
    ax2.grid(color="#e2e8f0", lw=0.6)
    ax2.legend(loc="upper left", fontsize=7.2, facecolor="#ffffff", edgecolor="#cbd5e1", framealpha=0.95)

    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"fig2_stability_xrd.{ext}")
        fig.savefig(out, facecolor="#ffffff", dpi=300)
        print(f"Wrote {out}")
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    make_fig1()
    make_fig2()


if __name__ == "__main__":
    main()
