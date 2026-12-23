#!/usr/bin/env python3
"""
Generate self-contained white-background publication figures for the 2-page Letter (M2026L).
Reads exclusively from local data/ and cifs/ inside this repository.
"""

import json
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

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


def _parse_sym_op(expr):
    """Parse a CIF symmetry operation string like '-x, y+1/2, -z' into (R, t)."""
    axes = {"x": 0, "y": 1, "z": 2}
    R = np.zeros((3, 3), dtype=np.float64)
    t = np.zeros(3, dtype=np.float64)
    parts = [p.strip() for p in expr.strip().strip("'\"").split(",")]
    if len(parts) != 3:
        raise ValueError(f"Unsupported symmetry operation: {expr!r}")
    for row, part in enumerate(parts):
        s = part.replace(" ", "").lower()
        for tok in re.findall(r"[+-]?[^+-]+", s):
            if tok[-1] in axes:
                col = axes[tok[-1]]
                coeff_s = tok[:-1]
                if coeff_s in ("", "+"):
                    coeff = 1.0
                elif coeff_s == "-":
                    coeff = -1.0
                else:
                    coeff = float(coeff_s)
                R[row, col] += coeff
            elif "/" in tok:
                num, den = tok.split("/", 1)
                t[row] += float(num) / float(den)
            else:
                t[row] += float(tok)
    return R, t


def _read_sym_ops(txt):
    """Extract _symmetry_equiv_pos_as_xyz entries from CIF text (fallback: identity)."""
    lines = txt.splitlines()
    ops = []
    i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_":
            i += 1
            tags = []
            while i < len(lines) and lines[i].strip().startswith("_"):
                tags.append(lines[i].strip())
                i += 1
            if "_symmetry_equiv_pos_as_xyz" in tags:
                while i < len(lines):
                    ln = lines[i].strip()
                    if not ln or ln.startswith("_") or ln == "loop_" or ln.startswith("#"):
                        break
                    ops.append(_parse_sym_op(ln))
                    i += 1
                break
        else:
            i += 1
    if not ops:
        ops = [(np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))]
    return ops


def load_cif(path):
    """Load a CIF file and expand _symmetry_equiv_pos_as_xyz to the full unit cell."""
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
    asym = np.array(
        [
            [float(p[2]), float(p[3]), float(p[4])]
            for ln in txt.splitlines()
            for p in [ln.split()]
            if len(p) >= 5 and p[0].startswith("O") and p[1] == "O"
        ],
        dtype=np.float64,
    )
    ops = _read_sym_ops(txt)
    expanded = []
    for base in asym:
        for R, t in ops:
            cand = (R @ base + t) % 1.0
            cand = np.where(cand > 1.0 - 1e-7, 0.0, cand)
            dup = False
            for prev in expanded:
                df = cand - prev
                df -= np.round(df)
                if np.max(np.abs(df)) < 1e-3:
                    dup = True
                    break
            if not dup:
                expanded.append(cand)
    fracs = np.array(expanded, dtype=np.float64)
    a, b, c = vals["_cell_length_a"], vals["_cell_length_b"], vals["_cell_length_c"]
    al, be, ga = np.deg2rad(
        [vals["_cell_angle_alpha"], vals["_cell_angle_beta"], vals["_cell_angle_gamma"]]
    )
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz = np.sqrt(max(0.0, c**2 - cx**2 - cy**2))
    M = np.vstack([[a, 0.0, 0.0], [b * np.cos(ga), b * np.sin(ga), 0.0], [cx, cy, cz]])
    return M, fracs


def prim_to_iconv(M_prim, fr_prim):
    """Expand primitive P-1 (Z=25) cell to body-centered conventional I-conv (Z=50) cell."""
    T = np.array([[-1, 0, 0], [0, -1, 0], [1, 1, 2]], dtype=np.float64)
    assert abs(np.linalg.det(T) - 2.0) < 1e-9
    M_conv = T @ M_prim
    T_inv = np.linalg.inv(T)
    pts = []
    for ix in range(-2, 3):
        for iy in range(-2, 3):
            for iz in range(-2, 3):
                sh = np.array([ix, iy, iz], dtype=np.float64)
                fc = (fr_prim + sh) @ T_inv
                for p in fc:
                    if np.all((p >= -1e-6) & (p < 1.0 - 1e-6)):
                        q = p % 1.0
                        q = np.where(q > 1.0 - 1e-7, 0.0, q)
                        dup = False
                        for prev in pts:
                            df = q - prev
                            df -= np.round(df)
                            if np.max(np.abs(df)) < 1e-4:
                                dup = True
                                break
                        if not dup:
                            pts.append(q)
    fr_conv = np.array(pts, dtype=np.float64)
    assert len(fr_conv) == 2 * len(fr_prim), f"Expected 50 sites, got {len(fr_conv)}"
    # Identify the two equivalent 12-coordinated rotor sites (shifted from prim (0.5, 0.5, 0.5))
    rotor_idx = [
        i for i, p in enumerate(fr_conv)
        if np.allclose(np.sort(np.round(p, 3)), [0.25, 0.75, 0.75], atol=1e-2)
        or np.allclose(np.sort(np.round(p, 3)), [0.25, 0.25, 0.75], atol=1e-2)
    ]
    assert len(rotor_idx) == 2, f"Expected 2 rotor sites, got {rotor_idx}"
    return M_conv, fr_conv, rotor_idx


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


def make_fig1():
    with open(os.path.join(DATA_DIR, "z25_cluster_hb.json"), encoding="utf-8") as f:
        d = json.load(f)

    # Load symmetrized primitive P-1 CIF (Z=25) and expand to I-conv (Z=50)
    M_prim, fr_prim = load_cif(os.path.join(CIF_DIR, "spce_iceP_280K_6.4GPa_Z25_SG2.cif"))
    M, fr, rotor_idx = prim_to_iconv(M_prim, fr_prim)
    N = len(fr)
    cart = fr @ M
    rotor_set = set(rotor_idx)

    # Greedy 4-regular intra-cell bond network (shortest O-O PBC pairs with deg < 4)
    pairs = []
    for i in range(N):
        for j in range(i + 1, N):
            df = fr[j] - fr[i]
            sh = np.round(df)
            dist = float(np.linalg.norm((df - sh) @ M))
            if dist < 3.2:
                pairs.append((dist, i, j, sh))
    pairs.sort()
    deg = np.zeros(N, dtype=int)
    intra_segs = []
    for _, i, j, sh in pairs:
        if i in rotor_set or j in rotor_set:
            continue
        if deg[i] < 4 and deg[j] < 4:
            deg[i] += 1
            deg[j] += 1
            if np.all(sh == 0):
                intra_segs.append([cart[i], cart[j]])

    # Build exact 20-face, 30-edge icosahedral cages around both rotor sites
    ico_faces = []
    ico_edge_segs = []
    cage_pts_all = []
    for idx in rotor_idx:
        df = fr - fr[idx]
        df -= np.round(df)
        dr = df @ M
        nn = np.argsort(np.linalg.norm(dr, axis=1))[1:13]
        pts = cart[idx] + dr[nn]
        cage_pts_all.append(pts)
        # Edges between adjacent vertices on the icosahedron shell (~2.81-3.44 A)
        adj = {u: set() for u in range(12)}
        for u in range(12):
            for v in range(u + 1, 12):
                if np.linalg.norm(pts[u] - pts[v]) < 3.7:
                    adj[u].add(v)
                    adj[v].add(u)
                    ico_edge_segs.append([pts[u], pts[v]])
        for u in range(12):
            for v in sorted(adj[u]):
                if v > u:
                    for w in sorted(adj[u] & adj[v]):
                        if w > v:
                            ico_faces.append([pts[u], pts[v], pts[w]])
    assert len(ico_edge_segs) == 60, f"Expected 60 icosahedron edges, got {len(ico_edge_segs)}"
    assert len(ico_faces) == 40, f"Expected 40 icosahedron faces, got {len(ico_faces)}"
    cage_pts_all = np.vstack(cage_pts_all)

    # Exact triclinic unit-cell edges
    corners_f = np.array([[ix, iy, iz] for ix in (0, 1) for iy in (0, 1) for iz in (0, 1)], dtype=float)
    corners = corners_f @ M
    cell_edges = []
    for u in range(8):
        for v in range(u + 1, 8):
            if np.sum(np.abs(corners_f[u] - corners_f[v])) == 1.0:
                cell_edges.append([corners[u], corners[v]])

    # APB plane rectangle at fractional z = 0.5
    apb_loop = np.array([[0, 0, 0.5], [1, 0, 0.5], [1, 1, 0.5], [0, 1, 0.5], [0, 0, 0.5]]) @ M

    fig = plt.figure(figsize=(8.6, 3.85), dpi=300, facecolor="#ffffff")
    gs = GridSpec(1, 2, left=0.01, right=0.985, top=0.89, bottom=0.14, wspace=0.14, width_ratios=[1.05, 1.32])

    # Panel (a): True Z = 50 I-conv unit cell + two 12-coordinated icosahedral cages
    ax1 = fig.add_subplot(gs[0, 0], projection="3d", computed_zorder=False)
    ax1.set_facecolor("#ffffff")
    ax1.set_axis_off()

    # Unit cell wireframe
    ax1.add_collection3d(Line3DCollection(cell_edges, colors="#334155", linewidths=0.95, alpha=0.92, zorder=1))
    # APB plane at z = 0.5 (matching dashed orange line in panel b)
    ax1.plot(apb_loop[:, 0], apb_loop[:, 1], apb_loop[:, 2], color="#ea580c", ls="--", lw=1.05, alpha=0.9, zorder=2)

    # Translucent yellow icosahedra (faces + edges)
    poly = Poly3DCollection(ico_faces, facecolor="#facc15", alpha=0.18, edgecolor="none", zorder=3)
    ax1.add_collection3d(poly)
    ax1.add_collection3d(Line3DCollection(ico_edge_segs, colors="#b45309", linewidths=0.72, alpha=0.82, zorder=4))

    # Intra-cell 4-regular H-bond network
    ax1.add_collection3d(Line3DCollection(intra_segs, colors="#0284c7", linewidths=0.95, alpha=0.68, zorder=2.5))

    # All oxygen atoms plotted at the EXACT SAME uniform size with strictly 2 colors
    fw_idx = [i for i in range(N) if i not in rotor_set]
    node_s = 26
    # Unwrapped cage vertices (framework O) so every icosahedron corner has a node
    ax1.scatter(cage_pts_all[:, 0], cage_pts_all[:, 1], cage_pts_all[:, 2],
                s=node_s, c="#10b981", edgecolors="#0f172a", linewidths=0.35, depthshade=False, zorder=5)
    ax1.scatter(cart[fw_idx, 0], cart[fw_idx, 1], cart[fw_idx, 2],
                s=node_s, c="#10b981", edgecolors="#0f172a", linewidths=0.35, depthshade=False, zorder=5)
    # Both equivalent 12-coordinated rotor sites (vivid yellow, same size)
    ax1.scatter(cart[rotor_idx, 0], cart[rotor_idx, 1], cart[rotor_idx, 2],
                s=node_s, c="#facc15", edgecolors="#713f12", linewidths=0.85, depthshade=False, zorder=10)

    # Axis vector labels placed cleanly outside the outer unit-cell edges
    # Note: with T=[[-1,0,0],[0,-1,0],[1,1,2]], origin (0,0,0) is at front-right-bottom in elev=12, azim=28
    # Find the outer edges using projected camera coordinates so labels always sit outside the wireframe
    va, vb, vc = M[0], M[1], M[2]
    ax1.text(va[0] * 0.5 + 0.35, va[1] * 0.5 + 0.35, va[2] * 0.5 - 1.15,
             "a", fontsize=8.2, fontweight="bold", color="#334155", ha="center", va="center")
    ax1.text(vb[0] * 0.5 + 0.35, vb[1] * 0.5 + 0.35, vb[2] * 0.5 - 1.15,
             "b", fontsize=8.2, fontweight="bold", color="#334155", ha="center", va="center")
    ax1.text(va[0] - 0.85, va[1] + 0.55, vc[2] * 0.58,
             "c", fontsize=8.2, fontweight="bold", color="#334155", ha="center", va="center")

    # True Euclidean 1:1:1 aspect ratio enclosing unit cell + unwrapped cages
    all_pts = np.vstack([corners, cage_pts_all])
    pmin = all_pts.min(axis=0) - 0.5
    pmax = all_pts.max(axis=0) + 0.5
    ax1.set_xlim(pmin[0], pmax[0])
    ax1.set_ylim(pmin[1], pmax[1])
    ax1.set_zlim(pmin[2], pmax[2])
    ax1.set_box_aspect(pmax - pmin)
    ax1.view_init(elev=12, azim=28)
    ax1.set_title("(a) Ice P (Z = 50) unit cell & icosahedra", fontsize=9.8, fontweight="bold", pad=2)

    # Minimal 2-item node legend below Panel (a) (no info box)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#10b981", markeredgecolor="#0f172a",
               markeredgewidth=0.5, markersize=5.5, label="Framework O"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#facc15", markeredgecolor="#713f12",
               markeredgewidth=0.8, markersize=5.5, label="12-coord. rotor O (icosahedron)"),
        Line2D([0], [0], color="#ea580c", ls="--", lw=1.1, label="APB (z = 0.5)"),
    ]
    ax1.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.10), ncol=2,
               fontsize=6.5, frameon=False, handletextpad=0.35, columnspacing=0.9)

    # Panel (b): Slab-by-slab APB deviation profile along c (Z=50 I-conv)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#ffffff")
    slabs = d["apb_slabs"]
    zc = np.array([0.5 * (s["z_lo"] + s["z_hi"]) for s in slabs])
    ds1 = np.array([s["d_slab1_A"] for s in slabs])
    ds2 = np.array([s["d_slab2_A"] for s in slabs])
    dm1 = np.array([s["d_mirror1_A"] for s in slabs])
    dm2 = np.array([s["d_mirror2_A"] for s in slabs])

    ax2.axvspan(0.15, 0.42, color="#0284c7", alpha=0.10, label="Slab A (same-hand Ice R)")
    ax2.axvspan(0.58, 0.85, color="#10b981", alpha=0.11, label="Slab B (+0.5a_R, +0.5c_R)")
    ax2.axvline(0.50, color="#ea580c", ls="--", lw=1.0, alpha=0.85)
    ax2.axvline(0.02, color="#ea580c", ls="--", lw=1.0, alpha=0.85)
    ax2.plot(zc, ds1, "-o", color="#0284c7", lw=1.8, markersize=5.2, label="vs Ice R @ slab A")
    ax2.plot(zc, ds2, "-s", color="#059669", lw=1.8, markersize=4.8, label="vs Ice R @ slab B")
    ax2.plot(zc, np.minimum(dm1, dm2), ":^", color="#64748b", lw=1.4, markersize=4.6, label="vs mirror-inverted Ice R")
    ax2.text(0.50, 1.44, "APB\n(+4 mol)", color="#c2410c", fontsize=7.0, ha="center", va="top", fontweight="bold")
    ax2.text(0.30, 0.08, "0.19 Å", color="#0369a1", fontsize=7.3, ha="center", fontweight="bold")
    ax2.text(0.70, 0.08, "0.19 Å", color="#047857", fontsize=7.3, ha="center", fontweight="bold")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.82)
    ax2.set_xlabel("Fractional coordinate z along I-conv c axis", fontsize=8.6)
    ax2.set_ylabel("Median O deviation to Ice R (Å)", fontsize=8.6)
    ax2.set_title("(b) Slab deviation to Ice R", fontsize=9.8, fontweight="bold", pad=6)
    ax2.grid(color="#e2e8f0", lw=0.6)
    ax2.legend(loc="upper center", ncol=2, fontsize=6.4, columnspacing=0.9, handletextpad=0.45,
               facecolor="#ffffff", edgecolor="#cbd5e1", framealpha=0.96)

    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"fig1_structure.{ext}")
        fig.savefig(out, facecolor="#ffffff", dpi=300)
        print(f"Wrote {out}")
    plt.close(fig)


def make_fig2():
    # Load TIP4P/2005 4.5 GPa symmetrized CIFs for XRD panel
    Mz, fz = load_cif(os.path.join(CIF_DIR, "tip4p_iceP_280K_4.5GPa_Z25_SG2.cif"))
    Mr, fr = load_cif(os.path.join(CIF_DIR, "tip4p_iceR_280K_4.5GPa_Z21_SG148.cif"))
    qg, Iz = xrd_curve(Mz, fz)
    _, Ir = xrd_curve(Mr, fr)

    # Also compute density-matched SPC/E vs TIP4P and TIP4P vs Ice R cosines dynamically
    Ms, fs = load_cif(os.path.join(CIF_DIR, "spce_iceP_280K_6.4GPa_Z25_SG2.cif"))
    vz = abs(np.linalg.det(Mz)) / len(fz)
    vs = abs(np.linalg.det(Ms)) / len(fs)
    vr = abs(np.linalg.det(Mr)) / len(fr)
    _, Iz_sc = xrd_curve(Ms * ((vz / vs) ** (1.0 / 3.0)), fs)
    _, Ir_sc = xrd_curve(Mr * ((vz / vr) ** (1.0 / 3.0)), fr)
    cos_st = float(np.dot(Iz, Iz_sc) / (np.linalg.norm(Iz) * np.linalg.norm(Iz_sc)))
    cos_ir = float(np.dot(Iz, Ir_sc) / (np.linalg.norm(Iz) * np.linalg.norm(Ir_sc)))
    print(f"XRD sigma=0.018: cos(SPC/E, TIP4P)={cos_st:.4f}, cos(TIP4P, IceR)={cos_ir:.4f}")

    fig, ax = plt.subplots(figsize=(5.0, 3.25), dpi=300, facecolor="#ffffff")
    fig.subplots_adjust(left=0.145, right=0.975, top=0.96, bottom=0.15)
    ax.set_facecolor("#ffffff")
    ax.plot(qg, Iz, color="#0284c7", lw=1.6, label="Ice P (TIP4P/2005, 4.5 GPa)")
    ax.plot(qg, Ir - 0.58, color="#7e22ce", lw=1.35, label="Ice R (Z = 21, shifted −0.58)")
    ax.axhline(-0.58, color="#cbd5e1", lw=0.6, ls="-")
    ax.axhline(0.0, color="#cbd5e1", lw=0.6, ls="-")

    diag_annots = [
        (3.350, 0.060, (3.29, 0.44), "q = 3.35\n(d = 1.88 Å)"),
        (3.715, 0.273, (3.62, 0.74), "q = 3.72\n(d = 1.69 Å)"),
        (3.970, 0.173, (3.99, 0.52), "q = 3.97\n(d = 1.58 Å)"),
    ]
    for qv, iv, xy_t, txt in diag_annots:
        ax.annotate(
            txt, xy=(qv, iv + 0.015), xytext=xy_t,
            fontsize=7.0, color="#0369a1", ha="center", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#0284c7", lw=0.9),
        )
    ax.text(
        0.025, 0.50,
        f"SPC/E vs TIP4P:\ncos = {cos_st:.3f}\n(σ = 0.018 Å⁻¹)\nvs Ice R: {cos_ir:.2f}",
        transform=ax.transAxes, fontsize=6.6, color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.6),
    )
    ax.set_xlim(1.8, 4.2)
    ax.set_ylim(-0.68, 1.28)
    ax.set_xlabel("Scattering vector q (Å⁻¹)", fontsize=8.8)
    ax.set_ylabel("Normalized O-sublattice intensity", fontsize=8.8)
    ax.grid(color="#e2e8f0", lw=0.6)
    ax.legend(loc="upper left", fontsize=7.2, facecolor="#ffffff", edgecolor="#cbd5e1", framealpha=0.95)

    for ext in ("png", "pdf"):
        out = os.path.join(FIG_DIR, f"fig2_xrd.{ext}")
        fig.savefig(out, facecolor="#ffffff", dpi=300)
        print(f"Wrote {out}")
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    make_fig1()
    make_fig2()


if __name__ == "__main__":
    main()
