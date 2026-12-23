"""Automated verification suite for M2026L (ice P) Agent-Native Research Artifact."""

import csv
import importlib.util
import json
import os
import pathlib
import re
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent


def _xrd_curve(M, fr, sigma, q_max=4.2):
    import numpy as np

    B = 2.0 * np.pi * np.linalg.inv(M).T
    hmax, kmax, lmax = [
        min(12, int(np.ceil(q_max / np.linalg.norm(B[i]))) + 1) for i in range(3)
    ]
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
        I += fi * np.exp(-0.5 * ((qg - qi) / sigma) ** 2)
    return qg, I / max(I.max(), 1e-9)


def _cos_dm(M1, f1, M2, f2, sigma):
    import numpy as np

    v1 = abs(np.linalg.det(M1)) / len(f1)
    v2 = abs(np.linalg.det(M2)) / len(f2)
    _, I1 = _xrd_curve(M1, f1, sigma)
    _, I2 = _xrd_curve(M2 * ((v1 / v2) ** (1.0 / 3.0)), f2, sigma)
    return float(np.dot(I1, I2) / (np.linalg.norm(I1) * np.linalg.norm(I2)))


def _load_make_figures():
    scripts_dir = str(REPO / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import make_figures as mf

    return mf


class TestM2026LClaims(unittest.TestCase):
    def test_artifact_files_and_metadata(self):
        import yaml

        required = [
            "AGENTS.md",
            "llms.txt",
            "claims.yaml",
            "CITATION.cff",
            "codemeta.json",
            "LICENSE",
            "README.md",
            ".github/ISSUE_TEMPLATE/peer-review.yml",
            ".github/ISSUE_TEMPLATE/config.yml",
            "genice3/iceP.py",
        ]
        for rel in required:
            p = REPO / rel
            self.assertTrue(p.exists(), f"Missing required file: {rel}")
            text = p.read_text(encoding="utf-8")
            self.assertTrue(text.strip(), f"Empty file: {rel}")
            self.assertNotIn("{{", text, f"Unresolved template placeholder in {rel}")
            self.assertNotIn("EXPLORATION.md", text, f"Unexpected EXPLORATION.md reference in {rel}")

        # Intentionally deferred file must not exist
        self.assertFalse((REPO / "EXPLORATION.md").exists())

        claims = yaml.safe_load((REPO / "claims.yaml").read_text(encoding="utf-8"))
        self.assertEqual(claims["artifact"]["id"], "M2026L")
        self.assertEqual(claims["artifact"]["phase_name"], "ice P")
        self.assertEqual(len(claims["claims"]), 6)
        self.assertEqual(len(claims["non_claims"]), 4)

        cff = yaml.safe_load((REPO / "CITATION.cff").read_text(encoding="utf-8"))
        cm = json.loads((REPO / "codemeta.json").read_text(encoding="utf-8"))
        self.assertEqual(cff["version"], cm["version"])
        self.assertEqual(cff["repository-code"], cm["codeRepository"])
        self.assertIn("agent-native-paper", cm["keywords"])

    def test_C2_cluster_hb_and_apb(self):
        d = json.loads((REPO / "data" / "z25_cluster_hb.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(d["cn32_mean"], 9.852, places=3)
        self.assertAlmostEqual(d["nonhb_pct"], 61.14, places=2)
        self.assertAlmostEqual(d["q_hb4"], 0.690, places=3)
        self.assertAlmostEqual(d["hb_deg_mean"], 3.888, places=3)
        self.assertAlmostEqual(d["tri_hb_per_mol"], 0.020, places=3)

        slabs = d["apb_slabs"]
        slab_a = [s["d_slab1_A"] for s in slabs if 0.2 <= 0.5 * (s["z_lo"] + s["z_hi"]) <= 0.4]
        slab_b = [s["d_slab2_A"] for s in slabs if 0.6 <= 0.5 * (s["z_lo"] + s["z_hi"]) <= 0.8]
        mirror_min = [min(s["d_mirror1_A"], s["d_mirror2_A"]) for s in slabs]
        self.assertAlmostEqual(min(slab_a), 0.19, delta=0.015)
        self.assertAlmostEqual(min(slab_b), 0.19, delta=0.015)
        self.assertGreaterEqual(min(mirror_min), 1.15)

    def test_C3_stressfree_retention(self):
        sf = json.loads((REPO / "data" / "stressfree_summary.json").read_text(encoding="utf-8"))
        by_name = {e["name"]: e for e in sf}
        self.assertEqual(len(sf), 6)

        for e in sf:
            self.assertTrue((REPO / e["cif_path"]).exists(), f"Missing CIF: {e['cif_path']}")

        iceP_entries = [e for e in sf if e["struct"] == "Z25"]
        self.assertEqual(len(iceP_entries), 3)
        for e in iceP_entries:
            self.assertEqual(e["Z_folded"], 50)
            self.assertEqual(e["assigned_frac"], 1.0)
            self.assertLessEqual(e["mean_rmsd_A"], 0.14)
            self.assertLessEqual(e["max_Pxy_bar"], 240.0)

        self.assertAlmostEqual(by_name["spce_z25_280K_6.4GPa"]["mean_rmsd_A"], 0.1323, places=3)
        self.assertAlmostEqual(by_name["spce_z25_320K_7.0GPa"]["mean_rmsd_A"], 0.0541, places=3)
        self.assertAlmostEqual(by_name["tip4p_z25_280K_4.5GPa"]["mean_rmsd_A"], 0.0574, places=3)

    def test_C4_xrd_cosines_and_peaks(self):
        mf = _load_make_figures()
        cdir = REPO / "cifs"
        Ms280, fs280 = mf.load_cif(str(cdir / "spce_iceP_280K_6.4GPa_Z25_SG2.cif"))
        Ms320, fs320 = mf.load_cif(str(cdir / "spce_iceP_320K_7.0GPa_Z25_SG2.cif"))
        Mt280, ft280 = mf.load_cif(str(cdir / "tip4p_iceP_280K_4.5GPa_Z25_SG2.cif"))
        Rs280, rs280 = mf.load_cif(str(cdir / "spce_iceR_280K_6.4GPa_Z21_SG148.cif"))
        Rt280, rt280 = mf.load_cif(str(cdir / "tip4p_iceR_280K_4.5GPa_Z21_SG148.cif"))

        self.assertAlmostEqual(_cos_dm(Ms280, fs280, Ms320, fs320, 0.030), 0.9986, delta=0.001)
        self.assertAlmostEqual(_cos_dm(Ms280, fs280, Mt280, ft280, 0.030), 0.9949, delta=0.001)
        self.assertAlmostEqual(_cos_dm(Ms280, fs280, Rs280, rs280, 0.030), 0.909, delta=0.002)
        self.assertAlmostEqual(_cos_dm(Mt280, ft280, Rt280, rt280, 0.030), 0.875, delta=0.002)

        self.assertAlmostEqual(_cos_dm(Ms280, fs280, Mt280, ft280, 0.018), 0.9859, delta=0.001)
        self.assertAlmostEqual(_cos_dm(Ms280, fs280, Rs280, rs280, 0.018), 0.798, delta=0.002)
        self.assertAlmostEqual(_cos_dm(Mt280, ft280, Rt280, rt280, 0.018), 0.7204, delta=0.002)

        with open(REPO / "data" / "xrd_diagnostic_peaks.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertIn("I_rel_IceP", rows[0])
        diag = [r for r in rows if r["diagnostic"] == "yes"]
        self.assertEqual(len(diag), 6)
        qs_spce = [r["q_invA"] for r in diag if r["condition"] == "SPCE_280K_6.4GPa"]
        qs_tip4p = [r["q_invA"] for r in diag if r["condition"] == "TIP4P2005_280K_4.5GPa"]
        self.assertEqual(qs_spce, ["3.430", "3.795", "4.075"])
        self.assertEqual(qs_tip4p, ["3.350", "3.715", "3.970"])

    def test_C5_thermo_and_dynamics(self):
        sf = json.loads((REPO / "data" / "stressfree_summary.json").read_text(encoding="utf-8"))
        by_name = {e["name"]: e for e in sf}
        pairs = [
            ("spce_z25_280K_6.4GPa", "spce_iceR_280K_6.4GPa", 1.26),
            ("spce_z25_320K_7.0GPa", "spce_iceR_320K_7.0GPa", 1.43),
            ("tip4p_z25_280K_4.5GPa", "tip4p_iceR_280K_4.5GPa", 0.85),
        ]
        ratios = []
        for p_name, r_name, expected_dH in pairs:
            dH = by_name[p_name]["H_mol"] - by_name[r_name]["H_mol"]
            self.assertAlmostEqual(dH, expected_dH, delta=0.02)
            ratios.append(by_name[r_name]["C_OH_1000ps"] / by_name[p_name]["C_OH_1000ps"])
        self.assertAlmostEqual(min(ratios), 4.2, delta=0.15)
        self.assertAlmostEqual(max(ratios), 7.2, delta=0.15)

    def test_C6_cifs_and_genice3_plugin(self):
        import gemmi
        import networkx as nx
        import numpy as np

        mf = _load_make_figures()
        cifs = sorted((REPO / "cifs").glob("*.cif"))
        self.assertEqual(len(cifs), 6)

        for path in cifs:
            txt = path.read_text(encoding="utf-8")
            asym_count = sum(
                1
                for ln in txt.splitlines()
                for p in [ln.split()]
                if len(p) >= 5 and p[0].startswith("O") and p[1] == "O"
            )
            st = gemmi.read_small_structure(str(path))
            sites = st.get_all_unit_cell_sites()
            M, fr_mf = mf.load_cif(str(path))
            fr_g = np.array([[s.fract.x % 1.0, s.fract.y % 1.0, s.fract.z % 1.0] for s in sites])
            if "_iceP_" in path.name:
                self.assertEqual(asym_count, 13, path.name)
                self.assertEqual(len(sites), 25, path.name)
            else:
                self.assertEqual(asym_count, 5, path.name)
                self.assertEqual(len(sites), 21, path.name)

            # load_cif matches gemmi identically
            self.assertEqual(len(fr_mf), len(fr_g))
            max_err = 0.0
            for p in fr_mf:
                df = fr_g - p
                df -= np.round(df)
                max_err = max(max_err, float(np.linalg.norm(df @ M, axis=1).min()))
            self.assertLess(max_err, 1e-4, path.name)

            # No colliding atoms
            min_oo = 99.0
            for i in range(len(fr_g)):
                df = fr_g - fr_g[i]
                df -= np.round(df)
                d = np.linalg.norm(df @ M, axis=1)
                d[i] = 99.0
                min_oo = min(min_oo, float(d.min()))
            self.assertGreater(min_oo, 2.50, path.name)

        # Parse genice3/iceP.py directly without requiring genice3 installed in test env
        src = (REPO / "genice3" / "iceP.py").read_text(encoding="utf-8")
        self.assertIn("Matsumoto 2026", src)
        p_match = re.search(r'pairs_str\s*=\s*"""(.*?)"""', src, flags=re.DOTALL)
        w_match = re.search(r'waters\s*=\s*np\.fromstring\(\s*"""(.*?)"""', src, flags=re.DOTALL)
        self.assertIsNotNone(p_match)
        self.assertIsNotNone(w_match)
        edges = [
            (int(ln.split()[0]), int(ln.split()[1]))
            for ln in p_match.group(1).splitlines()
            if len(ln.split()) == 2
        ]
        waters = np.fromstring(w_match.group(1), sep=" ").reshape(-1, 3)
        self.assertEqual(waters.shape, (25, 3))
        self.assertEqual(len(edges), 50)
        G = nx.Graph(edges)
        self.assertEqual(G.number_of_nodes(), 25)
        self.assertEqual(G.number_of_edges(), 50)
        self.assertTrue(nx.is_connected(G))
        self.assertTrue(all(G.degree(n) == 4 for n in G.nodes()))

        # Verify PBC distance, zero 3D triangles, and tetrahedral order q_tet
        M_p, _ = mf.load_cif(str(REPO / "cifs" / "spce_iceP_280K_6.4GPa_Z25_SG2.cif"))
        adj = {i: [] for i in range(25)}
        dists = []
        for u, v in edges:
            df = waters[v] - waters[u]
            df -= np.round(df)
            vec = df @ M_p
            d = float(np.linalg.norm(vec))
            dists.append(d)
            adj[u].append((v, vec))
            adj[v].append((u, -vec))
        self.assertLess(max(dists), 3.10)

        tris = set()
        for u in range(25):
            for v, v1 in adj[u]:
                for w, v2 in adj[v]:
                    for u2, v3 in adj[w]:
                        if u2 == u and np.linalg.norm(v1 + v2 + v3) < 0.1:
                            tris.add(tuple(sorted((u, v, w))))
        self.assertEqual(len(tris), 0)

        qs = []
        for v in range(25):
            vecs = [vec / np.linalg.norm(vec) for _, vec in adj[v]]
            q = 1.0
            for i in range(4):
                for j in range(i + 1, 4):
                    ct = np.clip(np.dot(vecs[i], vecs[j]), -1.0, 1.0)
                    q -= (3.0 / 8.0) * (ct + 1.0 / 3.0) ** 2
            qs.append(q)
        self.assertGreater(qs[0], 0.70)
        self.assertGreater(float(np.mean(qs)), 0.65)

    def test_C1_manuscript_sync_and_style(self):
        en = (REPO / "manuscript" / "M2026L.tex").read_text(encoding="utf-8")
        ja = (REPO / "manuscript" / "M2026L_ja.tex").read_text(encoding="utf-8")
        jamd = (REPO / "manuscript" / "M2026L_ja.md").read_text(encoding="utf-8")

        shared_tokens = [
            "0.9986",
            "0.9949",
            "0.986",
            "0.798",
            "0.720",
            "3.715",
            "3.970",
            "3.795",
            "4.075",
            "0.325",
            "0.187",
            "0.273",
            "0.173",
            "claims.yaml",
            "iceP.py",
        ]
        for tok in shared_tokens:
            self.assertIn(tok, en, f"Missing {tok} in M2026L.tex")
            self.assertIn(tok, ja, f"Missing {tok} in M2026L_ja.tex")
            self.assertIn(tok, jamd, f"Missing {tok} in M2026L_ja.md")

        self.assertIn("Ice P", en)
        self.assertIn("氷 P", ja)
        self.assertIn("氷 P", jamd)

        self.assertTrue((REPO / "manuscript" / "M2026L-preprint.tex").exists())

        swh_rel = "swh:1:rel:368655c7d52264fef8854349c4f1f3f72d52030a"
        for rel in [
            "CITATION.cff",
            "codemeta.json",
            "AGENTS.md",
            "llms.txt",
            "README.md",
            "manuscript/M2026L.tex",
            "manuscript/M2026L_ja.tex",
            "manuscript/M2026L_ja.md",
        ]:
            self.assertIn(swh_rel, (REPO / rel).read_text(encoding="utf-8"), f"Missing SWHID in {rel}")

        for label, text in [("M2026L.tex", en), ("M2026L_ja.tex", ja), ("M2026L_ja.md", jamd)]:
            self.assertNotIn("EXPLORATION.md", text, f"Unexpected EXPLORATION.md in {label}")
            self.assertNotIn("TODO", text, f"Leftover TODO in {label}")
            self.assertNotIn("??", text, f"Unresolved ?? in {label}")

        # Prose em-dash hygiene in English TeX
        self.assertNotIn("—", en)
        self.assertNotIn("---", en)
        self.assertNotIn("falls to", en)
        self.assertNotIn("drops further", en)


if __name__ == "__main__":
    unittest.main()
