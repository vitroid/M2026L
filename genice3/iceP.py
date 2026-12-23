"""
Hypothetical ice P (partially plastic high-pressure ice, Z = 25, P-1).

Ice P is a periodic antiphase-boundary superlattice of same-handed ice R slabs
with one 12-coordinated icosahedral rotor cavity per primitive unit cell (site 0
at fractional coordinate (0.5, 0.5, 0.5), Wyckoff 1h).

To satisfy the Bernal-Fowler ice rules across every site for molecular dynamics
initialization, the explicit ``pairs`` list bonds the cavity water (site 0) to
four tetrahedral neighbors on its surrounding icosahedral cage (q_rotor =
0.768), forming a strictly 4-regular, connected, triangle-free hydrogen-bond
graph (50 undirected edges over 25 sites; mean q_tet = 0.667, min q_tet =
0.397, max O-O distance = 3.052 A, zero 3D PBC triangles).

Because the primitive cell contains an odd number of molecules (Z = 25), use
even supercell replications (e.g., ``--rep 2 2 2``) when exact zero net dipole
moment is required by depolarization.

Data Source

[P] Matsumoto, M. Ice P: A Partially Plastic High-Pressure Ice (Z = 25/50)
from Supercooled Water (2026), cifs/spce_iceP_280K_6.4GPa_Z25_SG2.cif
(SPC/E, 280 K, 6.4 GPa, symmetrized primitive P-1 cell).
"""

desc = {
    "ref": {"P": "Matsumoto 2026"},
    "brief": "Hypothetical ice P (partially plastic ice, Z = 25, P-1).",
    "test": ({"options": "--rep 2 2 2"},),
}

import genice3.unitcell
import networkx as nx
import numpy as np
from genice3.util import cellvectors


class UnitCell(genice3.unitcell.UnitCell):
    """
    iceP unit cell definition (primitive P-1 cell, Z = 25, explicit 4-regular pairs).
    """

    def __init__(self, **kwargs):
        pairs_str = """
        0 7
        0 8
        0 12
        0 20
        1 2
        1 6
        1 17
        1 20
        2 3
        2 10
        2 21
        3 4
        3 8
        3 22
        4 5
        4 9
        4 23
        5 7
        5 11
        5 24
        6 7
        6 13
        6 22
        7 14
        8 9
        8 24
        9 11
        9 16
        10 11
        10 12
        10 15
        11 18
        12 13
        12 16
        13 15
        13 18
        14 15
        14 17
        14 19
        15 23
        16 17
        16 21
        17 22
        18 19
        18 23
        19 20
        19 24
        20 21
        21 22
        23 24
        """.split(
            "\n"
        )
        pairs = []
        for line in pairs_str:
            cols = line.split()
            if len(cols) == 2:
                pairs.append((int(cols[0]), int(cols[1])))

        graph = nx.Graph(pairs)

        waters = np.fromstring(
            """
        0.500000 0.500000 0.500000
        0.867046 0.651927 0.000711
        0.195810 0.918944 0.076878
        0.494693 0.678738 0.098585
        0.702139 0.016701 0.131321
        0.486731 0.306020 0.193766
        0.849411 0.468540 0.193903
        0.126435 0.250379 0.275133
        0.261383 0.671094 0.280875
        0.005927 0.916538 0.342589
        0.517878 0.055946 0.378837
        0.712484 0.729264 0.411357
        0.862112 0.333340 0.466701
        0.137888 0.666660 0.533299
        0.287516 0.270736 0.588643
        0.482122 0.944054 0.621163
        0.994073 0.083462 0.657411
        0.738617 0.328906 0.719125
        0.873565 0.749621 0.724867
        0.150589 0.531460 0.806097
        0.513269 0.693980 0.806234
        0.297861 0.983299 0.868679
        0.505307 0.321262 0.901415
        0.804190 0.081056 0.923122
        0.132954 0.348073 0.999289
        """,
            sep=" ",
        ).reshape(-1, 3)

        coord = "relative"

        cell = cellvectors(
            a=0.719060,
            b=0.722000,
            c=0.982970,
            A=110.232,
            B=110.395,
            C=92.035,
        )

        super().__init__(
            cell=cell,
            lattice_sites=waters,
            coord=coord,
            graph=graph,
            **kwargs,
        )
