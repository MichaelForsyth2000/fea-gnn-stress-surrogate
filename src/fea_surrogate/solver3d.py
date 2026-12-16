"""3D linear elasticity on a tetrahedral mesh from part3d.load_part.

Units: mm, N and MPa. Fixed faces are fully clamped. Each load is a total
force in N, spread evenly as a traction (force / area) over its faces.
"""
import numpy as np
from skfem import (Basis, ElementTetP1, ElementTetP2, ElementVector,
                   FacetBasis, LinearForm, asm, condense, solve)
from skfem.helpers import sym_grad
from skfem.models.elasticity import lame_parameters, linear_elasticity, linear_stress

from fea_surrogate.part3d import facet_area, select_facets

COMPONENTS = [("sxx", 0, 0), ("syy", 1, 1), ("szz", 2, 2),
              ("sxy", 0, 1), ("syz", 1, 2), ("sxz", 0, 2)]


def von_mises(s):
    """Von Mises stress from a dict of the six stress components."""
    return np.sqrt(0.5 * ((s["sxx"] - s["syy"])**2 + (s["syy"] - s["szz"])**2
                          + (s["szz"] - s["sxx"])**2)
                   + 3 * (s["sxy"]**2 + s["syz"]**2 + s["sxz"]**2))


def solve_part(mesh, config, order=2):
    """Solve one load case.

    order 1 = linear tets (fast but too stiff in bending: "locking")
    order 2 = quadratic tets (what commercial codes default to)

    Returns a dict of nodal fields: u (N, 3) in mm, the six stresses and
    von_mises (N,) in MPa, plus dofs (number of unknowns).
    """
    element = ElementVector(ElementTetP2() if order == 2 else ElementTetP1())
    basis = Basis(mesh, element)
    E, nu = config["material"]["E"], config["material"]["nu"]
    lam, mu = lame_parameters(E, nu)
    K = asm(linear_elasticity(lam, mu), basis)

    f = np.zeros(basis.N)
    for load in config["loads"]:
        facets = select_facets(mesh, load)
        traction = np.array(load["force_N"], dtype=float) / facet_area(mesh, facets)

        @LinearForm
        def spread(v, w, t=traction):
            return t[0] * v[0] + t[1] * v[1] + t[2] * v[2]

        f += asm(spread, FacetBasis(mesh, element, facets=facets))

    fixed = np.concatenate([select_facets(mesh, s) for s in config["fixed"]])
    D = basis.get_dofs(facets=fixed).all()
    u = solve(*condense(K, f, D=D))

    # stresses at the quadrature points, then smoothed onto the corner nodes
    s = linear_stress(lam, mu)(sym_grad(basis.interpolate(u)))
    p1 = basis.with_element(ElementTetP1())
    out = {name: p1.project(s[i, j]) for name, i, j in COMPONENTS}
    out["von_mises"] = von_mises(out)

    n = mesh.p.shape[1]
    out["u"] = np.column_stack([u[basis.nodal_dofs[k]][:n] for k in range(3)])
    out["dofs"] = basis.N
    return out


def point_value(mesh, field, point):
    """Value of a nodal field at the node nearest to a point."""
    d = np.linalg.norm(mesh.p.T - np.asarray(point, dtype=float), axis=1)
    return float(field[np.argmin(d)])