"""2D plane-stress linear elasticity with scikit-fem.

Units: mm and MPa (N/mm^2), so stresses come out in MPa.
"""
import numpy as np
from skfem import (Basis, ElementTriP1, ElementTriP2, ElementVector,
                   FacetBasis, LinearForm, MeshTri, asm, condense, solve)
from skfem.helpers import sym_grad
from skfem.models.elasticity import (lame_parameters, linear_elasticity,
                                     linear_stress)


def solve_plate(mesh, load=(100.0, 0.0), support="clamped", E=210e3, nu=0.3):
    """Solve a plate meshed by geometry.make_mesh.

    load     traction (tx, ty) in MPa on the right edge
    support  "clamped": left edge fixed in x and y (a bracket bolted to a wall)
             "roller":  left edge fixed in x only, plus one node fixed in y
                        (lets the plate contract freely, for the Kirsch check)

    Returns a dict of nodal fields: u (N, 2) in mm, and sxx, syy, sxy,
    von_mises (N,) in MPa.
    """
    m = MeshTri(np.ascontiguousarray(mesh["points"].T),
                np.ascontiguousarray(mesh["triangles"].T))
    e = ElementVector(ElementTriP2())        # quadratic: much better stresses
    basis = Basis(m, e)

    # plane stress: swap lambda for the plane-stress value
    lam, mu = lame_parameters(E, nu)
    lam = 2 * lam * mu / (lam + 2 * mu)
    K = asm(linear_elasticity(lam, mu), basis)

    width = mesh["points"][:, 0].max()
    tol = 1e-6 * width
    right = m.facets_satisfying(lambda x: x[0] > width - tol)
    tx, ty = load

    @LinearForm
    def traction(v, w):
        return tx * v[0] + ty * v[1]

    f = asm(traction, FacetBasis(m, e, facets=right))

    left = basis.get_dofs(lambda x: x[0] < tol)
    if support == "clamped":
        fixed = left.all()
    elif support == "roller":
        corner = basis.get_dofs(lambda x: (x[0] < tol) & (x[1] < tol))
        fixed = np.concatenate([left.all("u^1"), corner.all("u^2")])
    else:
        raise ValueError(f"unknown support {support!r}")

    u = solve(*condense(K, f, D=fixed))

    # stresses at the quadrature points, then smoothed onto the P1 nodes
    C = linear_stress(lam, mu)
    s = C(sym_grad(basis.interpolate(u)))
    p1 = basis.with_element(ElementTriP1())
    sxx, syy, sxy = (p1.project(s[i, j]) for i, j in [(0, 0), (1, 1), (0, 1)])
    vm = np.sqrt(sxx**2 - sxx * syy + syy**2 + 3 * sxy**2)

    ux = u[basis.nodal_dofs[0]]
    uy = u[basis.nodal_dofs[1]]
    n = len(mesh["points"])
    return {"u": np.column_stack([ux[:n], uy[:n]]), "sxx": sxx, "syy": syy,
            "sxy": sxy, "von_mises": vm}
