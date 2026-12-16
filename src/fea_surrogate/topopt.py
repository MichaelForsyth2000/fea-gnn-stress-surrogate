"""Density-based topology optimisation (SIMP), written from scratch.

Same plate and supports as the rest of the project: 100 x 40 mm, left edge
clamped, traction on the right edge. The plate is split into small
triangles, each with a density between 0 (empty) and 1 (solid). Stiffness
of each element = E * density^p (p = 3), which makes half-full elements
poor value, so the optimiser is pushed towards solid-or-empty.

Goal: the stiffest layout (lowest compliance = work done by the load) for a
given amount of material. Steps per iteration:
  1. FEA with the current densities
  2. sensitivities: how compliance changes with each element's density
  3. density filter (radius rmin) so features can't be smaller than the mesh
  4. optimality-criteria update, keeping the volume fixed
Based on the method in Sigmund's "99-line" (2001) and Andreassen et al.'s
"88-line" (2011) MATLAB codes, rewritten for triangles in scikit-fem.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from skfem import (Basis, BilinearForm, ElementTriP0, ElementTriP1,
                   ElementVector, FacetBasis, Functional, LinearForm, MeshTri,
                   asm, condense, solve)
from skfem.helpers import ddot, eye, sym_grad, trace
from skfem.models.elasticity import lame_parameters

E_MIN = 1e-6    # stiffness factor of an 'empty' element (avoids a singular K)


class Plate:
    """Fixed parts of the problem: mesh, bases, load vector, supports, filter."""

    def __init__(self, nelx=100, nely=40, width=100.0, height=40.0,
                 load=(0.0, -10.0), E=210e3, nu=0.3, rmin=2.0):
        self.mesh = MeshTri.init_tensor(np.linspace(0, width, nelx + 1),
                                        np.linspace(0, height, nely + 1))
        self.basis = Basis(self.mesh, ElementVector(ElementTriP1()))
        self.basis0 = self.basis.with_element(ElementTriP0())   # one value per element
        lam, mu = lame_parameters(E, nu)
        self.lam, self.mu = 2 * lam * mu / (lam + 2 * mu), mu   # plane stress
        tx, ty = load
        right = self.mesh.facets_satisfying(lambda x: x[0] > width - 1e-9)

        @LinearForm
        def traction(v, w):
            return tx * v[0] + ty * v[1]

        self.f = asm(traction, FacetBasis(self.mesh, self.basis.elem, facets=right))
        self.fixed = self.basis.get_dofs(lambda x: x[0] < 1e-9).all()
        self.right_nodes = np.where(self.mesh.p[0] > width - 1e-9)[0]

        # density filter: weights fall linearly to zero at distance rmin
        centres = self.mesh.p[:, self.mesh.t].mean(axis=1).T
        tree = cKDTree(centres)
        pairs = tree.sparse_distance_matrix(
            tree, rmin, output_type="coo_matrix")
        w = rmin - pairs.data
        n = len(centres)
        self.H = csr_matrix((w, (pairs.row, pairs.col)), shape=(n, n)) + \
            csr_matrix((np.full(n, rmin), (np.arange(n), np.arange(n))), shape=(n, n))
        self.Hs = np.asarray(self.H.sum(axis=1)).ravel()
        self.n_elements = n

    def stress_tensor(self, eps):
        return 2 * self.mu * eps + self.lam * eye(trace(eps), 2)

    def solve(self, density, penal=3.0):
        """FEA with element stiffness factor E_MIN + density^p (1 - E_MIN).
        Returns displacements u, compliance c and per-element strain energy
        at full stiffness."""
        scale = E_MIN + density**penal * (1 - E_MIN)

        @BilinearForm
        def stiffness(u, v, w):
            return w.s * ddot(self.stress_tensor(sym_grad(u)), sym_grad(v))

        K = asm(stiffness, self.basis, s=self.basis0.interpolate(scale))
        u = solve(*condense(K, self.f, D=self.fixed))

        @Functional
        def energy(w):
            return ddot(self.stress_tensor(sym_grad(w["u"])), sym_grad(w["u"]))

        e = energy.elemental(self.basis, u=self.basis.interpolate(u))
        return u, float(self.f @ u), e

    def filter(self, x):
        return (self.H @ x) / self.Hs

    def compliance_and_gradient(self, x, penal=3.0):
        """Compliance of design variables x (before filtering) and its exact
        gradient, including the filter (chain rule)."""
        rho = self.filter(x)
        u, c, e = self.solve(rho, penal)
        dc_drho = -penal * rho**(penal - 1) * (1 - E_MIN) * e
        return c, self.H.T @ (dc_drho / self.Hs), u

    def end_deflection(self, u):
        """Mean downward deflection of the loaded edge, mm."""
        return -float(np.mean(u[self.basis.nodal_dofs[1][self.right_nodes]]))


def optimise(plate, volfrac=0.5, penal=3.0, iterations=80, move=0.2, verbose=True):
    """SIMP + optimality criteria. Returns filtered densities and history."""
    x = np.full(plate.n_elements, volfrac)
    history = []
    for it in range(1, iterations + 1):
        c, dc, u = plate.compliance_and_gradient(x, penal)
        dv = plate.H.T @ (np.ones_like(x) / plate.Hs)   # volume gradient (equal areas)
        lo, hi = 1e-9, 1e9
        while (hi - lo) / (hi + lo) > 1e-4:             # bisection on the Lagrange multiplier
            mid = 0.5 * (lo + hi)
            x_new = np.clip(x * np.sqrt(np.maximum(-dc, 0) / (mid * dv)),
                            np.maximum(0, x - move), np.minimum(1, x + move))
            if plate.filter(x_new).mean() > volfrac:
                lo = mid
            else:
                hi = mid
        change = np.abs(x_new - x).max()
        x = x_new
        history.append(c)
        if verbose and (it % 10 == 0 or it == 1):
            print(f"  iteration {it:3d}  compliance {c:10.2f}  change {change:.3f}")
    rho = plate.filter(x)
    u, c, _ = plate.solve(rho, penal)
    return rho, u, c, history


def check_gradient(seed=0, n_checks=5, step=1e-6):
    """Compare the analytic gradient with finite differences on a small plate.
    Returns the largest relative difference."""
    plate = Plate(nelx=20, nely=8)
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.3, 0.9, plate.n_elements)
    c, dc, _ = plate.compliance_and_gradient(x)
    worst = 0.0
    for i in rng.choice(plate.n_elements, n_checks, replace=False):
        xp, xm = x.copy(), x.copy()
        xp[i] += step
        xm[i] -= step
        fd = (plate.compliance_and_gradient(xp)[0] - plate.compliance_and_gradient(xm)[0]) / (2 * step)
        worst = max(worst, abs(fd - dc[i]) / abs(fd))
    return worst
