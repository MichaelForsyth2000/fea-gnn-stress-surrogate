"""3D topology optimisation (SIMP) for an imported part.

Same method as topopt.py, in 3D:
  - the part's bounding box is split into cubes (8-node hex elements)
  - cubes whose centre is outside the part (e.g. inside a bolt hole) stay empty
  - the same JSON config gives the fixed faces and loads
  - SIMP + density filter + Heaviside projection + optimality criteria,
    keeping the volume fixed
The result is turned back into a solid (a union of the solid cubes) and saved
as STEP and STL, so it can be re-checked with the P2 tet solver in solver3d.
"""
import gmsh
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial import cKDTree
from skfem import (Basis, BilinearForm, ElementHex1, ElementVector,
                   FacetBasis, LinearForm, MeshHex, asm, condense, solve)
from skfem.helpers import ddot, eye, sym_grad, trace
from skfem.models.elasticity import lame_parameters

from fea_surrogate.part3d import select_facets

E_MIN = 1e-6


def inside_part(mesh, points, candidates=16):
    """True for each point (n, 3) that lies inside the tet mesh of a part."""
    corners = mesh.p[:, mesh.t]                      # (3, 4, n_tets)
    tree = cKDTree(corners.mean(axis=1).T)
    _, near = tree.query(points, k=min(candidates, mesh.t.shape[1]))
    inside = np.zeros(len(points), dtype=bool)
    for k in range(near.shape[1]):
        c = corners[:, :, near[:, k]]                # (3, 4, n_points)
        T = c[:, 1:, :] - c[:, :1, :]                # (3, 3, n_points)
        rhs = points.T - c[:, 0, :]
        lam = np.linalg.solve(T.transpose(2, 0, 1), rhs.T[:, :, None])[:, :, 0]
        inside |= np.all(lam >= -1e-9, axis=1) & (lam.sum(axis=1) <= 1 + 1e-9)
    return inside


class Domain:
    """Hex grid over the part, with supports, loads and the density filter."""

    def __init__(self, part_mesh, config, element_size=2.5, rmin=None):
        lo, hi = part_mesh.p.min(axis=1), part_mesh.p.max(axis=1)
        n = np.maximum(np.round((hi - lo) / element_size).astype(int), 1)
        self.mesh = MeshHex.init_tensor(*(np.linspace(lo[i], hi[i], n[i] + 1) for i in range(3)))
        self.size = (hi - lo) / n
        # 2x2x2 Gauss points is exact for these box-shaped elements (default uses 64)
        self.basis = Basis(self.mesh, ElementVector(ElementHex1()), intorder=2)
        self.lam, self.mu = lame_parameters(config["material"]["E"], config["material"]["nu"])

        # every element's 24 x 24 stiffness matrix at full density, stored once,
        # so each iteration only rescales them (like the 88-line code)
        @BilinearForm
        def stiffness(u, v, w):
            return ddot(self.stress_tensor(sym_grad(u)), sym_grad(v))

        self.Ke = stiffness.coo_data(self.basis).tolocal()   # (n_elements, 24, 24)
        self.edofs = self.basis.element_dofs.T               # (n_elements, 24)
        self.rows = np.broadcast_to(self.edofs[:, :, None], self.Ke.shape).ravel()
        self.cols = np.broadcast_to(self.edofs[:, None, :], self.Ke.shape).ravel()

        centres = self.mesh.p[:, self.mesh.t].mean(axis=1).T
        self.active = inside_part(part_mesh, centres)
        self.n_elements = len(centres)

        self.f = np.zeros(self.basis.N)
        for load in config["loads"]:
            facets = select_facets(self.mesh, load)
            t = np.array(load["force_N"], dtype=float) / facet_area_quads(self.mesh, facets)

            @LinearForm
            def spread(v, w, t=t):
                return t[0] * v[0] + t[1] * v[1] + t[2] * v[2]

            self.f += asm(spread, FacetBasis(self.mesh, self.basis.elem, facets=facets))
        fixed = np.concatenate([select_facets(self.mesh, s) for s in config["fixed"]])
        self.fixed = self.basis.get_dofs(facets=fixed).all()
        self.loaded_nodes = np.unique(self.mesh.facets[:, select_facets(self.mesh, config["loads"][0])])

        rmin = rmin or 1.5 * element_size
        tree = cKDTree(centres)
        pairs = tree.sparse_distance_matrix(tree, rmin, output_type="coo_matrix")
        m = self.n_elements
        self.H = csr_matrix((rmin - pairs.data, (pairs.row, pairs.col)), shape=(m, m)) + \
            csr_matrix((np.full(m, rmin), (np.arange(m), np.arange(m))), shape=(m, m))
        self.Hs = np.asarray(self.H.sum(axis=1)).ravel()

    def stress_tensor(self, eps):
        return 2 * self.mu * eps + self.lam * eye(trace(eps), 3)

    def solve(self, density, penal=3.0):
        """FEA with element stiffness E_MIN + density^p (1 - E_MIN).
        Returns u, compliance and each element's strain energy at full stiffness."""
        scale = E_MIN + density**penal * (1 - E_MIN)
        K = coo_matrix(((self.Ke * scale[:, None, None]).ravel(), (self.rows, self.cols)),
                       shape=(self.basis.N, self.basis.N)).tocsr()
        u = solve(*condense(K, self.f, D=self.fixed))
        ue = u[self.edofs]
        e = np.einsum("ei,eij,ej->e", ue, self.Ke, ue)
        return u, float(self.f @ u), e

    def filter(self, x):
        rho = (self.H @ x) / self.Hs
        return np.where(self.active, rho, 0.0)

    def physical(self, x, beta=None):
        """Filtered densities, then (if beta is set) pushed towards 0 or 1 by a
        smooth Heaviside projection. Returns the densities and d(physical)/d(filtered)."""
        rho = self.filter(x)
        if beta is None:
            return rho, np.ones_like(rho)
        eta = 0.5
        denom = np.tanh(beta * eta) + np.tanh(beta * (1 - eta))
        rho_bar = (np.tanh(beta * eta) + np.tanh(beta * (rho - eta))) / denom
        slope = beta * (1 - np.tanh(beta * (rho - eta))**2) / denom
        return np.where(self.active, rho_bar, 0.0), slope

    def compliance_and_gradient(self, x, penal=3.0, beta=None):
        rho, slope = self.physical(x, beta)
        u, c, e = self.solve(rho, penal)
        dc_drho = -penal * rho**(penal - 1) * (1 - E_MIN) * e * self.active
        return c, self.H.T @ (dc_drho * slope / self.Hs), u

    def tip_deflection(self, u, axis=2):
        """Mean deflection of the first loaded face along an axis (mm)."""
        return float(np.mean(u[self.basis.nodal_dofs[axis][self.loaded_nodes]]))


def facet_area_quads(mesh, facets):
    """Total area of quad facets of a hex mesh (mm^2)."""
    a, b, c, d = (mesh.p[:, mesh.facets[k, facets]] for k in range(4))
    tri = lambda p, q, r: 0.5 * np.linalg.norm(np.cross((q - p).T, (r - p).T), axis=1)
    return float((tri(a, b, c) + tri(a, c, d)).sum())


def optimise(domain, volfrac=0.3, penal=3.0, iterations=100, move=0.2, verbose=True,
             projection=True):
    """SIMP + optimality criteria. volfrac is a fraction of the part's own volume.

    With projection=True the densities go through a Heaviside projection whose
    sharpness beta doubles every quarter of the run (1, 2, 4, 8), so the design
    ends up almost all solid or empty instead of grey. Once beta is 4 or more
    the move limit drops to 0.05, because a sharp projection makes big steps
    unstable (I tried beta up to 16 with move 0.2 and it broke the load path).
    """
    stage = max(iterations // 4, 1)
    x = np.where(domain.active, volfrac, 0.0)
    target = volfrac * domain.active.mean()
    history = []
    for it in range(1, iterations + 1):
        beta = 2.0 ** min((it - 1) // stage, 3) if projection else None
        step = move if beta is None or beta < 4 else min(move, 0.05)
        c, dc, u = domain.compliance_and_gradient(x, penal, beta)
        _, slope = domain.physical(x, beta)
        dv = domain.H.T @ (domain.active * slope / domain.Hs)
        lo, hi = 1e-9, 1e9
        while (hi - lo) / (hi + lo) > 1e-4:
            mid = 0.5 * (lo + hi)
            x_new = np.clip(x * np.sqrt(np.maximum(-dc, 0) / (mid * np.maximum(dv, 1e-12))),
                            np.maximum(0, x - step), np.minimum(1, x + step))
            x_new = np.where(domain.active, x_new, 0.0)
            if domain.physical(x_new, beta)[0].mean() > target:
                lo = mid
            else:
                hi = mid
        change = np.abs(x_new - x).max()
        x = x_new
        history.append(c)
        if verbose and (it % 10 == 0 or it == 1):
            print(f"  iteration {it:3d}  compliance {c:10.2f}  change {change:.3f}"
                  + (f"  beta {beta:.0f}" if beta else ""))
    rho, _ = domain.physical(x, beta)
    u, c, _ = domain.solve(rho, penal)
    return rho, u, c, history


def check_gradient(part_mesh, config, seed=0, n_checks=5, step=1e-6, beta=4.0):
    """Finite-difference check of the analytic gradient (with projection) on a coarse grid."""
    domain = Domain(part_mesh, config, element_size=10.0)
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.3, 0.9, domain.n_elements)
    _, dc, _ = domain.compliance_and_gradient(x, beta=beta)
    worst = 0.0
    for i in rng.choice(np.where(domain.active)[0], n_checks, replace=False):
        xp, xm = x.copy(), x.copy()
        xp[i] += step
        xm[i] -= step
        fd = (domain.compliance_and_gradient(xp, beta=beta)[0]
              - domain.compliance_and_gradient(xm, beta=beta)[0]) / (2 * step)
        worst = max(worst, abs(fd - dc[i]) / abs(fd))
    return worst


def voxel_grid(domain, rho, threshold=0.5):
    """Solid cubes as a 3D boolean grid, cleaned up so it makes one proper solid.

    1. keep only the biggest connected piece (floating bits can't carry load
       and make the re-check FEA singular)
    2. where two cubes touch only along an edge or at a corner, fill a cube
       next to them, otherwise the surface is not watertight (non-manifold)
    """
    from scipy import ndimage

    centres = domain.mesh.p[:, domain.mesh.t].mean(axis=1).T
    lo = domain.mesh.p.min(axis=1)
    ijk = np.floor((centres - lo) / domain.size).astype(int)
    grid = np.zeros(ijk.max(axis=0) + 1, dtype=bool)
    grid[tuple(ijk[rho > threshold].T)] = True

    labels, n = ndimage.label(grid)          # face-connected pieces
    if n > 1:
        sizes = ndimage.sum(grid, labels, range(1, n + 1))
        grid = labels == 1 + int(np.argmax(sizes))

    for _ in range(10):
        changed = False
        g = np.pad(grid, 1)
        for a, b in [(0, 1), (0, 2), (1, 2)]:               # edge-only contacts
            for flip in [False, True]:
                s00 = [slice(None, -1)] * 3
                s11 = [slice(None, -1)] * 3
                s01 = [slice(None, -1)] * 3
                s10 = [slice(None, -1)] * 3
                s11[a] = s11[b] = slice(1, None)
                s01[b] = slice(1, None)
                s10[a] = slice(1, None)
                p, q, r, t = (g[tuple(x)] for x in (s00, s11, s01, s10))
                if flip:
                    p, q, r, t = r, t, p, q
                bad = p & q & ~r & ~t
                if bad.any():
                    target = s01 if not flip else s00
                    view = g[tuple(target)]
                    view |= bad
                    changed = True
        corners = [(0, 0, 0), (1, 1, 1)], [(1, 0, 0), (0, 1, 1)], [(0, 1, 0), (1, 0, 1)], [(0, 0, 1), (1, 1, 0)]
        for c1, c2 in corners:                              # corner-only contacts
            sl = lambda c: tuple(slice(o, None if o else -1) for o in c)
            box = [g[sl((i, j, k))] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
            count = sum(x.astype(int) for x in box)
            bad = g[sl(c1)] & g[sl(c2)] & (count == 2)
            if bad.any():
                view = g[sl((c1[0], c1[1], c2[2]))]
                view |= bad
                changed = True
        grid = g[1:-1, 1:-1, 1:-1]
        if not changed:
            break
    return grid


def export_solid(domain, grid, step_path, stl_path, stl_size=2.0):
    """Turn the solid cubes into one solid and save it as STEP and STL.

    Runs of solid cubes along x are merged into one box first, so OpenCASCADE
    has far fewer boxes to fuse.
    """
    lo = domain.mesh.p.min(axis=1)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        boxes = []
        for j in range(grid.shape[1]):
            for k in range(grid.shape[2]):
                row = np.where(grid[:, j, k])[0]
                if len(row) == 0:
                    continue
                breaks = np.where(np.diff(row) > 1)[0]
                starts = np.r_[row[0], row[breaks + 1]]
                ends = np.r_[row[breaks], row[-1]]
                for s, e in zip(starts, ends):
                    x0 = lo + np.array([s, j, k]) * domain.size
                    dx = np.array([e - s + 1, 1, 1]) * domain.size
                    boxes.append((3, gmsh.model.occ.addBox(*x0, *dx)))
        if len(boxes) > 1:
            gmsh.model.occ.fuse(boxes[:1], boxes[1:])
        gmsh.model.occ.synchronize()
        gmsh.write(str(step_path))
        gmsh.option.setNumber("Mesh.MeshSizeMax", stl_size)
        gmsh.model.mesh.generate(2)
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.write(str(stl_path))
    finally:
        gmsh.finalize()
    