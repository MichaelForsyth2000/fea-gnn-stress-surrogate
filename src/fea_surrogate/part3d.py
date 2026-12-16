"""Import a 3D part (STEP or STL), mesh it with tetrahedra and pick faces for loads.

STEP files keep the exact CAD surfaces, so gmsh can mesh them directly.
STL files are only triangles, so gmsh first has to rebuild surfaces from them
(classifySurfaces). That only works if the STL is watertight: every triangle
edge must be shared by exactly two triangles.
"""
import json
import math
import warnings
from pathlib import Path

import gmsh
import meshio
import numpy as np
from skfem import MeshTet


def stl_is_watertight(path):
    """True if every edge of the STL is shared by exactly two triangles."""
    with warnings.catch_warnings():  # meshio warns harmlessly while sniffing binary STLs
        warnings.simplefilter("ignore", RuntimeWarning)
        stl = meshio.read(path)
    tri = stl.cells_dict["triangle"]
    # an STL stores each triangle's corners separately, so merge them by position first
    pts = stl.points
    _, ids = np.unique(np.round(pts, 6), axis=0, return_inverse=True)
    tri = ids.reshape(-1)[tri]
    edges = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def _build_from_stl(path, angle_deg=40):
    gmsh.merge(str(path))
    gmsh.model.mesh.classifySurfaces(math.radians(angle_deg), True, True, math.pi)
    gmsh.model.mesh.createGeometry()
    surfaces = [tag for _, tag in gmsh.model.getEntities(2)]
    loop = gmsh.model.geo.addSurfaceLoop(surfaces)
    gmsh.model.geo.addVolume([loop])
    gmsh.model.geo.synchronize()


def load_part(path, mesh_size=4.0, curvature_elements=12):
    """Read a .step/.stp, .brep or .stl file and return a linear tetrahedral MeshTet (mm).

    .brep is OpenCASCADE's own format: same exact surfaces as STEP, but gmsh
    writes it silently, so the dataset scripts use it for temporary files."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".stl" and not stl_is_watertight(path):
        raise ValueError(f"{path.name} is not watertight, so it can't be meshed as a solid")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        if suffix in (".step", ".stp", ".brep"):
            gmsh.model.occ.importShapes(str(path))
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature_elements)
        elif suffix == ".stl":
            _build_from_stl(path)
        else:
            raise ValueError(f"unsupported file type: {suffix}")
        if not gmsh.model.getEntities(3):
            raise ValueError(f"{path.name} has no solid volume")

        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
        gmsh.model.mesh.generate(3)

        tags, coords, _ = gmsh.model.mesh.getNodes()
        points = coords.reshape(-1, 3)
        _, node_tags = gmsh.model.mesh.getElementsByType(4)  # 4 = linear tetrahedron
        lookup = np.zeros(int(tags.max()) + 1, dtype=int)
        lookup[tags.astype(int)] = np.arange(len(tags))
        tets = lookup[node_tags.astype(int)].reshape(-1, 4)
    finally:
        gmsh.finalize()

    # drop nodes that only belonged to surfaces (not used by any tet)
    used = np.unique(tets)
    remap = -np.ones(len(points), dtype=int)
    remap[used] = np.arange(len(used))
    return MeshTet(np.ascontiguousarray(points[used].T), np.ascontiguousarray(remap[tets].T))


def part_volume(mesh):
    """Volume of the meshed part (mm^3), summed over tets."""
    a, b, c, d = (mesh.p[:, mesh.t[k]] for k in range(4))
    return float(np.abs(np.einsum("ij,ij->j", b - a, np.cross((c - a).T, (d - a).T).T)).sum() / 6)


def load_config(path):
    """Read the JSON file that says which faces are fixed and which are loaded."""
    with open(path) as f:
        return json.load(f)


def select_facets(mesh, selector, tol=1e-3):
    """Boundary facets that match one selector from the JSON config.

    {"axis": "x", "at": "min"}          the face at the smallest x
    {"axis": "z", "value": 10}          the face at z = 10
    {"box": [[x0, y0, z0], [x1, y1, z1]]}  every boundary facet inside a box
    """
    p = mesh.p
    if "box" in selector:
        lo, hi = (np.array(c, dtype=float)[:, None] for c in selector["box"])
        test = lambda x: np.all((x >= lo - tol) & (x <= hi + tol), axis=0)
    else:
        i = "xyz".index(selector["axis"])
        if "at" in selector:
            target = p[i].min() if selector["at"] == "min" else p[i].max()
        else:
            target = float(selector["value"])
        span = p[i].max() - p[i].min()
        test = lambda x: np.abs(x[i] - target) < tol * max(span, 1.0)
    facets = mesh.facets_satisfying(test, boundaries_only=True)
    if len(facets) == 0:
        raise ValueError(f"selector {selector} matched no boundary faces")
    return facets


def facet_area(mesh, facets):
    """Total area of a set of triangular facets (mm^2)."""
    a, b, c = (mesh.p[:, mesh.facets[k, facets]] for k in range(3))
    return float(0.5 * np.linalg.norm(np.cross((b - a).T, (c - a).T), axis=1).sum())


def write_vtu(path, mesh, point_data=None):
    """Save the mesh (and any nodal results) for ParaView."""
    meshio.write(
        path,
        meshio.Mesh(mesh.p.T, [("tetra", mesh.t.T)], point_data=point_data or {}),
    )
    