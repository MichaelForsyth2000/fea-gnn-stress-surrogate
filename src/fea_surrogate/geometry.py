"""Parametric 2D plate-with-holes geometry and triangle meshing with gmsh.

The part is a rectangular plate, width x height (mm), with circular holes
cut out. Later steps clamp the left edge and load the right edge.
"""
from dataclasses import dataclass

import gmsh
import numpy as np


@dataclass
class Design:
    width: float = 100.0      # mm
    height: float = 40.0      # mm
    holes: tuple = ()         # ((x, y, r), ...) in mm
    mesh_size: float = 2.5    # target element size, mm


def random_design(rng, n_holes, width=100.0, height=40.0,
                  r_min=3.0, r_max=9.0, gap=3.0, mesh_size=2.5):
    """Place n_holes random holes that do not touch each other or the edges.

    gap is the smallest allowed ligament (solid material) between a hole
    and an edge or another hole. Uses simple rejection sampling.
    """
    for _ in range(1000):
        holes = []
        for _ in range(n_holes):
            for _ in range(200):
                r = rng.uniform(r_min, r_max)
                x = rng.uniform(r + gap, width - r - gap)
                y = rng.uniform(r + gap, height - r - gap)
                ok = all(np.hypot(x - xh, y - yh) > r + rh + gap
                         for xh, yh, rh in holes)
                if ok:
                    holes.append((x, y, r))
                    break
        if len(holes) == n_holes:
            return Design(width, height, tuple(holes), mesh_size)
    raise RuntimeError("could not place the holes, try fewer or smaller")


def make_mesh(design, hole_elements=16):
    """Mesh the design with linear triangles.

    Returns a dict with:
      points     (N, 2) node coordinates in mm
      triangles  (M, 3) node indices, counted from 0
      left, right  indices of nodes on the clamped and loaded edges
    """
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)   # quiet
        gmsh.model.add("plate")
        occ = gmsh.model.occ
        plate = occ.addRectangle(0, 0, 0, design.width, design.height)
        disks = [(2, occ.addDisk(x, y, 0, r, r)) for x, y, r in design.holes]
        if disks:
            occ.cut([(2, plate)], disks)
        occ.synchronize()

        gmsh.option.setNumber("Mesh.MeshSizeMax", design.mesh_size)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", hole_elements)  # finer round holes
        gmsh.model.mesh.generate(2)

        tags, coords, _ = gmsh.model.mesh.getNodes()
        points = coords.reshape(-1, 3)[:, :2]
        _, elem_nodes = gmsh.model.mesh.getElementsByType(2)  # 2 = 3-node triangle
    finally:
        gmsh.finalize()

    # gmsh node tags are not 0..N-1, so map them to row numbers
    index = np.zeros(tags.max() + 1, dtype=int)
    index[tags] = np.arange(len(tags))
    triangles = index[elem_nodes.reshape(-1, 3).astype(int)]

    # drop any nodes no triangle uses (e.g. stray geometry points)
    used = np.unique(triangles)
    remap = np.full(len(points), -1)
    remap[used] = np.arange(len(used))
    points, triangles = points[used], remap[triangles]

    tol = 1e-6 * design.width
    return {
        "points": points,
        "triangles": triangles,
        "left": np.where(points[:, 0] < tol)[0],
        "right": np.where(points[:, 0] > design.width - tol)[0],
    }