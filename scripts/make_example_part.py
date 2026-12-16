"""Make a simple example bracket as a STEP file and an STL file.

Plate 120 x 30 x 10 mm with a 12 mm through hole. Made in gmsh's OpenCASCADE
kernel, so it's my own geometry and safe to commit.
"""
from pathlib import Path

import gmsh

out = Path("examples")
out.mkdir(exist_ok=True)

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
box = gmsh.model.occ.addBox(0, 0, 0, 120, 30, 10)
hole = gmsh.model.occ.addCylinder(60, 15, 0, 0, 0, 10, 6)
gmsh.model.occ.cut([(3, box)], [(3, hole)])
gmsh.model.occ.synchronize()
gmsh.write(str(out / "bracket.step"))

gmsh.option.setNumber("Mesh.MeshSizeMax", 3.0)
gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
gmsh.model.mesh.generate(2)
gmsh.option.setNumber("Mesh.Binary", 1)  # binary STL, smaller and what CAD tools usually export
gmsh.write(str(out / "bracket.stl"))
gmsh.finalize()
print("wrote examples/bracket.step and examples/bracket.stl")