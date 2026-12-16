"""Command-line tool: 3D FEA (and optional topology optimisation) of a STEP or STL part.

    fea-run part.step --config loads.json
    fea-run part.stl --config loads.json --optimise 0.3

Writes into --out (default: results/<part name>/):
    stress.vtu          displacement + von Mises on the part (open in ParaView)
    summary.json        key numbers
and with --optimise:
    optimised.step/.stl the optimised solid
    optimised.vtu       its P2 re-check
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from fea_surrogate.part3d import load_config, load_part, part_volume, write_vtu
from fea_surrogate.solver3d import solve_part


def summarise(mesh, result, config):
    """Key numbers from one solve."""
    peak = float(result["von_mises"].max())
    where = mesh.p[:, int(np.argmax(result["von_mises"]))]
    summary = {
        "nodes": int(mesh.p.shape[1]),
        "unknowns": int(result["dofs"]),
        "volume_mm3": round(part_volume(mesh), 1),
        "max_displacement_mm": round(float(np.linalg.norm(result["u"], axis=1).max()), 4),
        "peak_von_mises_MPa": round(peak, 1),
        "peak_location_mm": [round(float(v), 2) for v in where],
    }
    if "yield_MPa" in config["material"]:
        summary["safety_factor"] = round(config["material"]["yield_MPa"] / peak, 2)
    return summary


def run(part_path, config_path, out=None, order=2, mesh_size=None, optimise=None,
        cube_size=2.0, iterations=80):
    config = load_config(config_path)
    out = Path(out or Path("results") / Path(part_path).stem)
    out.mkdir(parents=True, exist_ok=True)
    size = mesh_size or config.get("mesh_size", 4.0)

    start = time.perf_counter()
    mesh = load_part(part_path, mesh_size=size)
    result = solve_part(mesh, config, order=order)
    write_vtu(out / "stress.vtu", mesh, {"displacement": result["u"],
                                         "von_mises": result["von_mises"]})
    summary = {"part": str(part_path), "order": order, "mesh_size_mm": size,
               "original": summarise(mesh, result, config)}
    print(f"solved {Path(part_path).name}: peak von Mises "
          f"{summary['original']['peak_von_mises_MPa']} MPa, max displacement "
          f"{summary['original']['max_displacement_mm']} mm "
          f"({time.perf_counter() - start:.1f} s)")

    if optimise:
        from fea_surrogate.topopt3d import Domain, export_solid, voxel_grid
        from fea_surrogate.topopt3d import optimise as simp

        start = time.perf_counter()
        domain = Domain(mesh, config, element_size=cube_size)
        rho, _, _, _ = simp(domain, optimise, iterations=iterations, verbose=False)
        export_solid(domain, voxel_grid(domain, rho), out / "optimised.step", out / "optimised.stl")
        solid = load_part(out / "optimised.step", mesh_size=cube_size)
        check = solve_part(solid, config, order=order)
        write_vtu(out / "optimised.vtu", solid, {"displacement": check["u"],
                                                 "von_mises": check["von_mises"]})
        summary["optimised"] = summarise(solid, check, config)
        summary["optimised"]["material_kept_pct"] = round(
            100 * summary["optimised"]["volume_mm3"] / summary["original"]["volume_mm3"], 1)
        print(f"optimised to {summary['optimised']['material_kept_pct']}% material: peak von Mises "
              f"{summary['optimised']['peak_von_mises_MPa']} MPa, max displacement "
              f"{summary['optimised']['max_displacement_mm']} mm "
              f"({time.perf_counter() - start:.1f} s)")

    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved results in {out}/")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="fea-run", description="3D FEA and topology optimisation of a STEP or STL part.")
    parser.add_argument("part", help="a .step, .stp or .stl file (mm)")
    parser.add_argument("--config", required=True, help="JSON file with material, fixed faces and loads")
    parser.add_argument("--out", help="output folder (default results/<part name>/)")
    parser.add_argument("--order", type=int, choices=[1, 2], default=2, help="tet order (default 2)")
    parser.add_argument("--mesh-size", type=float, help="max tet size in mm (default from config)")
    parser.add_argument("--optimise", type=float, metavar="VOLFRAC",
                        help="also run topology optimisation, keeping this fraction of material")
    parser.add_argument("--cube-size", type=float, default=2.0, help="cube size for optimisation (mm)")
    parser.add_argument("--iterations", type=int, default=80)
    args = parser.parse_args(argv)
    run(args.part, args.config, out=args.out, order=args.order, mesh_size=args.mesh_size,
        optimise=args.optimise, cube_size=args.cube_size, iterations=args.iterations)


if __name__ == "__main__":
    main()
    