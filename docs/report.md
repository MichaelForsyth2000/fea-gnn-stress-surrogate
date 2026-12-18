# Learning stress fields with graph neural networks: a report

Michael Forsyth

This is the long version of the README. It explains what I built, how I checked it, what worked, what didn't, and what I would do next. Every number here comes from a file in `results/`, and every figure from a script in `scripts/`.

## Contents

1. [Why this project](#1-why-this-project)
2. [The 2D finite element solver and how I checked it](#2-the-2d-finite-element-solver-and-how-i-checked-it)
3. [The 2D dataset](#3-the-2d-dataset)
4. [Baselines](#4-baselines)
5. [The graph neural network](#5-the-graph-neural-network)
6. [Honest tests](#6-honest-tests)
7. [Is it actually faster?](#7-is-it-actually-faster)
8. [Using the surrogate for design](#8-using-the-surrogate-for-design)
9. [Topology optimisation in 2D](#9-topology-optimisation-in-2d)
10. [3D FEA of imported parts](#10-3d-fea-of-imported-parts)
11. [3D topology optimisation and the fea-run command](#11-3d-topology-optimisation-and-the-fea-run-command)
12. [A GNN for 3D brackets](#12-a-gnn-for-3d-brackets)
13. [Real brackets: SimJEB](#13-real-brackets-simjeb)
14. [Testing and CI](#14-testing-and-ci)
15. [Model card](#15-model-card)
16. [What went wrong and what I learned](#16-what-went-wrong-and-what-i-learned)
17. [Limitations and future work](#17-limitations-and-future-work)
18. [Reproduce](#reproduce)
19. [References](#references)

## 1. Why this project

Finite element analysis is the standard way to check whether a part is strong enough, but every design change means a new mesh and a new solve. When you want to compare thousands of options, that gets slow. A surrogate model that predicts the stress field straight from the geometry could screen designs in a fraction of the time, with FEA kept for the final check.

Graph neural networks are a natural fit, because a mesh already *is* a graph: nodes joined by element edges. The MeshGraphNet work from DeepMind [1] showed this for physics simulation. What I wanted to find out for myself was the engineering question underneath: **can I trust it on a part it hasn't seen before?** So the project is built around honest tests on held-out geometry rather than a single accuracy number on a random split.

I wrote everything from the solver up, so I could control the data and check the physics. Nothing here comes from my dissertation or employer.

## 2. The 2D finite element solver and how I checked it

The 2D part is a 100 x 40 mm steel plate (E = 210 GPa, ν = 0.3) with one to three circular holes, clamped on the left edge and loaded by a 10 MPa traction on the right edge in a random direction. I mesh it with gmsh [2] and solve plane-stress linear elasticity with scikit-fem [3], using quadratic (P2) triangles because linear triangles give poor stresses. The stresses are projected onto the corner nodes for plotting and learning.

**Verification against Kirsch.** A small hole in a wide plate in tension has a stress concentration factor of about 3 [4, 5]. For a 200 x 200 mm plate with a 5 mm radius hole, Howland's finite-width value is 3.002. My solver converges to it as the hole mesh is refined (`results/kirsch_check.csv`):

| Elements round the hole | Kt from FEA | Error vs 3.002 |
|---|---|---|
| 16 | 2.933 | -2.3% |
| 32 | 2.977 | -0.8% |
| 64 | 3.003 | +0.03% |
| 128 | 3.010 | +0.3% |

I used 32 elements round each hole for the dataset, since it is within 1% with about 20% fewer nodes than 64.

**A finding I had to design around.** The corners where the clamped edge meets the free edges are stress singularities: the stress there keeps rising as the mesh is refined, so the "peak" stress there is a mesh artefact, not a real number. (A plain plate gave 199 MPa at the corner under a 10 MPa load.) Engineers ignore these points or model the clamp properly. I ignore the 5 mm closest to the clamped edge in every peak-stress metric and in the training loss.

## 3. The 2D dataset

`scripts/make_dataset.py` generates the designs from a fixed seed, so anyone can rebuild them:

- **Main set**: 700 plates with 1 to 3 holes, radius 3 to 9 mm, at least 3 mm of material between holes and edges, and a load direction uniform over all angles. On my Mac the mesh sizes run from 888 to 2,174 nodes and the peak stresses from 24 to 509 MPa.
- **Big holes**: 100 plates with 1 to 2 holes of radius 9 to 12 mm, *outside* the training range, held back as an extrapolation test.

Bending loads (near ±90°) give the highest peaks and pure tension the lowest, which is what you would expect. The whole dataset takes about two minutes to make and is kept in `data/` (gitignored).

## 4. Baselines

A surrogate is only interesting if it beats something simpler, so I built two baselines first (`src/fea_surrogate/baselines.py`):

1. **Per-node gradient-boosted trees** (scikit-learn HistGradientBoosting [6]) predicting von Mises at each node from its position and the load, then with extra hand-made features: the distance to the nearest hole edge, that hole's radius, the direction to it, and the number of holes.
2. **A peak-only model**: trees that predict the peak stress directly from a padded vector of hole positions and radii.

The metrics I used throughout are:

- **field error**: whole-field relative L2 error, outside the clamp zone;
- **peak error**: % error in the peak von Mises stress (reported as mean absolute, with the signed mean as "bias");
- **peak location**: how often the predicted peak is within 5 mm of the true one.

The hole features matter a lot: on the random split they cut the field error from 29.4% to 18.3% and the peak error from 25.5% to 11.0%. That became the number to beat.

## 5. The graph neural network

`src/fea_surrogate/gnn.py` is an encode-process-decode network in the style of MeshGraphNet [1, 7]:

- **nodes** carry position, the load vector and a one-hot node type (interior, clamped edge, loaded edge, free outer edge, hole edge);
- **edges** carry the relative position of the two nodes and their distance;
- 10 rounds of message passing with 64-unit MLPs, residual connections and layer norm;
- the decoder outputs the three stress components, and von Mises is computed from them, so the network can't produce an impossible combination;
- trained with AdamW and a one-cycle learning rate for 60 epochs, batch 8, on PyTorch [8] and PyTorch Geometric [9]. It runs on the Apple GPU (about 25 minutes per model on my MacBook).

**The physics prior.** The first version (the "pure" GNN) lost to the trees, because it blurred the sharp concentrations round the holes. So I gave it a head start: the stress field of a plain plate with *no* holes for the same load, which I get from two reference FEA solves (one horizontal and one vertical load) combined linearly. The prior is both an extra input and the starting point of the output:

> predicted stress = plain-plate stress + learned correction

Now the network only has to learn what the holes change, which is a much smaller and more local job. A test checks that with the decoder zeroed, the output is exactly the prior.

## 6. Honest tests

The splits (`results/headline.csv`, `figures/headline.png`):

- **random**: 80/20 split of the main set (140 test designs);
- **held-out 3 holes**: trained only on 1 and 2 hole designs, tested on all 241 three-hole designs;
- **big holes**: trained on the main set, tested on the 100 big-hole designs.

| Split | Model | Field % | Peak % | Peak within 5 mm |
|---|---|---|---|---|
| random | trees + hole features | 18.3 | 11.0 | 79% |
| random | GNN alone | 25.7 | 17.3 | 69% |
| random | **GNN + prior** | **10.4** | **5.1** | **86%** |
| held-out 3 holes | trees + hole features | 21.1 | 13.7 | 76% |
| held-out 3 holes | GNN alone | 33.0 | 31.0 | 27% |
| held-out 3 holes | **GNN + prior** | **18.3** | **9.0** | **82%** |
| big holes | trees + hole features | 21.5 | 16.1 | 68% |
| big holes | GNN alone | 32.4 | 22.0 | 50% |
| big holes | **GNN + prior** | **13.7** | **6.3** | **83%** |

What I take from this:

- **The physics GNN wins on every split**, and it degrades the least when the geometry changes.
- **The pure GNN is the most fragile.** On three-hole designs its peak stress bias was -28.6%, so it systematically *under*-predicted the peak, which is the unsafe direction. The physics GNN's bias stayed small (-4.4% held-out, -0.1% big holes).
- **The average hides bad cases.** Even the physics GNN's worst single design was 35 to 45% off on the peak. That is why I added an uncertainty margin in step 8.

**Mesh dependence.** I remeshed 40 test designs at half the element size (1.25 mm and 64 elements per hole) and ran the same trained model (`results/finer_mesh.csv`). Field error went from 10.6% to 20.3% and peak error from 5.7% to 17.6%. The reason is that 10 rounds of message passing now cover only half the physical distance, and the edge features are scaled for 2.5 mm elements. So the model is tied to the mesh it was trained on. Training on mixed resolutions, or always remeshing inputs to 2.5 mm, would fix it.

## 7. Is it actually faster?

`scripts/benchmark_speed.py` times each stage per design on my MacBook (`results/speed.csv`):

| Stage | ms per design |
|---|---|
| mesh (gmsh) | 14.9 |
| FEA solve (P2) | 71.2 |
| build graph | 5.3 |
| GNN, CPU | 13.3 |
| GNN, Apple GPU | 9.7 |

The solve alone is about 4 to 5 times faster with the GNN, but you still need a mesh, so end to end it is only about **3x**. In 2D the FEA is already cheap, so the honest conclusion is that a 2D surrogate is a learning exercise rather than a big time saver. The gap grows in 3D, where a P2 solve of a bracket takes seconds.

## 8. Using the surrogate for design

**The task** (`scripts/optimise_holes.py`): put three holes in the plate to remove as much material as possible while keeping the peak stress under 200 MPa in bending (load 0, -10 MPa).

- **GNN screening**: generate 2,000 random layouts, predict the peak with the GNN (75 s), then check the 20 lightest "safe" ones with real FEA.
- **FEA-only search**: random search with real FEA for the same wall-clock time (727 designs).

| Method | Best verified hole area | Peak stress |
|---|---|---|
| GNN screen + FEA check | 711 mm² (17.8% lighter) | 197 MPa |
| FEA-only random search | 632 mm² (15.8% lighter) | 188 MPa |

The surrogate found a lighter design in the same time. But 2 of its 20 "safe" picks were actually over the limit, which is the problem from section 6 turning up in practice.

**A conformal safety margin.** Split conformal prediction [10, 11] gives a margin with a coverage guarantee if the test designs are exchangeable with the calibration designs. I used the ratio of true to predicted peak on held-back designs and took the 90% quantile: **q = 1.116**, so a design only counts as safe if 1.116 x predicted peak < 200 MPa (`scripts/conformal_margin.py`, `results/conformal.csv`).

- Coverage was 90.2% on same-distribution designs and 90.3% on the big-hole designs. It held even though those are outside the training range, which I didn't take for granted.
- With the margin, 19 of 20 picks were truly safe (vs 18), and the best verified design was 664 mm². That's about 7% less material saved than without the margin, but still better than the FEA-only search.

That trade-off, a bit less performance in exchange for a stated safety level, is the part of the project I would most want to explain in an interview.

## 9. Topology optimisation in 2D

To compare the hole layouts with a free-form design, I wrote SIMP topology optimisation [12] from scratch in scikit-fem (`src/fea_surrogate/topopt.py`). It follows the structure of the 99-line and 88-line codes [13, 14]:

- a 100 x 40 grid of P1 elements, with one density per element and penalty 3;
- a density filter of radius 2 mm [15, 16];
- an optimality-criteria update with bisection on the volume constraint.

I checked the adjoint gradient against finite differences on a small plate; the worst relative difference was 3.6e-6.

| Design | Material | End deflection |
|---|---|---|
| Best 3-hole design from section 8 | 82.2% | 0.1696 mm |
| Topology optimised, same material | 82.2% | **0.1472 mm** (13% stiffer) |
| Topology optimised | 50% | 0.2317 mm |

**The caveat:** SIMP minimises compliance, so it optimises *stiffness*, while the holes were chosen for *stress*. They are not answering the same question, and a fair comparison needs a stress-constrained optimiser. The 50% design was also 25% "grey" (intermediate densities), which can't be built. I fixed that in 3D (section 11).

## 10. 3D FEA of imported parts

This part handles real CAD, not just my own shapes (`src/fea_surrogate/part3d.py`, `solver3d.py`):

- **STEP import** with gmsh's OpenCASCADE kernel, meshed into tetrahedra with curvature-based refinement round holes.
- **STL import**: the STL is checked to be watertight first, then gmsh reconstructs surfaces from the triangles (40° feature angle) and meshes the volume. On the example bracket the STEP and STL routes gave volumes within 0.1% of each other (`results/part_import.csv`).
- **Boundary conditions from JSON**: faces are picked by `{"axis": "x", "at": "min"}`, by a coordinate value, or by a box. Forces are given in newtons and spread evenly over the selected area.
- **Output** as `.vtu` for ParaView.

**Verification against beam theory.** A 120 x 30 x 10 mm cantilever with 1,000 N on the tip. Timoshenko theory [17], bending plus shear, gives a tip deflection of 1.103 mm (`results/cantilever_check.csv`):

| Elements | Mesh size | Unknowns | Tip deflection | Error |
|---|---|---|---|---|
| P1 (linear) | 3 mm | 5,676 | 0.849 mm | -23% |
| P1 (linear) | 10 mm | 480 | 0.319 mm | -71% |
| P2 (quadratic) | 10 mm | 2,643 | 1.076 mm | -2.5% |
| P2 (quadratic) | 3 mm | 36,816 | 1.083 mm | -1.8% |

Linear tets "lock" in bending [18]. They are far too stiff even with 5,676 unknowns, while quadratic tets are within 2.5% at the coarsest mesh. This is why commercial codes default to quadratic tets, and it's why everything in 3D here uses P2.

## 11. 3D topology optimisation and the fea-run command

`src/fea_surrogate/topopt3d.py` extends SIMP to 3D on a grid of hex cubes laid over the imported part. Cubes whose centres fall outside the part are fixed as void, so the design stays inside the original envelope.

What I had to fix along the way:

- **Speed.** Re-assembling the stiffness matrix every iteration took 6.4 s. Storing each cube's 24 x 24 stiffness matrix once and rescaling it by density, as the 88-line code does, brought it down to 0.2 s.
- **Grey designs.** The first 3D result was 58% grey, and thresholding it gave a floppy part. I added a Heaviside projection [19], raising β from 1 to 2, 4 and 8 in quarters of the run. Jumping to β = 16 with a 0.2 move limit broke the load path (20 mm tip deflection), so the move limit drops to 0.05 once β reaches 4. The final design is 2.8% grey.
- **Making a real solid.** The thresholded cubes are cleaned up: only the largest connected piece is kept, and cubes that touch only at an edge or corner are filled in. They are then fused into one solid and written as STEP and STL. The STL is watertight. Floating pieces had made the re-check singular, and corner-only contacts made the STL non-manifold.
- **Checking the answer with real FEA.** The exported STEP is re-meshed with P2 tets and solved again.

On the example bracket, keeping 30.7% of the material (`results/topopt3d.csv`):

- the optimiser's own model predicted a tip deflection of 1.94 mm, and the P2 re-check gave 1.99 mm, so the two agree to within 3%;
- a plain bar slimmed down to the same mass deflects 3.71 mm, so the optimised design is **1.9 times stiffer** for the same weight;
- the gradient check on a coarse grid agrees with finite differences to about 1e-4;
- the peak von Mises stress in the re-check is 554 MPa, at the stair-stepped voxel edges. That number isn't reliable, because sharp re-entrant corners are artificial stress raisers. A real design would be smoothed first.

**`fea-run`** wraps all of this in one command:

```
fea-run examples/bracket.step --config examples/bracket_loads.json --optimise 0.3
```

It writes `stress.vtu`, the optimised STEP/STL/VTU, and a `summary.json` with node count, volume, maximum displacement, peak stress, location and safety factor against yield.

## 12. A GNN for 3D brackets

**Dataset** (`src/fea_surrogate/dataset3d.py`):

- 120 x 30 mm bars, 8 to 14 mm thick, with 1 to 3 vertical through holes;
- clamped at one end, with 1,000 N in a random 3D direction at the other;
- each solved with P2 tets. There are 600 main designs and 100 with bigger holes (radius 8 to 11 mm). Each design has its own seed, so the set comes out the same however many processes run it (9.3 minutes on 8 cores);
- 902 to 2,135 nodes per design, with peak stresses from 21 to 791 MPa.

**Model** (`src/fea_surrogate/gnn3d.py`): the same network, now predicting all six stress components.

- The prior is beam theory for a plain bar: axial stress, bending about both axes, and the parabolic shear distribution.
- On a plain bar, the prior is within about 2% of the P2 FEA away from the ends, and a test checks this.
- Node inputs are position, force, thickness and node type (12 values). Edge inputs are the relative position and length.

Results (`results/gnn3d_*.csv`):

| Split | Beam theory only: peak % (bias) | GNN + prior: field % | peak % | bias | within 5 mm |
|---|---|---|---|---|---|
| random (120) | 33.6 (-31.9) | 14.3 | **5.7** | -1.7 | 80% |
| held-out 3 holes (210) | 42.6 (-42.3) | 17.8 | **8.0** | -2.5 | 72% |
| big holes (100) | 45.5 (-44.8) | 23.2 | **15.3** | -14.7 | 74% |
| random, GNN alone | - | 42.4 | 44.1 | -43.5 | 14% |

Beam theory alone misses the hole concentrations, so it is always low. The GNN with the prior fixes most of that. Without the prior, the GNN was **worse than beam theory alone**. In 3D the prior isn't a nice extra; it is what makes the model work at all.

The big-hole split is the weak spot: the peak is under-predicted by 15% on average, because the concentrations are larger than anything in training. I would put a conformal margin on this before using it, as in section 8.

## 13. Real brackets: SimJEB

So far all the geometry was my own. SimJEB [20] is a public set of 381 jet-engine lifting bracket designs from a GrabCAD challenge. They are all in the same frame, with the same bolt and pin positions, and each was solved for four load cases: vertical, horizontal, diagonal and torsion. They are real, varied CAD shapes, which makes this a much harder test.

**Problems first:**

- The published meshes have 20,000 to 600,000 nodes, too many for a laptop GNN.
- Re-meshing the real CAD with gmsh failed on many parts, with overlapping and periodic surface errors. That is typical of real-world CAD.

**So I treated each bracket as a point cloud** (`src/fea_surrogate/simjeb.py`):

- The FEA results are streamed straight out of the zip files and downsampled to one node per 3 mm cube (median about 9,000 nodes).
- Each node is joined to its nearest neighbours.
- The node inputs are position, a surface flag, and the distance to the bolted nodes. A node is bolted if it doesn't move in any load case, so the bolts are a known boundary condition, not a leak of the answer.
- The target is log(1 + σ/100 MPa) for the four load cases, because stresses range from 1 to over 1,000 MPa.
- There is no physics prior, because the shapes are too varied for a simple beam model.
- The baseline is trees given exactly the same inputs at each node, so any gain must come from the network seeing the neighbouring geometry.

I had to cut the graphs down further for training. At 3 mm (about 120,000 edges per bracket) my Mac never finished an epoch, probably because the GPU ran out of memory. Thinning to 5 mm (about 2,400 nodes and 21,000 edges) with 8 neighbours and 10 layers took 32 minutes for 40 epochs.

I compared the 99th-percentile stress rather than the absolute peak, because the peaks sit on singular bolt-hole edges.

**Official split** (the authors' test_split_0: 304 train, 77 test). Each cell is trees / GNN, in %:

| Load case | Field error | 99th-percentile error |
|---|---|---|
| vertical | 63.0 / **50.6** | 33.6 / **24.9** |
| horizontal | 67.6 / **53.2** | 32.5 / **25.1** |
| diagonal | 63.8 / **53.1** | 32.0 / **30.7** |
| torsion | 61.1 / **53.8** | **24.2** / 25.8 |

**Unseen category** (all 43 "butterfly" brackets held out). Each cell is again trees / GNN, in %:

| Load case | Field error | 99th-percentile error |
|---|---|---|
| vertical | 50.9 / **44.8** | 38.7 / **24.4** |
| horizontal | 55.2 / **45.8** | 43.4 / **23.4** |
| diagonal | 54.6 / **51.1** | 39.8 / **31.3** |
| torsion | 57.5 / **54.4** | 38.2 / **37.8** |

**My reading:**

- Message passing over the shape clearly helps. The GNN beats the trees on the field for every case, and on the 99th percentile for nearly every case. The gap is largest on the unseen category, where the trees' 99th-percentile error jumps to around 40%.
- But about 50% field error is still high. Without a prior, and with points thinned to 5 mm, the model gets the broad picture but not the detail.
- Both models under-predict the high stresses on average:
  - official split: GNN -13 to -27%, trees -13 to -24%;
  - unseen category: GNN -17 to -37%, trees -36 to -43%.
  
  So neither could be used for a strength check without a margin.

This is the clearest lesson in the project. My parametric 3D brackets with a beam prior got the peak to within 6 to 8%. The real brackets, with no prior, got about 25 to 30% at best. The physics in the loop is worth more than the network.

## 14. Testing and CI

`tests/` has 26 pytest tests that run in about 5 seconds on my Mac. Each one checks a physical fact or a property, never an exact output that would break on another platform (gmsh node counts differ slightly between macOS and Linux):

- **2D:** the mesh area equals the plate minus the holes, a plain plate in tension has uniform stress, and the Kirsch Kt is between 2.85 and 3.15;
- **metrics:** a perfect prediction scores 0, and a prediction 10% high scores exactly 10%;
- **topology optimisation:** the 2D and 3D gradients match finite differences, and the optimiser keeps the volume and gets stiffer;
- **3D:** the STEP and STL volumes agree, P2 tets are within 3% of Timoshenko, P1 tets lock, and `fea-run` writes its outputs;
- **GNNs:** graph shapes and symmetry, the prior and zero-decoder check, and the beam prior against FEA. The SimJEB helpers are tested on fake brackets. All of these skip cleanly if torch isn't installed.

GitHub Actions runs the tests on Python 3.11 and 3.14 on every push. On its first day, CI caught a breaking upstream change: torch 2.16 removed `torch.jit.script`, which torch_geometric 2.8.1 still calls. My Mac had torch 2.15, so everything passed locally. I pinned `torch<2.16` in the `gnn` extra until torch_geometric catches up.

## 15. Model card

**Models:** MeshGraphNet-style GNNs (10 message-passing layers, 64 hidden units), saved to `models/` (not committed; rebuilt by the training scripts).

| | 2D plate GNN | 3D bracket GNN | SimJEB GNN |
|---|---|---|---|
| Input | P1 triangle mesh, load vector | P2-solved tet mesh corners, force, thickness | 5 mm point cloud, bolt distance |
| Output | sxx, syy, sxy → von Mises | 6 stresses → von Mises | log von Mises, 4 load cases |
| Prior | plain-plate FEA | beam theory | none |
| Training data | 560 designs | 480 designs | 304 brackets |
| Peak / p99 error, in distribution | 5.1% | 5.7% | 25-31% |
| Peak / p99 error, held out | 6.3-9.0% | 8.0-15.3% | 23-38% |

**Intended use:** screening design options quickly, *followed by FEA on the final candidates*. It's a demonstration of methods for a portfolio, not a validated engineering tool.

**Valid range:**
- linear elastic, isotropic steel, small deflections and a single static load;
- the same part families, load set-up and mesh size it was trained on.

The 2D model is mesh-dependent (section 6).

**Known failure modes:**
- peak stress is under-predicted on geometry outside the training range (big holes, unseen bracket categories);
- single designs can be 35-45% off;
- singular points (clamped corners, bolt edges) are excluded from the metrics and should not be read from the model.

**Do not use it for** certification, fatigue, plasticity, contact, or any decision without an FEA check. If you use it for screening, apply an uncertainty margin like the conformal one in section 8.

## 16. What went wrong and what I learned

- **The pure GNN was my first model and it lost to trees.** I could have tuned it for weeks. Adding a cheap physics prior fixed it in an afternoon. I'll reach for the physics first next time.
- **A random split would have told a much better story than the truth.** Held-out hole counts, bigger holes, finer meshes and an unseen bracket category all showed weaknesses that the random split hid.
- **Singularities nearly fooled me.** The largest stresses in the first runs were at the clamped corners, which is a mesh artefact. Knowing the FEA theory mattered as much as the ML.
- **Linear tets lock.** My first 3D cantilever was 15 to 70% too stiff until I switched to P2. If I had trained on P1 results, the GNN would have learned wrong physics very accurately.
- **Things that work on toy shapes fail on real CAD.** gmsh couldn't re-mesh many SimJEB parts, and the full meshes were too big for my laptop. The point-cloud approach was a workaround, and it cost accuracy.
- **Topology optimisation needed several fixes I hadn't expected:** a projection step, careful move limits, and connectivity clean-up before the result was a buildable solid.
- **Small engineering habits paid off:**
  - seeding every design separately, so parallel runs reproduce exactly;
  - streaming results out of zips instead of unpacking 3 GB;
  - using certifi for HTTPS on macOS, where Python's own certificates are often missing;
  - pinning a dependency when CI caught a breaking release.

## 17. Limitations and future work

- **Stress-constrained topology optimisation**, so it optimises the same thing as the hole search, plus smoothing of the voxel result before the stress check.
- **Mesh independence:** train on mixed mesh sizes, or use multi-scale message passing, so one model works at any resolution.
- **A prior for real brackets:** for example a coarse, fast FEA solve as the prior, with the GNN learning the fine-mesh correction. That would bring the section 12 idea to SimJEB.
- **Conformal margins for 3D and SimJEB**, and checking coverage on the held-out categories.
- **Larger 3D speed tests** on bigger parts, where a P2 solve takes minutes and the surrogate would pay for itself.
- **More physics:** several load cases at once, other materials, contact at the bolts.

## Reproduce

All commands are run from the repo root with the virtual environment active (`pip install -e ".[dev,gnn]"`). The data goes to `data/`, models to `models/`, and both are gitignored.

```
# 2D
python3 scripts/verify_kirsch.py
python3 scripts/make_dataset.py
python3 scripts/run_baselines.py
python3 scripts/train_gnn.py --split random            # also held_out_3_holes, big_holes, and --pure
python3 scripts/summarise_results.py
python3 scripts/test_finer_mesh.py
python3 scripts/benchmark_speed.py
python3 scripts/optimise_holes.py
python3 scripts/run_topopt.py
python3 scripts/conformal_margin.py

# 3D FEA and topology optimisation
python3 scripts/make_example_part.py
python3 scripts/import_part.py
python3 scripts/verify_cantilever.py
python3 scripts/run_topopt3d.py
fea-run examples/bracket.step --config examples/bracket_loads.json --optimise 0.3

# 3D GNN
python3 scripts/make_dataset3d.py
python3 scripts/train_gnn3d.py --split random          # also held_out_3_holes, big_holes, and --pure

# SimJEB (downloads ~3.3 GB from Harvard Dataverse)
python3 scripts/prepare_simjeb.py
python3 scripts/train_simjeb.py --split official
python3 scripts/train_simjeb.py --split category       # holds out the butterfly brackets

# tests
python3 -m pytest
```

## References

1. T. Pfaff, M. Fortunato, A. Sanchez-Gonzalez, P. Battaglia. Learning mesh-based simulation with graph networks. ICLR 2021.
2. C. Geuzaine, J.-F. Remacle. Gmsh: a 3-D finite element mesh generator with built-in pre- and post-processing facilities. International Journal for Numerical Methods in Engineering 79 (2009) 1309-1331.
3. T. Gustafsson, G. D. McBain. scikit-fem: a Python package for finite element assembly. Journal of Open Source Software 5(52) (2020) 2369.
4. G. Kirsch. Die Theorie der Elastizität und die Bedürfnisse der Festigkeitslehre. Zeitschrift des Vereines deutscher Ingenieure 42 (1898) 797-807.
5. R. C. J. Howland. On the stresses in the neighbourhood of a circular hole in a strip under tension. Philosophical Transactions of the Royal Society A 229 (1930) 49-86.
6. F. Pedregosa et al. Scikit-learn: machine learning in Python. Journal of Machine Learning Research 12 (2011) 2825-2830.
7. P. W. Battaglia et al. Relational inductive biases, deep learning, and graph networks. arXiv:1806.01261 (2018).
8. A. Paszke et al. PyTorch: an imperative style, high-performance deep learning library. NeurIPS 2019.
9. M. Fey, J. E. Lenssen. Fast graph representation learning with PyTorch Geometric. ICLR Workshop on Representation Learning on Graphs and Manifolds (2019), arXiv:1903.02428.
10. V. Vovk, A. Gammerman, G. Shafer. Algorithmic Learning in a Random World. Springer (2005).
11. A. N. Angelopoulos, S. Bates. A gentle introduction to conformal prediction and distribution-free uncertainty quantification. arXiv:2107.07511 (2021).
12. M. P. Bendsøe, O. Sigmund. Topology Optimization: Theory, Methods and Applications. Springer (2003).
13. O. Sigmund. A 99 line topology optimization code written in Matlab. Structural and Multidisciplinary Optimization 21 (2001) 120-127.
14. E. Andreassen, A. Clausen, M. Schevenels, B. S. Lazarov, O. Sigmund. Efficient topology optimization in MATLAB using 88 lines of code. Structural and Multidisciplinary Optimization 43 (2011) 1-16.
15. B. Bourdin. Filters in topology optimization. International Journal for Numerical Methods in Engineering 50 (2001) 2143-2158.
16. T. E. Bruns, D. A. Tortorelli. Topology optimization of non-linear elastic structures and compliant mechanisms. Computer Methods in Applied Mechanics and Engineering 190 (2001) 3443-3459.
17. S. P. Timoshenko, J. N. Goodier. Theory of Elasticity, 3rd edition. McGraw-Hill (1970).
18. O. C. Zienkiewicz, R. L. Taylor, J. Z. Zhu. The Finite Element Method: Its Basis and Fundamentals, 7th edition. Butterworth-Heinemann (2013).
19. F. Wang, B. S. Lazarov, O. Sigmund. On projection methods, convergence and robust formulations in topology optimization. Structural and Multidisciplinary Optimization 43 (2011) 767-784.
20. E. Whalen, A. Beyene, C. Mueller. SimJEB: Simulated Jet Engine Bracket Dataset. Computer Graphics Forum 40(5) (2021), arXiv:2105.03534. Data: Harvard Dataverse, doi:10.7910/DVN/XFUWJG (ODC-By; CAD from GrabCAD, non-commercial).
