# Argon — algebraic boundary integration, exploratory increment

2026-11-29. Standalone extension of the earlier native optical observer, same 64×48 three-sphere scene, same 80-bit dyadic outward-rounded endpoints and illustrative bounded color model. No production, repository or certification changes. Upstream archive SHA256 `2831e66003c0add274f83b8b7135239dd6d4d8b0c62a9fe438b9194fce87f837`; archive CRC passed, observer.cpp archived and local hash `5c172d8282f16e465c9b7cfe845cbaf3230d295c6e788bf351b5a3d6e4593df2`. The copied prior prefix result matches the fresh baseline byte-for-byte. The original archive is unchanged.

## Method and scope

At a hit_or_miss ambiguity with strictly negative B, retain its step/object identity. Only attempt a discriminant probe through the already established prior itinerary; if the interval AD or center probe cannot reach that event, fall back. In normalized coordinates u,v in [-1,1], use midpoint gradient times half-width and half-height; the derivative interval half-widths times those distances bound the mean-value remainder. Center discriminant is itself an outward interval. The lower and upper affine bounds yield lower (strict positive) and upper (nonnegative) coverage fractions via exact rational clipping and shoelace area. Constant-zero degeneracy is handled separately. For a nonconstant affine bound, its zero line has measure zero. Branch on D>=0 or D<0, not on an assumed nearest object; the forced positive branch clips D to its nonnegative subset, and the negative branch skips that candidate. Forward and nearest-hit checks still apply; later ambiguity retains the known prefix and bounded remaining weight. Both branches can remain unresolved. The fixed bounce cap is retained. Colors are pointwise enclosed over each corresponding subset; their conditional means therefore lie in those intervals. For a coverage fraction in [flo,fhi], extrema of f*C1+(1-f)*C0 with interval branch colors occur at the endpoints. Outward rounding to integer endpoints gives a mean-color enclosure, which is intersected with the existing prefix enclosure. This is not an exact integration of a nonlinear silhouette or its radiance; it is a bounded approximation via affine inequalities. The proof relies on the prior observer's mathematical assumptions (disjoint exterior spheres, normalized exact directions, fixed scene, bounded nonnegative color weights, verified common prefix, derivative enclosures). An independent formal proof of the entire implementation remains open.

`boundary_leaf` applies the new bound only at terminal ambiguous cells; `boundary` also permits early acceptance of an integrated cell. These cells are still counted as unresolved itineraries, even when their mean color is tight. In early mode the unresolved-area metric can increase because accepted mixed-path cells stop subdividing; it must not be interpreted as numerical color error. At equal depth, extra derivative probes and two branch traces increase time. Early acceptance can produce wider bounds than a deeper partition; leaf-only at depth 4 tightens 228 pixels, widens none. At depth 3 leaf-only mean-width 0.0217204, 2956/3072 target pixels, 20956 nodes versus rectangular depth 5 width 0.0220517, 2882 target pixels, 114880 nodes. Four-thread mean times (two trials): 0.8973545 s vs 2.713145 s, 3.023×. These timings are local and include the native render loop but not output writing. At depth 4 boundary leaf 1.87462 s vs prefix 0.939444 s, width 0.018734 vs 0.029009. 5139 attempts at depth 3 leaf, 3009 both branches fully resolved, 4827 tightened maximum channel width, 1327 within tolerance. Actual integration remains a single ambiguous candidate at a time, not general multi-boundary clipping or recursively exhaustive conditional branching. No new physical lighting, no GPU, no high-resolution trial in this increment.

## Verification and reference caveats

15,945 exact rational halfplane comparisons against a separate analytic inclusion-exclusion formula (including strict constant-zero check in exhaustive grid). 48 witnesses across six (step,object) pairs, 8×8 interior samples each; independent 100-digit Cartesian tracer checked 3,072 discriminant mean-value enclosures and 9,216 conditional RGB components, allowance 1e-90 for reference residual. No failures. Fresh baseline exact parity, and depth-3 boundary leaf CSV byte parity across one and four threads plus repeat. Depth-5 baseline repeat byte parity. The prior 32×32 midpoint sampler is a discrete average, not an exact continuous integral. In the tighter depth-4 leaf bounds, 16/9216 of these discrete reference RGB values lie outside the bounds (depth-3 leaf: 5); across all eight tested configurations the union is nine affected pixels. Independent Cartesian midpoint resampling at 32,128,512 points per axis on these nine pixels is retained in COMPARISON.json; every 512×512 RGB estimate was inside all eight intervals (216 comparisons). This supports quadrature error as an explanation, not a proof of exact continuous integrals. Original discrepancies retained. No formal audit or complete independent integral oracle. Cap-limited conventional samples use midpoint color of unresolved continuation; comparisons cannot establish physical radiance.

## Reproduce

Linux GCC C++20 and GMP development libraries; Python with numpy, mpmath, matplotlib for comparison/validation/plot. No project imports. From extracted directory:

```
python derive.py
g++ -O3 -std=c++20 -pthread observer_boundary.cpp -lgmpxx -lgmp -o observer
./observer 64 48 3 4 boundary_leaf leaf3.csv > leaf3.json
./observer 64 48 5 4 prefix prefix5.csv > prefix5.json
# Other configurations and repeats are named in their JSON records.
g++ -O3 -std=c++20 -pthread area_test.cpp -lgmpxx -lgmp -o area_test
./area_test
g++ -O3 -std=c++20 -pthread witness.cpp -lgmpxx -lgmp -o witness
./witness > witness.csv
python validate_witness.py
python compare.py
```

`derive.py` reproduces the tested source exactly from the inert upstream source and boundary.inc. The test harnesses rename the original main, triggering a compiler warning about implicit return in that unused function; harness mains are explicit entrypoints. The comparison uses archived reference data and the copied baseline. The plot is actual computed data, not a generated scene. All files are review-only research artifacts. No changes to prior gate locks or frozen source.
