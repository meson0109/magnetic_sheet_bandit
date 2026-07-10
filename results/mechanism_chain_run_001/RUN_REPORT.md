# mechanism_chain_run_001

Date: 2026-07-11

## Setup

- Method: `mechanism_chain`
- Config: `configs/triangle_wave_mechanism_chain_2d_B0p030.json`
- Backend: Voxelyze
- Target: `flat_then_triangle_wave`
- B field: fixed `0.03 T`
- Holes: disabled through `mechanism_chain_allow_holes=false`
- Shape metric: `voxel_position`
- Intended run length: 300 iterations
- Actual stopped length: 81 iterations

The run was stopped manually because the best design had not improved after iteration 40, and the observed per-iteration Voxelyze cost made the full 300-iteration run much longer than the intended roughly one-hour test.

## Best Result

- Best iteration: 40
- Best `shape_error`: `0.12496435809633018`
- Best params:

```text
[1.4497192328483446, 1.4485648617392393, 1.143440047366358, 0.27193590611719776,
 0.9844007176510141, 0.8087925239736502, 1.0, 0.7283017848515113,
 0.0, 0.0, 0.0]
```

## Mechanism Layout

Automatically detected hinge feature points:

```text
x = 24, 42, 78
```

The first hinge at `x=24` is the key first obtuse angle from the flat prefix into the triangle-wave target.

## Diagnostics

- Material voxels: 480 / 480
- Holes: 0
- Cross-section flips: none

This is important: the new mechanism grammar prevented the previous kind of y-direction face flip, and this run did not use holes. Therefore the remaining error is not caused by topology holes.

Largest error appeared near the last hinge region:

```text
x = 77, mean point error ≈ 0.00577
```

First obtuse angle region:

```text
x=24 target_z≈ 0.00010, final_z≈ -0.00174
```

This means the first hinge did not fail by staying flat; it bent downward too early/too strongly relative to the desired transition. The current low-dimensional mechanism parameterization is cleaner than the previous high-dimensional search, but the panel torque mapping is still not physically aligned with the target chain.

## Interpretation

The shape-manifold / mechanism-chain reduction is useful because:

- it reduced the design from hundreds/thousands of parameters to 11 parameters;
- it explicitly represented the first obtuse angle;
- it prevented cross-section flipping;
- it removed hole topology as a confounding factor.

However, the search step is still too crude. Random archive mutation found a much better candidate at iteration 40, but then failed to improve for another 40 iterations. The next improvement should not be more random iterations; it should replace random mutation with a low-dimensional optimizer, such as Bayesian optimization or a structured sweep over panel torque directions.

## Next Step

Use the shape-manifold descriptor as the design basis, but replace the current mutation-only search with:

1. low-dimensional BO over panel angles and activity;
2. explicit first-hinge torque-direction sweep;
3. panel-angle target initialization based on desired relative rotations, not absolute target slope alone.
