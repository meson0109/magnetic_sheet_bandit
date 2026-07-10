# mcts_bo_run_021 overnight summary

Run folder: `results/mcts_bo_run_021`

This run completed the full 250-iteration MCTS-BO workflow using the low-dimensional width-mode articulated hinge parameterization.

## Best result

- Best iteration: 236 / 250
- Region/action: `center + mixed_local_refine`
- Shape error: `0.02120382662449761`
- Best score: `-0.021234805511371784`
- Magnetic field magnitude: `B = 0.09`
- Parameter count: `289`
- Viewer: `results/mcts_bo_run_021/best_viewer.html`

## Design structure summary

Role counts from `best_voxel_design.csv`:

- Role 1: 260 voxels, 260 material, 0 holes, 260 magnetized
- Role 2: 195 voxels, 195 material, 0 holes, 195 magnetized
- Role 3: 25 voxels, 22 material, 3 holes, 0 magnetized

This is consistent with the current mechanism grammar: panel/transition regions remain material and magnetized, while hinge/passive regions can introduce local holes and are not magnetized.

## Robustness fixes made before running

- Fixed archive de-duplication when archive items contain NumPy arrays.
- Added Voxelyze timeout handling so a single bad candidate returns `invalid_reason=voxelyze_timeout` instead of crashing the run.
- Changed Voxelyze launch to a separate process group and kills the whole group on timeout, avoiding long stuck candidates.

Related local commits:

- `3297df6 Handle archive and Voxelyze timeout edge cases`
- `a90d52a Kill timed out Voxelyze process groups`

## Notes

The first large-candidate continuation found `shape_error=0.023454` at `mcts_bo_run_020`, iteration 56. A smaller-candidate full continuation then completed successfully and improved the best result to `0.021204` in this run.
