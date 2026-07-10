# Parallel speed summary

Run folder: `results/mcts_bo_run_022`

Configuration:

- Fixed magnetic field: `B = 0.03 T`
- Oracle batch size: `8`
- Parallel workers: `8`
- Valid evaluations written to history: `250`

Best result:

- Best iteration: `190`
- Region/action: `high_error + local_mag_flip`
- Shape error: `0.039572596879099274`
- Best viewer: `results/mcts_bo_run_022/best_viewer.html`

Speed estimate from `history.csv`:

- Sum of valid single-evaluation times: `14057.81 s` = `3.90 h`
- Sum of inferred parallel batch times: `3462.11 s` = `0.96 h`
- Conservative speedup: `4.06x`
- Estimated time saved: `10595.70 s` = `2.94 h`
- Estimated saved percentage: `75.37%`

For mostly full batches, the speedup was about `4.27x`. Some batches reached `5-7x` when all eight Voxelyze evaluations were slow and similar in duration. The estimate is conservative because timed-out/invalid candidates contribute to batch time but are not all written as valid `eval_time` rows.
