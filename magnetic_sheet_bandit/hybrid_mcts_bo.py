from __future__ import annotations

import concurrent.futures
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time
import traceback
from typing import Callable

import numpy as np

from .bandit import save_best_design
from .evaluator import MagneticSheetEvaluator


REGION_ACTIONS = (
    "global",
    "next_unresolved",
    "next_panel",
    "next_hinge",
    "worst_error",
    "under_bent",
    "over_bent",
    "slope_mismatch",
    "hinge_candidate",
)
OPERATOR_ACTIONS = (
    "random_explore",
    "elite_global_mutation",
    "bend_toward_target",
    "panel_bend_up",
    "panel_bend_down",
    "panel_activate",
    "soften_local_hinge",
    "hinge_side_rails",
    "hinge_center_neck",
    "field_refine",
    "field_sweep",
    "mixed_physical_refine",
)


@dataclass
class MCTSNode:
    name: str
    parent: "MCTSNode | None" = None
    children: dict[str, "MCTSNode"] = field(default_factory=dict)
    visits: int = 0
    value_sum: float = 0.0

    @property
    def mean_value(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0

    def child(self, action: str) -> "MCTSNode":
        if action not in self.children:
            self.children[action] = MCTSNode(action, parent=self)
        return self.children[action]


@dataclass
class ArchiveItem:
    params: np.ndarray
    result: dict
    score: float
    objectives: tuple[float, float, float, float]


CandidateRow = tuple[np.ndarray, "ArchiveItem | None"]
SelectedRow = tuple[np.ndarray, float, float, float, "ArchiveItem | None"]


ACTION_RESPONSE_COLUMNS = [
    "run_dir",
    "iteration",
    "oracle_index",
    "region",
    "operator",
    "active_segments",
    "active_points",
    "parent_shape_error",
    "child_shape_error",
    "global_gain",
    "local_gain",
    "residual_gain",
    "slope_gain",
    "point_directional_gain",
    "wrong_way_fraction",
    "remote_damage",
    "local_error_before",
    "local_error_after",
    "tree_feedback",
    "parent_B",
    "child_B",
    "parent_hole_fraction",
    "child_hole_fraction",
]


def mcts_bo_search(
    evaluate: Callable[[np.ndarray], dict],
    bounds: list[tuple[float, float]],
    iterations: int,
    seed: int,
    results_dir: str | Path,
    init_samples: int = 12,
    candidate_count: int = 120,
    oracle_batch_size: int = 1,
    archive_size: int = 24,
    retrain_interval: int = 8,
    kappa: float = 1.6,
    field_values: tuple[float, ...] = (),
    warm_start_designs: list[str | Path] | None = None,
    warm_start_params: list[tuple[np.ndarray, str]] | None = None,
    parallel_workers: int = 1,
    parallel_config=None,
    parallel_backend: str | None = None,
    parallel_workdir: str | Path | None = None,
) -> dict:
    """MCTS/Bandit strategy selection + surrogate-assisted BO candidate ranking.

    MCTS selects a discrete path:
        region -> operator

    The selected leaf generates a continuous candidate pool. A Gaussian-process
    surrogate ranks that pool using an upper-confidence acquisition, and the top
    few candidates are evaluated by the true simulator. Voxelyze remains the
    oracle; the surrogate only decides which candidates deserve oracle budget.
    """

    rng = np.random.default_rng(seed)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    history_path = results_dir / "history.csv"
    action_response_path = results_dir / "action_response.csv"
    global_action_response_path = results_dir.parent / "ACTION_RESPONSE_POINT_DATASET.csv"

    candidate_count = max(int(candidate_count), 16)
    oracle_batch_size = max(int(oracle_batch_size), 1)
    parallel_workers = max(int(parallel_workers), 1)
    segment_count = _infer_segment_count_from_bounds(bounds)
    field_values_arr = np.asarray(field_values, dtype=float)
    operator_actions = _operator_actions_for_search(bounds, segment_count, field_values_arr)
    # Do not seed a changed mechanism grammar with old global priors. Historical
    # action-response data is still recorded, but should only be reused after it
    # is keyed by config/parameterization; otherwise MCTS can inherit stale
    # preferences for actions that are no longer meaningful.
    root = _initialize_tree({}, operator_actions)

    X: list[np.ndarray] = []
    y: list[float] = []
    archive: list[ArchiveItem] = []
    best: dict | None = None
    best_score = -np.inf
    surrogate = None

    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "iteration",
                "oracle_index",
                "region",
                "operator",
                "reward",
                "design_score",
                "best_score",
                "shape_error",
                "roughness",
                "B_magnitude",
                "surrogate_mu",
                "surrogate_sigma",
                "acquisition",
                "pareto_rank",
                "archive_size",
                "elapsed_s",
                "batch_elapsed_s",
                "params_json",
            ]
        )

        iteration = 1
        rejected_since_valid = 0

        warm_starts = list(warm_start_params or [])
        warm_starts.extend(_load_warm_start_params(warm_start_designs, bounds))
        for warm_params, warm_source in warm_starts:
            if iteration > iterations:
                break
            iter_start = time.time()
            result = evaluate(warm_params)
            if result.get("invalid_reason") is not None:
                print(
                    f"[mcts_bo] warm-start rejected source={warm_source} reason={result['invalid_reason']}",
                    flush=True,
                )
                continue
            elapsed_s = time.time() - iter_start
            score = _design_score(result)
            objectives = _objectives(result)
            X.append(np.asarray(warm_params, dtype=float))
            y.append(score)
            item = ArchiveItem(np.asarray(warm_params, dtype=float), result, score, objectives)
            archive.append(item)
            archive = _update_archive(archive, archive_size)
            ranks = _pareto_ranks([entry.objectives for entry in archive])
            pareto_rank = 0
            for archive_idx, entry in enumerate(archive):
                if entry is item:
                    pareto_rank = ranks[archive_idx]
                    break
            warm_node = root.child("warm_start").child("oracle_seed")
            _backpropagate(warm_node, score)
            if best is None or score > best_score:
                best = result
                best_score = score
                save_best_design(results_dir, best, render_artifacts=False)
            writer.writerow(
                [
                    iteration,
                    1,
                    "warm_start",
                    "oracle_seed",
                    result["reward"],
                    score,
                    best_score,
                    result["shape_error"],
                    result["roughness"],
                    result.get("B_magnitude", result["config"]["magnetics"]["B"][2]),
                    np.nan,
                    np.nan,
                    np.nan,
                    pareto_rank,
                    len(archive),
                    elapsed_s,
                    elapsed_s,
                    json.dumps(np.asarray(warm_params, dtype=float).tolist()),
                ]
            )
            print(
                f"[mcts_bo] {iteration}/{iterations} warm_start={warm_source} "
                f"reward={result['reward']:.6f} score={score:.6f} best={best_score:.6f} "
                f"shape_error={result['shape_error']:.6f} "
                f"B={float(result.get('B_magnitude', 0.0)):.4f} "
                f"archive={len(archive)} iter_time={elapsed_s:.2f}s",
                flush=True,
            )
            iteration += 1

        while iteration <= iterations:
            iter_start = time.time()

            if len(X) < init_samples:
                region = "init"
                operator = "random_explore"
                candidates = _sample_uniform(bounds, rng, max(oracle_batch_size, 1))
                candidates = _snap_field_values(candidates, bounds, segment_count, field_values_arr)
                selected = [(candidate, np.nan, np.nan, np.nan, None) for candidate in candidates]
                region_node = root.child(region)
                operator_node = region_node.child(operator)
            else:
                if surrogate is None or len(X) == init_samples or iteration % retrain_interval == 0:
                    surrogate = _fit_surrogate(X, y, seed)

                region_node = _ucb_select(root, REGION_ACTIONS, iteration)
                operator_node = _ucb_select(region_node, operator_actions, iteration)
                region = region_node.name
                operator = operator_node.name
                candidates = _generate_candidate_pool(
                    bounds,
                    rng,
                    archive,
                    segment_count,
                    region,
                    operator,
                    candidate_count,
                    field_values_arr,
                )
                selected = _rank_candidates(candidates, surrogate, kappa, oracle_batch_size)

            batch_results = _evaluate_selected(
                evaluate,
                selected,
                parallel_workers=parallel_workers,
                parallel_config=parallel_config,
                parallel_backend=parallel_backend,
                parallel_workdir=parallel_workdir or results_dir / "work",
                batch_id=iteration,
            )

            valid_in_batch = False
            last_invalid_reason = ""
            for oracle_index, (params, mu, sigma, acquisition, parent_item, result, eval_elapsed_s, error) in enumerate(batch_results, start=1):
                if error:
                    rejected_since_valid += 1
                    last_invalid_reason = error.splitlines()[-1]
                    print(
                        f"[mcts_bo] oracle evaluation failed count={rejected_since_valid} "
                        f"error={last_invalid_reason}",
                        flush=True,
                    )
                    continue
                if result.get("invalid_reason") is not None:
                    rejected_since_valid += 1
                    last_invalid_reason = str(result["invalid_reason"])
                    if rejected_since_valid == 1 or rejected_since_valid % 25 == 0:
                        print(
                            f"[mcts_bo] rejected invalid candidate "
                            f"count={rejected_since_valid} reason={last_invalid_reason}",
                            flush=True,
                        )
                    continue

                valid_in_batch = True
                batch_elapsed_s = time.time() - iter_start
                score = _design_score(result)
                objectives = _objectives(result)
                X.append(np.asarray(params, dtype=float))
                y.append(score)

                item = ArchiveItem(np.asarray(params, dtype=float), result, score, objectives)
                archive.append(item)
                archive = _update_archive(archive, archive_size)
                ranks = _pareto_ranks([entry.objectives for entry in archive])
                pareto_rank = -1
                for archive_idx, entry in enumerate(archive):
                    if entry is item:
                        pareto_rank = ranks[archive_idx]
                        break

                parent_result = parent_item.result if parent_item is not None else None
                feedback = _response_metrics(parent_result, result, active_region=region)
                reward_for_tree = feedback["tree_feedback"]
                _backpropagate(operator_node, reward_for_tree)
                if parent_result is not None:
                    _append_action_response(
                        action_response_path,
                        global_action_response_path,
                        results_dir,
                        iteration,
                        oracle_index,
                        region,
                        operator,
                        feedback,
                        parent_result,
                        result,
                    )

                if best is None or score > best_score:
                    best = result
                    best_score = score
                    save_best_design(results_dir, best, render_artifacts=False)

                writer.writerow(
                    [
                        iteration,
                        oracle_index,
                        region,
                        operator,
                        result["reward"],
                        score,
                        best_score,
                        result["shape_error"],
                        result["roughness"],
                        result.get("B_magnitude", result["config"]["magnetics"]["B"][2]),
                        mu,
                        sigma,
                        acquisition,
                        pareto_rank,
                        len(archive),
                        eval_elapsed_s,
                        batch_elapsed_s,
                        json.dumps(np.asarray(params, dtype=float).tolist()),
                    ]
                )
                print(
                    f"[mcts_bo] {iteration}/{iterations} "
                    f"region={region} op={operator} "
                    f"reward={result['reward']:.6f} score={score:.6f} best={best_score:.6f} "
                    f"shape_error={result['shape_error']:.6f} "
                    f"B={float(result.get('B_magnitude', 0.0)):.4f} "
                    f"archive={len(archive)} eval_time={eval_elapsed_s:.2f}s "
                    f"batch_time={batch_elapsed_s:.2f}s",
                    flush=True,
                )
                iteration += 1
                rejected_since_valid = 0
                if iteration > iterations:
                    break

            if not valid_in_batch and iteration <= iterations:
                # This is a mechanism-grammar failure, not a physical oracle
                # result. Penalize the selected tree edge so MCTS moves away
                # from unconstructable region/operator pairs instead of
                # resampling them indefinitely.
                _backpropagate(operator_node, -1.0)
                print(
                    f"[mcts_bo] no valid candidates for region={region} op={operator}; "
                    f"tree edge penalized and resampled next loop "
                    f"(last_reason={last_invalid_reason or 'none'})",
                    flush=True,
                )
                rejected_since_valid = 0

    if best is None:
        raise RuntimeError("mcts_bo_search finished without a valid oracle evaluation.")

    save_best_design(results_dir, best, render_artifacts=True)
    _save_archive(results_dir / "archive.csv", archive)
    _save_tree(results_dir / "mcts_tree.json", root)
    return best


def _evaluate_selected(
    evaluate: Callable[[np.ndarray], dict],
    selected: list[SelectedRow],
    parallel_workers: int,
    parallel_config,
    parallel_backend: str | None,
    parallel_workdir: str | Path,
    batch_id: int,
) -> list[tuple[np.ndarray, float, float, float, ArchiveItem | None, dict, float, str]]:
    if parallel_workers <= 1 or len(selected) <= 1 or parallel_config is None or parallel_backend is None:
        rows = []
        for params, mu, sigma, acquisition, parent_item in selected:
            start = time.time()
            try:
                result = evaluate(params)
                rows.append((params, mu, sigma, acquisition, parent_item, result, time.time() - start, ""))
            except Exception:
                rows.append((params, mu, sigma, acquisition, parent_item, {}, time.time() - start, traceback.format_exc()))
        return rows

    max_workers = min(int(parallel_workers), len(selected))
    base_workdir = Path(parallel_workdir)
    futures = {}
    rows_by_index: dict[int, tuple[np.ndarray, float, float, float, ArchiveItem | None, dict, float, str]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for idx, (params, mu, sigma, acquisition, parent_item) in enumerate(selected, start=1):
            task_workdir = base_workdir / f"parallel_batch_{batch_id:05d}" / f"oracle_{idx:02d}"
            future = executor.submit(
                _parallel_evaluate_one,
                parallel_config,
                parallel_backend,
                str(task_workdir),
                np.asarray(params, dtype=float),
            )
            futures[future] = (idx, params, mu, sigma, acquisition, parent_item)

        for future in concurrent.futures.as_completed(futures):
            idx, params, mu, sigma, acquisition, parent_item = futures[future]
            try:
                result, elapsed_s, error = future.result()
            except Exception:
                result, elapsed_s, error = {}, 0.0, traceback.format_exc()
            rows_by_index[idx] = (params, mu, sigma, acquisition, parent_item, result, float(elapsed_s), error)

    return [rows_by_index[idx] for idx in sorted(rows_by_index)]


def _parallel_evaluate_one(config, backend: str, workdir: str, params: np.ndarray) -> tuple[dict, float, str]:
    start = time.time()
    try:
        evaluator = MagneticSheetEvaluator(config, backend=backend, workdir=workdir)
        result = evaluator.evaluate(np.asarray(params, dtype=float))
        return result, time.time() - start, ""
    except Exception:
        return {}, time.time() - start, traceback.format_exc()


def _operator_actions_for_search(
    bounds: list[tuple[float, float]],
    segment_count: int,
    field_values: np.ndarray,
) -> tuple[str, ...]:
    """Return only physically available search actions.

    If B is fixed, field-refine and field-sweep are not real design moves.
    Keeping them in the tree turns the problem back into blind global mutation
    and wastes oracle calls.
    """
    has_field_param = len(bounds) == 3 * segment_count + 1
    has_field_choice = bool(field_values.size > 1 and np.ptp(field_values) > 1e-12)
    if has_field_param or has_field_choice:
        return OPERATOR_ACTIONS
    return tuple(action for action in OPERATOR_ACTIONS if action not in {"field_refine", "field_sweep"})


def _initialize_tree(
    priors: dict[tuple[str, str], tuple[int, float]] | None = None,
    operator_actions: tuple[str, ...] = OPERATOR_ACTIONS,
) -> MCTSNode:
    root = MCTSNode("root")
    for region in REGION_ACTIONS:
        region_node = root.child(region)
        for operator in operator_actions:
            region_node.child(operator)
    root.child("warm_start").child("oracle_seed")
    for (region, operator), (visits, value_sum) in (priors or {}).items():
        if region not in REGION_ACTIONS or operator not in operator_actions:
            continue
        for _ in range(max(int(visits), 0)):
            _backpropagate(root.child(region).child(operator), float(value_sum) / max(float(visits), 1.0))
    return root


def _load_action_response_priors(path: Path, max_prior_visits_per_action: int = 12) -> dict[tuple[str, str], tuple[int, float]]:
    if not path.exists():
        return {}
    totals: dict[tuple[str, str], list[float]] = {}
    try:
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                region = row.get("region", "")
                operator = row.get("operator", "")
                try:
                    value = float(row.get("tree_feedback", "nan"))
                except ValueError:
                    continue
                if not np.isfinite(value):
                    continue
                totals.setdefault((region, operator), []).append(value)
    except OSError:
        return {}

    priors: dict[tuple[str, str], tuple[int, float]] = {}
    for key, values in totals.items():
        if not values:
            continue
        values_arr = np.asarray(values[-200:], dtype=float)
        visits = min(max_prior_visits_per_action, max(1, int(np.sqrt(values_arr.size))))
        priors[key] = (visits, float(np.mean(values_arr) * visits))
    return priors


def _ucb_select(parent: MCTSNode, actions: tuple[str, ...], iteration: int, c: float = 1.25) -> MCTSNode:
    best_action = actions[0]
    best_ucb = -np.inf
    for action in actions:
        child = parent.child(action)
        if child.visits == 0:
            ucb = np.inf
        else:
            ucb = child.mean_value + c * np.sqrt(np.log(iteration + 1.0) / child.visits)
        if ucb > best_ucb:
            best_ucb = ucb
            best_action = action
    return parent.child(best_action)


def _backpropagate(node: MCTSNode, reward: float) -> None:
    current: MCTSNode | None = node
    while current is not None:
        current.visits += 1
        current.value_sum += float(reward)
        current = current.parent


def _fit_surrogate(X: list[np.ndarray], y: list[float], seed: int):
    X_arr = np.vstack(X)
    y_arr = np.asarray(y, dtype=float)
    if X_arr.shape[1] > 200:
        try:
            from sklearn.ensemble import ExtraTreesRegressor

            model = ExtraTreesRegressor(
                n_estimators=160,
                min_samples_leaf=2,
                max_features="sqrt",
                random_state=seed,
                n_jobs=-1,
            )
            model.fit(X_arr, y_arr)
            return model
        except Exception:
            return None
    try:
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, WhiteKernel
        import warnings

        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        kernel = Matern(nu=2.5) + WhiteKernel(noise_level=1e-5)
        model = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed)
        model.fit(X_arr, y_arr)
        return model
    except Exception:
        return None


def _rank_candidates(candidates: list[CandidateRow], surrogate, kappa: float, k: int) -> list[SelectedRow]:
    if not candidates:
        return []
    candidate_params = np.asarray([row[0] for row in candidates], dtype=float)
    parents = [row[1] for row in candidates]
    if surrogate is None:
        return [(candidate, np.nan, np.nan, np.nan, parent) for candidate, parent in candidates[:k]]
    try:
        mu, sigma = surrogate.predict(candidate_params, return_std=True)
    except TypeError:
        tree_preds = np.asarray([tree.predict(candidate_params) for tree in getattr(surrogate, "estimators_", [])], dtype=float)
        if tree_preds.size:
            mu = np.mean(tree_preds, axis=0)
            sigma = np.std(tree_preds, axis=0)
        else:
            mu = np.asarray(surrogate.predict(candidate_params), dtype=float)
            sigma = np.zeros_like(mu)
    acquisition = mu + kappa * sigma
    order = np.argsort(acquisition)[::-1][:k]
    return [(candidate_params[i], float(mu[i]), float(sigma[i]), float(acquisition[i]), parents[i]) for i in order]


def _generate_candidate_pool(
    bounds: list[tuple[float, float]],
    rng: np.random.Generator,
    archive: list[ArchiveItem],
    segment_count: int,
    region: str,
    operator: str,
    count: int,
    field_values: np.ndarray,
) -> list[CandidateRow]:
    if not archive or operator == "random_explore":
        samples = _snap_field_values(_sample_uniform(bounds, rng, count), bounds, segment_count, field_values)
        return [(row, None) for row in samples]

    candidates: list[CandidateRow] = []
    elites = _elite_pool(archive, rng, count)
    for base_item in elites:
        params = base_item.params.copy()
        active_segments = _segments_for_region(region, segment_count, base_item.result)
        params = _apply_operator(
            params,
            bounds,
            rng,
            segment_count,
            active_segments,
            operator,
            field_values,
            base_item.result,
        )
        candidates.append((params, base_item))

    random_count = max(count // 5, 4)
    random_samples = _sample_uniform(bounds, rng, random_count)
    for row in random_samples:
        candidates.append((row, None))
    snapped = _snap_field_values(np.asarray([row[0] for row in candidates[:count]], dtype=float), bounds, segment_count, field_values)
    parents = [row[1] for row in candidates[:count]]
    return [(snapped[idx], parents[idx]) for idx in range(len(snapped))]


def _elite_pool(archive: list[ArchiveItem], rng: np.random.Generator, count: int) -> list[ArchiveItem]:
    sorted_archive = sorted(archive, key=lambda item: item.score, reverse=True)
    top = sorted_archive[: max(1, min(8, len(sorted_archive)))]
    return [top[int(rng.integers(0, len(top)))] for _ in range(count)]


def _apply_operator(
    params: np.ndarray,
    bounds: list[tuple[float, float]],
    rng: np.random.Generator,
    segment_count: int,
    active_segments: np.ndarray,
    operator: str,
    field_values: np.ndarray,
    parent_result: dict | None,
) -> np.ndarray:
    has_field_param = len(bounds) == 3 * segment_count + 1
    planar_passive_layout = _is_planar_passive_layout(bounds, segment_count)
    if segment_count <= 0:
        return _global_gaussian_mutation(params, bounds, rng, scale=0.10)

    if operator == "elite_global_mutation":
        return _global_gaussian_mutation(params, bounds, rng, scale=0.09)

    if operator == "bend_toward_target":
        bend_need = _segment_bend_need(parent_result, segment_count)
        for segment in active_segments:
            seg = int(segment)
            if planar_passive_layout:
                _nudge_planar_moment_toward_residual(params, bounds, seg, bend_need[seg], rng)
                _jitter_param(params, bounds, 2 * segment_count + seg, rng, scale=0.05)
            else:
                idx = segment_count + seg
                _jitter_param(params, bounds, idx, rng, scale=0.18)
        return params

    if operator == "panel_bend_up":
        for segment in active_segments:
            seg = int(segment)
            if planar_passive_layout:
                _set_planar_panel_moment(params, bounds, seg, target_angle=0.5 * np.pi, rng=rng)
                _raise_activity(params, bounds, 2 * segment_count + seg, rng, amount=(0.08, 0.22))
            else:
                _jitter_param(params, bounds, segment_count + seg, rng, scale=0.14)
        return params

    if operator == "panel_bend_down":
        for segment in active_segments:
            seg = int(segment)
            if planar_passive_layout:
                _set_planar_panel_moment(params, bounds, seg, target_angle=-0.5 * np.pi, rng=rng)
                _raise_activity(params, bounds, 2 * segment_count + seg, rng, amount=(0.08, 0.22))
            else:
                _jitter_param(params, bounds, segment_count + seg, rng, scale=0.14)
        return params

    if operator == "panel_activate":
        for segment in active_segments:
            seg = int(segment)
            if planar_passive_layout:
                _raise_activity(params, bounds, 2 * segment_count + seg, rng, amount=(0.10, 0.28))
                _jitter_param(params, bounds, seg, rng, scale=0.08)
            else:
                _jitter_param(params, bounds, seg, rng, scale=0.16)
        return params

    if operator == "soften_local_hinge":
        hinge_segments = _expand_active_segments(active_segments, segment_count, radius=2)
        for segment in hinge_segments:
            seg = int(segment)
            idx = segment_count + seg if planar_passive_layout else 2 * segment_count + seg
            if planar_passive_layout:
                low, high = bounds[idx]
                params[idx] = np.clip(params[idx] + rng.uniform(0.12, 0.30) * (high - low), low, high)
                # Hinges should be mechanically compliant, not strong local
                # actuators. Reduce activity where we request a stronger hinge.
                activity_idx = 2 * segment_count + seg
                a_low, a_high = bounds[activity_idx]
                params[activity_idx] = np.clip(params[activity_idx] - rng.uniform(0.16, 0.42) * (a_high - a_low), a_low, a_high)
            else:
                _jitter_param(params, bounds, idx, rng, scale=0.10)
        return params

    if operator == "hinge_side_rails":
        hinge_segments = _expand_active_segments(active_segments, segment_count, radius=2)
        for segment in hinge_segments:
            seg = int(segment)
            if planar_passive_layout:
                _set_hinge_mechanism(params, bounds, segment_count, seg, mode_value=0.76, rng=rng, strength_floor=0.82)
            else:
                _jitter_param(params, bounds, 2 * segment_count + seg, rng, scale=0.12)
        return params

    if operator == "hinge_center_neck":
        hinge_segments = _expand_active_segments(active_segments, segment_count, radius=2)
        for segment in hinge_segments:
            seg = int(segment)
            if planar_passive_layout:
                _set_hinge_mechanism(params, bounds, segment_count, seg, mode_value=0.92, rng=rng, strength_floor=0.88)
            else:
                _jitter_param(params, bounds, 2 * segment_count + seg, rng, scale=0.18)
        return params

    if operator == "quiet_hinge_magnetization":
        for segment in active_segments:
            seg = int(segment)
            if planar_passive_layout:
                activity_idx = 2 * segment_count + seg
                low, high = bounds[activity_idx]
                params[activity_idx] = np.clip(params[activity_idx] - rng.uniform(0.08, 0.22) * (high - low), low, high)
            elif rng.random() < 0.65:
                params[seg] = -params[seg]
            else:
                _jitter_param(params, bounds, seg, rng, scale=0.35)
        return params

    if operator == "field_refine" and has_field_param:
        _jitter_param(params, bounds, len(bounds) - 1, rng, scale=0.12)
        _snap_single_field_value(params, field_values)
        return params

    if operator == "field_sweep" and has_field_param:
        choices = field_values if field_values.size else np.asarray([0.03, 0.045, 0.06, 0.075, 0.09])
        params[-1] = float(rng.choice(choices))
        return params

    if operator == "mixed_physical_refine":
        bend_need = _segment_bend_need(parent_result, segment_count)
        for segment in active_segments:
            seg = int(segment)
            if planar_passive_layout:
                _nudge_planar_moment_toward_residual(params, bounds, seg, bend_need[seg], rng)
                _jitter_param(params, bounds, segment_count + seg, rng, scale=0.08)
                if rng.random() < 0.35:
                    activity_idx = 2 * segment_count + seg
                    low, high = bounds[activity_idx]
                    params[activity_idx] = np.clip(params[activity_idx] - rng.uniform(0.02, 0.12) * (high - low), low, high)
            else:
                _jitter_param(params, bounds, segment_count + seg, rng, scale=0.20)
                _jitter_param(params, bounds, 2 * segment_count + seg, rng, scale=0.07)
            if (not planar_passive_layout) and rng.random() < 0.25:
                params[seg] = -params[seg]
        if has_field_param and rng.random() < 0.45:
            _jitter_param(params, bounds, len(bounds) - 1, rng, scale=0.08)
            _snap_single_field_value(params, field_values)
        return params

    return _global_gaussian_mutation(params, bounds, rng, scale=0.08)


def _set_planar_panel_moment(
    params: np.ndarray,
    bounds: list[tuple[float, float]],
    segment: int,
    target_angle: float,
    rng: np.random.Generator,
) -> None:
    """Move one panel toward a named 2D bending primitive.

    For the current 2D triangle target this is still "up/down bending".
    A future 3D target should add primitives such as twist_cw/twist_ccw here
    instead of pretending every deformation is a panel/hinge split.
    """
    low, high = bounds[segment]
    current = float(params[segment])
    delta = np.arctan2(np.sin(target_angle - current), np.cos(target_angle - current))
    params[segment] = np.clip(current + 0.62 * delta + rng.normal(0.0, 0.08), low, high)


def _raise_activity(
    params: np.ndarray,
    bounds: list[tuple[float, float]],
    idx: int,
    rng: np.random.Generator,
    amount: tuple[float, float],
) -> None:
    low, high = bounds[idx]
    params[idx] = np.clip(params[idx] + rng.uniform(*amount) * (high - low), low, high)


def _lower_activity(
    params: np.ndarray,
    bounds: list[tuple[float, float]],
    idx: int,
    rng: np.random.Generator,
    amount: tuple[float, float],
) -> None:
    low, high = bounds[idx]
    params[idx] = np.clip(params[idx] - rng.uniform(*amount) * (high - low), low, high)


def _set_hinge_mechanism(
    params: np.ndarray,
    bounds: list[tuple[float, float]],
    segment_count: int,
    segment: int,
    mode_value: float,
    rng: np.random.Generator,
    strength_floor: float = 0.72,
) -> None:
    """Request a hinge morphology while keeping the hinge weakly magnetized."""
    hinge_idx = segment_count + segment
    low, high = bounds[hinge_idx]
    value = max(strength_floor, mode_value + rng.normal(0.0, 0.025))
    params[hinge_idx] = np.clip(value, low, high)
    _lower_activity(params, bounds, 2 * segment_count + segment, rng, amount=(0.22, 0.55))


def _expand_active_segments(active_segments: np.ndarray, segment_count: int, radius: int) -> np.ndarray:
    """Turn a point correction into a small physical hinge band.

    A one-column notch is usually too weak or too dependent on numerical
    accidents. Kirigami/compliant mechanisms use a finite hinge band: nearby
    columns share the release of stiffness while adjacent panels carry moment.
    """
    if segment_count <= 0 or active_segments.size == 0:
        return np.asarray([], dtype=int)
    out: set[int] = set()
    for seg in np.asarray(active_segments, dtype=int):
        for value in range(int(seg) - radius, int(seg) + radius + 1):
            if 0 <= value < segment_count:
                out.add(value)
    return np.asarray(sorted(out), dtype=int)


def _is_planar_passive_layout(bounds: list[tuple[float, float]], segment_count: int) -> bool:
    if segment_count <= 0 or len(bounds) < 3 * segment_count:
        return False
    first_low, first_high = bounds[0]
    second_low, second_high = bounds[segment_count]
    third_low, third_high = bounds[2 * segment_count]
    return (
        first_low <= -3.0
        and first_high >= 3.0
        and 0.0 <= second_low <= second_high <= 1.0
        and 0.0 <= third_low <= third_high <= 1.0
    )


def _global_gaussian_mutation(
    params: np.ndarray,
    bounds: list[tuple[float, float]],
    rng: np.random.Generator,
    scale: float,
) -> np.ndarray:
    for idx in range(len(params)):
        _jitter_param(params, bounds, idx, rng, scale=scale)
    return params


def _snap_field_values(
    candidates: np.ndarray,
    bounds: list[tuple[float, float]],
    segment_count: int,
    field_values: np.ndarray,
) -> np.ndarray:
    if not field_values.size or len(bounds) != 3 * segment_count + 1:
        return candidates
    out = np.asarray(candidates, dtype=float).copy()
    for row in out:
        _snap_single_field_value(row, field_values)
    return out


def _snap_single_field_value(params: np.ndarray, field_values: np.ndarray) -> None:
    if not field_values.size or params.size == 0:
        return
    idx = int(np.argmin(np.abs(field_values - params[-1])))
    params[-1] = float(field_values[idx])


def _jitter_param(
    params: np.ndarray,
    bounds: list[tuple[float, float]],
    idx: int,
    rng: np.random.Generator,
    scale: float,
) -> None:
    low, high = bounds[idx]
    width = float(high - low)
    params[idx] = np.clip(params[idx] + rng.normal(0.0, scale * width), low, high)


def _segment_bend_need(result: dict | None, segment_count: int) -> np.ndarray:
    if result is None or segment_count <= 0:
        return np.zeros(max(segment_count, 0), dtype=float)
    residual = result.get("signed_edge_residual")
    if residual is None:
        residual = _target_edge_z(result) - np.asarray(result["edge_z"], dtype=float)
    return _segment_means(np.asarray(residual, dtype=float), segment_count)


def _nudge_planar_moment_toward_residual(
    params: np.ndarray,
    bounds: list[tuple[float, float]],
    segment: int,
    bend_need: float,
    rng: np.random.Generator,
) -> None:
    """Move planar x-z magnetization toward a bend-correcting moment.

    B is along +z in the current experiments, so the in-plane x component is
    the main source of a y-axis torque. The exact simulator response is still
    learned from oracle feedback; this function only turns target residual
    into a physically interpretable proposal instead of a blind angle jitter.
    """
    low, high = bounds[segment]
    if abs(float(bend_need)) < 1e-12:
        _jitter_param(params, bounds, segment, rng, scale=0.18)
        return
    # Try the two opposite panel-moment families. The MCTS feedback will learn
    # which sign is useful for the simulator/geometry convention.
    target = 0.5 * np.pi if bend_need > 0.0 else -0.5 * np.pi
    if rng.random() < 0.20:
        target = -target
    current = float(params[segment])
    delta = np.arctan2(np.sin(target - current), np.cos(target - current))
    params[segment] = np.clip(current + 0.45 * delta + rng.normal(0.0, 0.15), low, high)


def _tree_feedback(parent: dict | None, child: dict, active_region: str) -> float:
    """Reward the tree for point-level physical response.

    A good action is one that makes the points it touched move in the direction
    they still need to move: upward residual should produce upward displacement,
    downward residual should produce downward displacement. The global shape
    error is kept for reporting and archive comparison, but the tree update uses
    pointwise directional credit instead of a single all-shape score.
    """
    return _response_metrics(parent, child, active_region)["tree_feedback"]


def _response_metrics(parent: dict | None, child: dict, active_region: str) -> dict[str, float | list[int]]:
    if parent is None:
        child_error = np.abs(_signed_residual(child))
        initial_score = _design_score(child)
        return {
            "active_segments": [],
            "active_points": [],
            "global_gain": initial_score,
            "local_gain": initial_score,
            "residual_gain": 0.0,
            "slope_gain": 0.0,
            "point_directional_gain": 0.0,
            "wrong_way_fraction": 0.0,
            "remote_damage": 0.0,
            "local_error_before": float("nan"),
            "local_error_after": float(np.nanmean(child_error)) if child_error.size else float("nan"),
            "tree_feedback": initial_score,
        }
    segment_count = max(_infer_segment_count_from_result(child), 1)
    active_segments = _segments_for_region(active_region, segment_count, parent)
    point_data = _point_response_data(parent, child)
    if point_data is None:
        global_gain = float(parent["shape_error"] - child["shape_error"])
        return {
            "active_segments": active_segments.astype(int).tolist(),
            "active_points": [],
            "global_gain": global_gain,
            "local_gain": global_gain,
            "residual_gain": 0.0,
            "slope_gain": 0.0,
            "point_directional_gain": 0.0,
            "wrong_way_fraction": 0.0,
            "remote_damage": 0.0,
            "local_error_before": float("nan"),
            "local_error_after": float("nan"),
            "tree_feedback": global_gain,
        }

    x_indices = point_data["x_indices"]
    before_residual_vectors = point_data["before_residual_vectors"]
    after_residual_vectors = point_data["after_residual_vectors"]
    point_motion = point_data["point_motion"]
    point_count = before_residual_vectors.shape[0]
    active_x = _point_indices_for_segments(active_segments, max(segment_count, 1), segment_count)
    active_mask = np.isin(x_indices, active_x)
    if not np.any(active_mask):
        active_mask = np.ones(point_count, dtype=bool)
    active_points = np.flatnonzero(active_mask)

    scale = _point_response_scale(parent, child)
    before_abs = np.linalg.norm(before_residual_vectors, axis=1)
    after_abs = np.linalg.norm(after_residual_vectors, axis=1)
    point_error_gain = np.clip((before_abs - after_abs) / scale, -1.0, 1.0)

    # Each material voxel is its own teacher: residual vector says where this
    # exact point should move in 3D. This prevents a flipped section from being
    # rewarded merely because one edge's z value looks closer.
    desired_direction = np.zeros_like(before_residual_vectors)
    meaningful_vectors = before_abs > 1e-12
    desired_direction[meaningful_vectors] = before_residual_vectors[meaningful_vectors] / before_abs[meaningful_vectors, None]
    point_directional_gain = np.clip(np.sum(desired_direction * point_motion, axis=1) / scale, -1.0, 1.0)
    meaningful = before_abs > 0.03 * scale
    local_mask = active_mask & meaningful
    if not np.any(local_mask):
        local_mask = active_mask

    remote_mask = (~active_mask) & np.isfinite(point_error_gain)
    remote_damage_profile = np.maximum(0.0, -point_error_gain[remote_mask])

    local_gain = _finite_mean(point_error_gain[local_mask])
    directional_gain = _finite_mean(point_directional_gain[local_mask])
    wrong_way_fraction = _wrong_way_fraction(point_directional_gain[local_mask], meaningful[local_mask])
    remote_damage = _finite_mean(remote_damage_profile, default=0.0)
    local_error_before = _finite_mean(before_abs[local_mask] / scale)
    local_error_after = _finite_mean(after_abs[local_mask] / scale)

    before_slope = _segment_means(_local_slope_error(parent), segment_count)
    after_slope = _segment_means(_local_slope_error(child), segment_count)
    if active_segments.size:
        slope_gain = float(np.nanmean(before_slope[active_segments] - after_slope[active_segments]))
    else:
        slope_gain = float(np.nanmean(before_slope - after_slope))
    residual_gain = local_gain
    global_gain = float(parent["shape_error"] - child["shape_error"])
    # Mechanism, not reward tuning: the tree is paid for pointwise local motion
    # in the needed direction, plus actual local error reduction. Remote damage
    # and wrong-way local motion are direct physical contradictions.
    tree_feedback = 0.5 * (local_gain + directional_gain) - remote_damage - wrong_way_fraction
    return {
        "active_segments": active_segments.astype(int).tolist(),
        "active_points": x_indices[active_points].astype(int).tolist(),
        "global_gain": global_gain,
        "local_gain": local_gain,
        "residual_gain": residual_gain,
        "slope_gain": slope_gain,
        "point_directional_gain": directional_gain,
        "wrong_way_fraction": wrong_way_fraction,
        "remote_damage": remote_damage,
        "local_error_before": local_error_before,
        "local_error_after": local_error_after,
        "tree_feedback": float(tree_feedback),
    }


def _point_response_data(parent: dict, child: dict) -> dict[str, np.ndarray] | None:
    parent_residual = parent.get("point_residual_vectors")
    child_residual = child.get("point_residual_vectors")
    parent_final = parent.get("final_positions")
    child_final = child.get("final_positions")
    parent_material = parent.get("material")
    child_material = child.get("material")
    if any(value is None for value in (parent_residual, child_residual, parent_final, child_final, parent_material, child_material)):
        return None

    parent_residual = np.asarray(parent_residual, dtype=float)
    child_residual = np.asarray(child_residual, dtype=float)
    parent_final = np.asarray(parent_final, dtype=float)
    child_final = np.asarray(child_final, dtype=float)
    common = (np.asarray(parent_material) > 0) & (np.asarray(child_material) > 0)
    if parent_residual.shape[:3] != common.shape or child_residual.shape[:3] != common.shape:
        return None
    if not np.any(common):
        return None

    x_indices = np.indices(common.shape)[0][common].astype(int)
    return {
        "x_indices": x_indices,
        "before_residual_vectors": parent_residual[common],
        "after_residual_vectors": child_residual[common],
        "point_motion": child_final[common] - parent_final[common],
    }


def _point_indices_for_segments(active_segments: np.ndarray, point_count: int, segment_count: int) -> np.ndarray:
    if point_count <= 0 or segment_count <= 0 or active_segments.size == 0:
        return np.asarray([], dtype=int)
    if point_count == segment_count:
        return np.asarray([idx for idx in active_segments if 0 <= idx < point_count], dtype=int)
    points: list[int] = []
    for seg in np.asarray(active_segments, dtype=int):
        start = int(np.floor(seg * point_count / segment_count))
        end = int(np.floor((seg + 1) * point_count / segment_count))
        end = max(end, start + 1)
        points.extend(range(max(start, 0), min(end, point_count)))
    return np.unique(np.asarray(points, dtype=int))


def _point_response_scale(parent: dict, child: dict) -> float:
    config = child.get("config", parent.get("config", {}))
    target_cfg = config.get("target", {}) if isinstance(config, dict) else {}
    geometry_cfg = config.get("geometry", {}) if isinstance(config, dict) else {}
    target = _target_edge_z(child)
    target_span = float(np.nanmax(target) - np.nanmin(target)) if target.size else 0.0
    amplitude = abs(float(target_cfg.get("amplitude", 0.0)))
    voxel_size = abs(float(geometry_cfg.get("voxel_size", 0.0)))
    return max(target_span, amplitude, voxel_size, 1e-9)


def _finite_mean(values: np.ndarray, default: float = 0.0) -> float:
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    return float(np.mean(finite)) if finite.size else float(default)


def _wrong_way_fraction(directional_gain: np.ndarray, meaningful: np.ndarray) -> float:
    values = np.asarray(directional_gain, dtype=float)
    mask = np.asarray(meaningful, dtype=bool)
    if values.size == 0:
        return 0.0
    if mask.size != values.size or not np.any(mask):
        mask = np.isfinite(values)
    else:
        mask = mask & np.isfinite(values)
    if not np.any(mask):
        return 0.0
    return float(np.mean(values[mask] < -0.02))


def _append_action_response(
    run_path: Path,
    global_path: Path,
    results_dir: Path,
    iteration: int,
    oracle_index: int,
    region: str,
    operator: str,
    feedback: dict[str, float | list[int]],
    parent: dict,
    child: dict,
) -> None:
    row = [
        str(results_dir),
        iteration,
        oracle_index,
        region,
        operator,
        json.dumps(feedback.get("active_segments", [])),
        json.dumps(feedback.get("active_points", [])),
        parent["shape_error"],
        child["shape_error"],
        feedback["global_gain"],
        feedback["local_gain"],
        feedback["residual_gain"],
        feedback["slope_gain"],
        feedback["point_directional_gain"],
        feedback["wrong_way_fraction"],
        feedback["remote_damage"],
        feedback["local_error_before"],
        feedback["local_error_after"],
        feedback["tree_feedback"],
        float(parent.get("B_magnitude", parent["config"]["magnetics"]["B"][2])),
        float(child.get("B_magnitude", child["config"]["magnetics"]["B"][2])),
        _hole_fraction(parent),
        _hole_fraction(child),
    ]
    for path in (run_path, global_path):
        needs_header = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if needs_header:
                writer.writerow(ACTION_RESPONSE_COLUMNS)
            writer.writerow(row)


def _hole_fraction(result: dict) -> float:
    material = np.asarray(result.get("material", []), dtype=float)
    return float(np.mean(material <= 0.0)) if material.size else 0.0


def _signed_residual(result: dict) -> np.ndarray:
    point_residual = result.get("point_residual_vectors")
    material = result.get("material")
    if point_residual is not None and material is not None:
        residual = np.asarray(point_residual, dtype=float)
        filled = np.asarray(material) > 0
        if residual.shape[:3] == filled.shape:
            profile = np.zeros(filled.shape[0], dtype=float)
            for x_index in range(filled.shape[0]):
                active = filled[x_index]
                profile[x_index] = float(np.mean(residual[x_index][active, 2])) if np.any(active) else np.nan
            return profile
    residual = result.get("signed_edge_residual")
    if residual is not None:
        return np.asarray(residual, dtype=float)
    return _target_edge_z(result) - np.asarray(result["edge_z"], dtype=float)


def _local_slope_error(result: dict) -> np.ndarray:
    sim = np.asarray(result["edge_z"], dtype=float)
    target = _target_edge_z(result)
    if sim.size < 2 or target.size < 2:
        return np.zeros_like(sim, dtype=float)
    err = np.abs(np.diff(sim) - np.diff(target))
    return np.r_[err[0], 0.5 * (err[:-1] + err[1:]), err[-1]]


def _local_profile(result: dict) -> np.ndarray:
    for key in ("target_edge_error_profile", "position_error_profile"):
        profile = result.get(key)
        if profile is not None:
            return np.asarray(profile, dtype=float)
    return np.abs(np.asarray(result["edge_z"], dtype=float) - _target_edge_z(result))


def _infer_segment_count_from_result(result: dict) -> int:
    params = np.asarray(result.get("design_params", result.get("params", [])), dtype=float)
    if params.size % 3 == 0:
        return params.size // 3
    if (params.size - 1) % 3 == 0:
        return (params.size - 1) // 3
    return max(len(np.asarray(result.get("edge_z", []), dtype=float)), 1)


def _segments_for_region(region: str, segment_count: int, result: dict) -> np.ndarray:
    if segment_count <= 0:
        return np.asarray([], dtype=int)
    if region == "global":
        return np.arange(segment_count, dtype=int)
    if region == "next_unresolved":
        return _next_unresolved_neighborhood(result, segment_count)
    if region == "next_panel":
        mechanism = _target_mechanism_scores(result, segment_count)
        scores = _segment_means(_local_profile(result), segment_count) * mechanism["panel"]
        return _first_significant_neighborhood(scores, segment_count)
    if region == "next_hinge":
        mechanism = _target_mechanism_scores(result, segment_count)
        scores = _segment_means(_local_profile(result), segment_count) * mechanism["hinge"]
        return _first_significant_neighborhood(scores, segment_count)
    if region == "worst_error":
        scores = _segment_means(_local_profile(result), segment_count)
        return _neighborhood(int(np.nanargmax(scores)), segment_count)
    if region == "under_bent":
        residual_scores = _segment_means(_signed_residual(result), segment_count)
        residual_scores = _apply_mechanism_search_mask(residual_scores, result, segment_count)
        return _neighborhood(int(np.nanargmax(residual_scores)), segment_count, radius=2)
    if region == "over_bent":
        residual_scores = _segment_means(_signed_residual(result), segment_count)
        residual_scores = _apply_mechanism_search_mask(-residual_scores, result, segment_count)
        return _neighborhood(int(np.nanargmax(residual_scores)), segment_count, radius=2)
    if region == "slope_mismatch":
        slope_scores = _segment_means(_local_slope_error(result), segment_count)
        return _neighborhood(int(np.nanargmax(slope_scores)), segment_count)
    if region == "hinge_candidate":
        curvature_scores = _target_curvature_scores(result, segment_count)
        error_scores = _segment_means(_local_profile(result), segment_count)
        scores = curvature_scores * (0.5 + error_scores / max(float(np.nanmax(error_scores)), 1e-12))
        return _neighborhood(int(np.nanargmax(scores)), segment_count)
    return np.arange(segment_count, dtype=int)


def _next_unresolved_neighborhood(result: dict, segment_count: int) -> np.ndarray:
    profile = _segment_means(_local_profile(result), segment_count)
    slope = _segment_means(_local_slope_error(result), segment_count)
    profile_norm = profile / max(float(np.nanmax(profile)), 1e-12)
    slope_norm = slope / max(float(np.nanmax(slope)), 1e-12)
    scores = 0.70 * profile_norm + 0.30 * slope_norm
    return _first_significant_neighborhood(scores, segment_count)


def _first_significant_neighborhood(scores: np.ndarray, segment_count: int) -> np.ndarray:
    if scores.size == 0:
        return np.arange(segment_count, dtype=int)
    finite = np.asarray(scores, dtype=float)
    max_score = float(np.nanmax(finite)) if finite.size else 0.0
    if max_score <= 1e-12:
        return _neighborhood(0, segment_count)
    threshold = max(0.35 * max_score, float(np.nanmedian(finite) + 0.20 * np.nanstd(finite)))
    hits = np.flatnonzero(finite >= threshold)
    center = int(hits[0]) if hits.size else int(np.nanargmax(finite))
    return _neighborhood(center, segment_count)


def _target_mechanism_scores(result: dict, segment_count: int) -> dict[str, np.ndarray]:
    """Read the target shape as a mechanism prior, not a reward penalty.

    High curvature means "this region can become a hinge"; low curvature means
    "this should behave like a panel". The MCTS feedback can still move the
    final decision by rewarding or rejecting the resulting simulation response.
    """
    hinge = _target_curvature_scores(result, segment_count)
    if hinge.size == 0:
        hinge = np.zeros(segment_count, dtype=float)
    if float(np.nanmax(hinge)) > 1e-12:
        hinge = hinge / float(np.nanmax(hinge))
    panel = 1.0 - np.clip(hinge, 0.0, 1.0)
    transition = np.clip(1.0 - np.abs(hinge - 0.45) / 0.45, 0.0, 1.0)
    return {"panel": panel, "hinge": hinge, "transition": transition}


def _apply_mechanism_search_mask(scores: np.ndarray, result: dict, segment_count: int) -> np.ndarray:
    """Suppress fixed-end and flat-prefix artifacts in mechanism-region search.

    The first few clamped/prefix columns can carry residuals because of boundary
    constraints, but they are not where a new hinge should be created. Keep the
    target transition region searchable while avoiding the fixed endpoint trap.
    """
    out = np.asarray(scores, dtype=float).copy()
    if out.size == 0:
        return out
    target = _target_edge_z(result)
    if target.size:
        active = np.zeros_like(target, dtype=bool)
        active |= np.abs(target) > 0.03 * max(float(np.nanmax(np.abs(target))), 1e-12)
        if target.size >= 2:
            slope = np.r_[np.diff(target), 0.0]
            active |= np.abs(slope) > 0.03 * max(float(np.nanmax(np.abs(slope))), 1e-12)
        transition = np.flatnonzero(active)
        if transition.size:
            first_active = int(transition[0])
            first_seg = int(np.floor(first_active * segment_count / max(target.size, 1)))
            start = max(2, first_seg - 3)
        else:
            start = 2
    else:
        start = 2
    end = max(start + 1, segment_count - 2)
    mask = np.zeros(segment_count, dtype=bool)
    mask[start:end] = True
    if out.size != segment_count:
        return out
    fill = float(np.nanmin(out)) - 1.0 if np.any(np.isfinite(out)) else -1.0
    out[~mask] = fill
    return out


def _neighborhood(center: int, segment_count: int, radius: int = 1) -> np.ndarray:
    return np.asarray([seg for seg in range(center - radius, center + radius + 1) if 0 <= seg < segment_count], dtype=int)


def _target_curvature_scores(result: dict, segment_count: int) -> np.ndarray:
    target = _target_edge_z(result)
    curvature = np.zeros_like(target, dtype=float)
    if target.size >= 3:
        curvature[1:-1] = np.abs(target[:-2] - 2.0 * target[1:-1] + target[2:])
        curvature[0] = curvature[1]
        curvature[-1] = curvature[-2]
    max_curv = float(np.max(curvature)) if curvature.size else 0.0
    if max_curv > 1e-12:
        curvature = curvature / max_curv
    return _segment_means(curvature, segment_count)


def _sample_uniform(bounds: list[tuple[float, float]], rng: np.random.Generator, n: int) -> np.ndarray:
    lows = np.asarray([low for low, _high in bounds], dtype=float)
    highs = np.asarray([high for _low, high in bounds], dtype=float)
    return rng.uniform(lows, highs, size=(n, len(bounds)))


def _load_warm_start_params(
    warm_start_designs: list[str | Path] | None,
    bounds: list[tuple[float, float]],
) -> list[tuple[np.ndarray, str]]:
    loaded = []
    for path_like in warm_start_designs or []:
        path = Path(path_like)
        if not path.exists():
            print(f"[mcts_bo] warm-start file is missing: {path}", flush=True)
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        params = np.asarray(data.get("params", []), dtype=float)
        if params.size == len(bounds) - 1:
            params = np.append(params, _infer_warm_start_B(path, data))
        if params.size != len(bounds):
            print(
                f"[mcts_bo] warm-start skipped {path}: "
                f"param_count={params.size}, expected={len(bounds)}",
                flush=True,
            )
            continue
        params = _clip_to_bounds(params, bounds)
        loaded.append((params, str(path)))
    return loaded


def _infer_warm_start_B(path: Path, data: dict) -> float:
    if "B_magnitude" in data:
        return float(data["B_magnitude"])
    match = re.search(r"B_(\d+)p(\d+)", str(path))
    if match:
        return float(f"{match.group(1)}.{match.group(2)}")
    return 0.06


def _clip_to_bounds(params: np.ndarray, bounds: list[tuple[float, float]]) -> np.ndarray:
    clipped = params.copy()
    for idx, (low, high) in enumerate(bounds):
        clipped[idx] = np.clip(clipped[idx], low, high)
    return clipped


def _infer_segment_count_from_bounds(bounds: list[tuple[float, float]]) -> int:
    n = len(bounds)
    if n % 3 == 0:
        return n // 3
    if (n - 1) % 3 == 0:
        return (n - 1) // 3
    return 0


def _design_score(result: dict) -> float:
    return float(result["reward"])


def _objectives(result: dict) -> tuple[float, float, float, float]:
    material = np.asarray(result["material"], dtype=float)
    volume_ratio = float(np.mean(material > 0))
    b_value = float(result.get("B_magnitude", result["config"]["magnetics"]["B"][2]))
    return (
        float(result["shape_error"]),
        float(result["roughness"]),
        1.0 - volume_ratio,
        b_value,
    )


def _update_archive(archive: list[ArchiveItem], archive_size: int) -> list[ArchiveItem]:
    if len(archive) <= archive_size:
        return archive

    ranks = _pareto_ranks([item.objectives for item in archive])
    order = sorted(range(len(archive)), key=lambda i: (ranks[i], -archive[i].score))
    selected: list[ArchiveItem] = []
    for idx in order:
        candidate = archive[idx]
        if not _too_close(candidate, selected):
            selected.append(candidate)
        if len(selected) >= archive_size:
            break
    if len(selected) < archive_size:
        selected_ids = {id(item) for item in selected}
        for idx in order:
            if id(archive[idx]) not in selected_ids:
                selected.append(archive[idx])
                selected_ids.add(id(archive[idx]))
            if len(selected) >= archive_size:
                break
    return selected


def _too_close(candidate: ArchiveItem, selected: list[ArchiveItem], threshold: float = 0.035) -> bool:
    if not selected:
        return False
    cand = candidate.params
    for item in selected:
        denom = max(float(np.sqrt(cand.size)), 1.0)
        if float(np.linalg.norm(cand - item.params) / denom) < threshold:
            return True
    return False


def _pareto_ranks(objectives: list[tuple[float, float, float, float]]) -> list[int]:
    n = len(objectives)
    ranks = [0] * n
    remaining = set(range(n))
    rank = 0
    while remaining:
        front = []
        for i in remaining:
            if not any(_dominates(objectives[j], objectives[i]) for j in remaining if j != i):
                front.append(i)
        for i in front:
            ranks[i] = rank
        remaining.difference_update(front)
        rank += 1
    return ranks


def _dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def _save_archive(path: Path, archive: list[ArchiveItem]) -> None:
    ranks = _pareto_ranks([item.objectives for item in archive]) if archive else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "archive_index",
                "pareto_rank",
                "score",
                "reward",
                "shape_error",
                "roughness",
                "hole_fraction",
                "B_magnitude",
                "params_json",
            ]
        )
        for idx, item in enumerate(archive):
            shape_error, roughness, hole_fraction, b_value = item.objectives
            writer.writerow(
                [
                    idx,
                    ranks[idx],
                    item.score,
                    item.result["reward"],
                    shape_error,
                    roughness,
                    hole_fraction,
                    b_value,
                    json.dumps(item.params.tolist()),
                ]
            )


def _save_tree(path: Path, root: MCTSNode) -> None:
    path.write_text(json.dumps(_node_to_dict(root), indent=2), encoding="utf-8")


def _node_to_dict(node: MCTSNode) -> dict:
    return {
        "name": node.name,
        "visits": node.visits,
        "value_sum": node.value_sum,
        "mean_value": node.mean_value,
        "children": [_node_to_dict(child) for child in node.children.values()],
    }


def _target_edge_z(result: dict) -> np.ndarray:
    target_positions = result.get("target_positions")
    if target_positions is not None:
        edge_y = result["config"]["target"]["edge_y_index"]
        return np.asarray(target_positions, dtype=float)[:, edge_y, 0, 2]
    return np.asarray(result["target_z"], dtype=float)


def _segment_means(values: np.ndarray, segment_count: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    means = np.zeros(segment_count, dtype=float)
    for segment in range(segment_count):
        start = int(np.floor(segment * len(values) / segment_count))
        end = int(np.floor((segment + 1) * len(values) / segment_count))
        means[segment] = float(np.nanmean(values[start:end])) if end > start else 0.0
    return means
