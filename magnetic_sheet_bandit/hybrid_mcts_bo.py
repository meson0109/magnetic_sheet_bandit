from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time
from typing import Callable

import numpy as np

from .bandit import save_best_design


REGION_ACTIONS = ("global", "high_error", "left", "center", "right")
OPERATOR_ACTIONS = (
    "random_explore",
    "elite_global_mutation",
    "local_phi_refine",
    "local_hole_refine",
    "local_mag_flip",
    "field_refine",
    "field_sweep",
    "mixed_local_refine",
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

    candidate_count = max(int(candidate_count), 16)
    oracle_batch_size = max(int(oracle_batch_size), 1)
    segment_count = _infer_segment_count_from_bounds(bounds)
    field_values_arr = np.asarray(field_values, dtype=float)
    root = _initialize_tree()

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
                "params_json",
            ]
        )

        iteration = 1
        rejected_since_valid = 0

        for warm_params, warm_source in _load_warm_start_params(warm_start_designs, bounds):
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
                selected = [(candidate, np.nan, np.nan, np.nan) for candidate in candidates]
                region_node = root.child(region)
                operator_node = region_node.child(operator)
            else:
                if surrogate is None or len(X) == init_samples or iteration % retrain_interval == 0:
                    surrogate = _fit_surrogate(X, y, seed)

                region_node = _ucb_select(root, REGION_ACTIONS, iteration)
                operator_node = _ucb_select(region_node, OPERATOR_ACTIONS, iteration)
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

            for oracle_index, (params, mu, sigma, acquisition) in enumerate(selected, start=1):
                result = evaluate(params)
                if result.get("invalid_reason") is not None:
                    rejected_since_valid += 1
                    if rejected_since_valid == 1 or rejected_since_valid % 25 == 0:
                        print(
                            f"[mcts_bo] rejected invalid candidate "
                            f"count={rejected_since_valid} reason={result['invalid_reason']}",
                            flush=True,
                        )
                    continue

                elapsed_s = time.time() - iter_start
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

                reward_for_tree = score - best_score if np.isfinite(best_score) else score
                _backpropagate(operator_node, reward_for_tree)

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
                        elapsed_s,
                        json.dumps(np.asarray(params, dtype=float).tolist()),
                    ]
                )
                print(
                    f"[mcts_bo] {iteration}/{iterations} "
                    f"region={region} op={operator} "
                    f"reward={result['reward']:.6f} score={score:.6f} best={best_score:.6f} "
                    f"shape_error={result['shape_error']:.6f} "
                    f"B={float(result.get('B_magnitude', 0.0)):.4f} "
                    f"archive={len(archive)} iter_time={elapsed_s:.2f}s",
                    flush=True,
                )
                iteration += 1
                rejected_since_valid = 0
                if iteration > iterations:
                    break

    if best is None:
        raise RuntimeError("mcts_bo_search finished without a valid oracle evaluation.")

    save_best_design(results_dir, best, render_artifacts=True)
    _save_archive(results_dir / "archive.csv", archive)
    _save_tree(results_dir / "mcts_tree.json", root)
    return best


def _initialize_tree() -> MCTSNode:
    root = MCTSNode("root")
    for region in REGION_ACTIONS:
        region_node = root.child(region)
        for operator in OPERATOR_ACTIONS:
            region_node.child(operator)
    root.child("warm_start").child("oracle_seed")
    return root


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


def _rank_candidates(candidates: np.ndarray, surrogate, kappa: float, k: int):
    if surrogate is None:
        return [(candidate, np.nan, np.nan, np.nan) for candidate in candidates[:k]]
    try:
        mu, sigma = surrogate.predict(candidates, return_std=True)
    except TypeError:
        tree_preds = np.asarray([tree.predict(candidates) for tree in getattr(surrogate, "estimators_", [])], dtype=float)
        if tree_preds.size:
            mu = np.mean(tree_preds, axis=0)
            sigma = np.std(tree_preds, axis=0)
        else:
            mu = np.asarray(surrogate.predict(candidates), dtype=float)
            sigma = np.zeros_like(mu)
    acquisition = mu + kappa * sigma
    order = np.argsort(acquisition)[::-1][:k]
    return [(candidates[i], float(mu[i]), float(sigma[i]), float(acquisition[i])) for i in order]


def _generate_candidate_pool(
    bounds: list[tuple[float, float]],
    rng: np.random.Generator,
    archive: list[ArchiveItem],
    segment_count: int,
    region: str,
    operator: str,
    count: int,
    field_values: np.ndarray,
) -> np.ndarray:
    if not archive or operator == "random_explore":
        return _snap_field_values(_sample_uniform(bounds, rng, count), bounds, segment_count, field_values)

    candidates = []
    elites = _elite_pool(archive, rng, count)
    for base_item in elites:
        params = base_item.params.copy()
        active_segments = _segments_for_region(region, segment_count, base_item.result)
        params = _apply_operator(params, bounds, rng, segment_count, active_segments, operator, field_values)
        candidates.append(params)

    random_count = max(count // 5, 4)
    candidates.extend(_sample_uniform(bounds, rng, random_count))
    return _snap_field_values(np.asarray(candidates[:count], dtype=float), bounds, segment_count, field_values)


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
) -> np.ndarray:
    has_field_param = len(bounds) == 3 * segment_count + 1
    planar_passive_layout = _is_planar_passive_layout(bounds, segment_count)
    if segment_count <= 0:
        return _global_gaussian_mutation(params, bounds, rng, scale=0.10)

    if operator == "elite_global_mutation":
        return _global_gaussian_mutation(params, bounds, rng, scale=0.09)

    if operator == "local_phi_refine":
        for segment in active_segments:
            idx = int(segment) if planar_passive_layout else segment_count + int(segment)
            _jitter_param(params, bounds, idx, rng, scale=0.18)
        return params

    if operator == "local_hole_refine":
        for segment in active_segments:
            idx = segment_count + int(segment) if planar_passive_layout else 2 * segment_count + int(segment)
            _jitter_param(params, bounds, idx, rng, scale=0.10)
        return params

    if operator == "local_mag_flip":
        for segment in active_segments:
            if planar_passive_layout:
                _jitter_param(params, bounds, int(segment), rng, scale=0.28)
            elif rng.random() < 0.65:
                params[int(segment)] = -params[int(segment)]
            else:
                _jitter_param(params, bounds, int(segment), rng, scale=0.35)
        return params

    if operator == "field_refine" and has_field_param:
        _jitter_param(params, bounds, len(bounds) - 1, rng, scale=0.12)
        _snap_single_field_value(params, field_values)
        return params

    if operator == "field_sweep" and has_field_param:
        choices = field_values if field_values.size else np.asarray([0.03, 0.045, 0.06, 0.075, 0.09])
        params[-1] = float(rng.choice(choices))
        return params

    if operator == "mixed_local_refine":
        for segment in active_segments:
            seg = int(segment)
            if planar_passive_layout:
                _jitter_param(params, bounds, seg, rng, scale=0.20)
                _jitter_param(params, bounds, segment_count + seg, rng, scale=0.08)
                if rng.random() < 0.35:
                    _jitter_param(params, bounds, 2 * segment_count + seg, rng, scale=0.12)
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


def _segments_for_region(region: str, segment_count: int, result: dict) -> np.ndarray:
    if segment_count <= 0:
        return np.asarray([], dtype=int)
    if region == "global":
        return np.arange(segment_count, dtype=int)
    if region == "left":
        return np.arange(0, max(1, segment_count // 3), dtype=int)
    if region == "center":
        start = segment_count // 3
        end = max(start + 1, 2 * segment_count // 3)
        return np.arange(start, end, dtype=int)
    if region == "right":
        return np.arange(2 * segment_count // 3, segment_count, dtype=int)
    if region == "high_error":
        profile = result.get("position_error_profile")
        if profile is None:
            residual = np.abs(np.asarray(result["edge_z"], dtype=float) - _target_edge_z(result))
            profile = residual
        scores = _segment_means(np.asarray(profile, dtype=float), segment_count)
        center = int(np.nanargmax(scores))
        return np.asarray([seg for seg in (center - 1, center, center + 1) if 0 <= seg < segment_count], dtype=int)
    return np.arange(segment_count, dtype=int)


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
