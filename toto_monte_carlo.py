from __future__ import annotations

import argparse
import math
import re
from io import BytesIO
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


NUMBER_COLUMNS = ["Winning Number 1", "2", "3", "4", "5", "6"]
DEFAULT_FILE = "Toto-16-03-2026.xlsx"
METHOD_FREQUENCY = "Frequency"
METHOD_RECENCY = "Recency Weighted"
METHOD_HOT_COLD = "Hot-Cold Blend"
METHOD_GAP = "Gap Analysis"
METHOD_MARKOV = "Markov"
METHOD_GRADIENT_BOOSTING = "Gradient Boosting"
METHOD_MONTE_CARLO = "Monte Carlo"
EST_PRIZES = {6: 1_000_000.0, 5: 1_500.0, 4: 50.0, 3: 10.0}
BET_COST = 1.0
GRADIENT_BOOSTING_HISTORY_DRAWS = 400
GRADIENT_BOOSTING_MIN_HISTORY = 30
GRADIENT_BOOSTING_RECENT_WINDOWS = (3, 5, 10, 20, 40)
GRADIENT_BOOSTING_BLEND_WEIGHTS = {
    "model": 0.55,
    "markov": 0.20,
    "weighted": 0.15,
    "frequency": 0.10,
}
ENSEMBLE_SCORE_WEIGHTS = {
    "frequency": 0.15,
    "recency": 0.10,
    "hot_cold": 0.10,
    "gap": 0.10,
    "markov": 0.15,
    "gradient_boost": 0.20,
    "monte_carlo": 0.10,
    "structural": 0.10,
}
DEFAULT_CANDIDATE_SET_TARGET = 2000
MIN_CANDIDATE_SET_TARGET = 1000
MAX_CANDIDATE_SET_TARGET = 5000
DEFAULT_BACKTEST_CANDIDATE_SET_TARGET = 250
MAX_BACKTEST_CANDIDATE_SET_TARGET = 600
DIVERSIFIED_TOP_SET_COUNT = 10
NUMBER_RANGE_BUCKETS = ((1, 10), (11, 20), (21, 30), (31, 40), (41, 49))
NUMBER_BUCKET_INDEX = tuple(
    next(
        bucket_index
        for bucket_index, (range_start, range_end) in enumerate(NUMBER_RANGE_BUCKETS)
        if range_start <= number <= range_end
    )
    for number in range(1, 50)
)


@dataclass(frozen=True)
class Recommendation:
    method_name: str
    numbers: tuple[int, ...]
    score: float | None = None


@dataclass(frozen=True)
class MonteCarloResult:
    recommended_numbers: tuple[int, ...]
    recommendation_score: float
    simulated_number_counts: Counter[int]
    top_combinations: list[tuple[tuple[int, ...], int]]
    historical_counts: Counter[int]
    draw_count: int


@dataclass(frozen=True)
class BacktestSummary:
    method_name: str
    draws_evaluated: int
    average_hits: float
    best_hits: int
    hit_distribution: dict[int, int]
    total_winnings: float
    total_investment: float
    estimated_roi: float


@dataclass(frozen=True)
class AnalysisResult:
    recommendations: list[Recommendation]
    monte_carlo_result: MonteCarloResult
    backtest_summaries: list[BacktestSummary]
    diversified_sets: list["CandidateSetScore"]
    model_overlap_rows: list["ModelOverlapRow"]
    number_agreement_rows: list["NumberAgreementRow"]
    diagnostics: "DiagnosticsSummary"
    allowed_numbers_by_bucket: dict[tuple[int, int], tuple[int, ...]]
    candidate_pool_size: int
    candidate_space_size: int
    candidate_space_warning: str | None


@dataclass(frozen=True)
class CandidateSetScore:
    numbers: tuple[int, ...]
    final_score: float
    component_scores: dict[str, float]
    explanation: dict[str, str]
    monte_carlo_hits: int
    overlap_penalty: float = 0.0


@dataclass(frozen=True)
class ModelOverlapRow:
    model_a: str
    model_b: str
    overlap_count: int
    shared_numbers: tuple[int, ...]


@dataclass(frozen=True)
class NumberAgreementRow:
    number: int
    support_count: int
    models: tuple[str, ...]


@dataclass(frozen=True)
class DiagnosticsSummary:
    candidate_numbers_before: int
    candidate_numbers_after: int
    candidate_space_size: int
    candidate_pool_generated: int
    unique_candidate_sets: int
    average_top_set_overlap: float
    number_entropy: float
    decade_distribution: dict[str, int]
    structural_average: float


RangeConstraints = dict[tuple[int, int], int]
OddEvenConstraints = dict[str, int]
BandConstraints = dict[tuple[int, int], tuple[tuple[int, int], ...]]
BandWeights = dict[tuple[int, int], tuple[float, ...]]
IncludeExcludeConstraints = dict[str, tuple[int, ...]]
CustomNumberPool = tuple[int, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Toto number-selection methods using historical draws and Monte Carlo simulation.",
    )
    parser.add_argument(
        "--file",
        default=DEFAULT_FILE,
        help="Path to the Excel workbook containing the Toto history.",
    )
    parser.add_argument(
        "--sheet",
        default="Data",
        help="Sheet name containing the draw history.",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=100_000,
        help="Number of Monte Carlo simulations to run for the final recommendation.",
    )
    parser.add_argument(
        "--recency-decay",
        type=float,
        default=0.997,
        help="Recency decay factor between 0 and 1. Higher values flatten recency weighting.",
    )
    parser.add_argument(
        "--pair-weight",
        type=float,
        default=0.35,
        help="Relative influence of historically common number pairs in the Monte Carlo scoring function.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260316,
        help="Random seed for reproducible simulation.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Number of top simulated combinations to display.",
    )
    parser.add_argument(
        "--backtest-draws",
        type=int,
        default=60,
        help="How many most recent draws to use for method comparison backtesting.",
    )
    parser.add_argument(
        "--backtest-simulations",
        type=int,
        default=1000,
        help="Number of Monte Carlo simulations per backtest step.",
    )
    parser.add_argument(
        "--include",
        default="",
        help="Comma-separated numbers that must appear in each generated set.",
    )
    parser.add_argument(
        "--exclude",
        default="",
        help="Comma-separated numbers to remove from the candidate pool.",
    )
    parser.add_argument(
        "--pool",
        default="",
        help="Optional custom number pool. When provided, only numbers from this pool are considered.",
    )
    parser.add_argument(
        "--candidate-pool-target",
        type=int,
        default=DEFAULT_CANDIDATE_SET_TARGET,
        help="Target number of unique candidate sets to generate before ensemble scoring.",
    )
    parser.add_argument(
        "--skip-backtest",
        action="store_true",
        help="Skip the historical backtest comparison.",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export recommendations, top combinations, and backtest results to Excel.",
    )
    parser.add_argument(
        "--export-file",
        default="toto_analysis_export.xlsx",
        help="Excel file path for exported results.",
    )
    return parser.parse_args()


def parse_cli_number_list(raw_value: str) -> tuple[int, ...]:
    if not raw_value.strip():
        return tuple()
    return tuple(int(part.strip()) for part in re.split(r"[\s,;]+", raw_value.strip()) if part.strip())


def load_draw_history(workbook_path: Path, sheet_name: str) -> pd.DataFrame:
    if not workbook_path.exists():
        raise FileNotFoundError(f"Workbook not found: {workbook_path}")

    draws = pd.read_excel(workbook_path, sheet_name=sheet_name)
    required_columns = {"Date", *NUMBER_COLUMNS}
    missing_columns = required_columns.difference(draws.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Workbook is missing required columns: {missing}")

    cleaned = draws[["Date", *NUMBER_COLUMNS]].copy()
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")
    cleaned = cleaned.dropna(subset=["Date"])
    cleaned = cleaned.sort_values("Date").reset_index(drop=True)

    for column in NUMBER_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="raise").astype(int)

    invalid_rows = cleaned[
        cleaned[NUMBER_COLUMNS].apply(
            lambda row: len(set(row)) != 6 or any(number < 1 or number > 49 for number in row),
            axis=1,
        )
    ]
    if not invalid_rows.empty:
        raise ValueError("Workbook contains invalid winning-number rows.")

    return cleaned


def iter_number_rows(draws: pd.DataFrame):
    return draws[NUMBER_COLUMNS].itertuples(index=False, name=None)


def build_historical_counts(draws: pd.DataFrame) -> Counter[int]:
    counts: Counter[int] = Counter()
    for row in iter_number_rows(draws):
        counts.update(row)
    return counts


def build_weighted_scores(draws: pd.DataFrame, recency_decay: float) -> tuple[pd.Series, Counter[int], np.ndarray]:
    if not 0 < recency_decay <= 1:
        raise ValueError("--recency-decay must be between 0 and 1.")

    draw_count = len(draws)
    ages = np.arange(draw_count - 1, -1, -1)
    weights = np.power(recency_decay, ages)
    weighted_scores = pd.Series(0.0, index=np.arange(1, 50), dtype=float)
    historical_counts: Counter[int] = Counter()

    for row_weight, numbers in zip(weights, iter_number_rows(draws), strict=False):
        for number in numbers:
            weighted_scores[number] += float(row_weight)
            historical_counts[number] += 1

    return weighted_scores, historical_counts, weights


def build_number_probabilities(draws: pd.DataFrame, recency_decay: float) -> tuple[np.ndarray, Counter[int], np.ndarray]:
    weighted_scores, historical_counts, weights = build_weighted_scores(draws, recency_decay)
    smoothed = weighted_scores + 1.0
    probabilities = (smoothed / smoothed.sum()).to_numpy(dtype=float)
    return probabilities, historical_counts, weights


def build_pair_scores(draws: pd.DataFrame, row_weights: np.ndarray) -> dict[tuple[int, int], float]:
    pair_scores: dict[tuple[int, int], float] = {}
    for row_weight, row in zip(row_weights, iter_number_rows(draws), strict=False):
        numbers = sorted(row)
        for pair in combinations(numbers, 2):
            pair_scores[pair] = pair_scores.get(pair, 0.0) + float(row_weight)
    return pair_scores


def build_gap_scores(draws: pd.DataFrame) -> pd.Series:
    latest_index = len(draws) - 1
    gap_scores = pd.Series(0.0, index=np.arange(1, 50), dtype=float)
    last_seen: dict[int, int] = {}

    for draw_index, row in enumerate(iter_number_rows(draws)):
        for number in row:
            last_seen[number] = draw_index

    for number in range(1, 50):
        if number in last_seen:
            gap_scores[number] = float(latest_index - last_seen[number])
        else:
            gap_scores[number] = float(len(draws))

    return gap_scores


def normalize_score_series(scores: pd.Series) -> pd.Series:
    min_score = float(scores.min())
    max_score = float(scores.max())
    if np.isclose(min_score, max_score):
        return pd.Series(1.0, index=scores.index, dtype=float)
    return (scores - min_score) / (max_score - min_score)


def build_frequency_score_map(draws: pd.DataFrame) -> pd.Series:
    historical_counts = build_historical_counts(draws)
    raw_scores = pd.Series({number: float(historical_counts.get(number, 0)) for number in range(1, 50)}, dtype=float)
    return normalize_score_series(raw_scores)


def build_recency_score_map(draws: pd.DataFrame, recency_decay: float) -> pd.Series:
    weighted_scores, _, _ = build_weighted_scores(draws, recency_decay)
    return normalize_score_series(weighted_scores)


def build_hot_cold_score_map(draws: pd.DataFrame, recency_decay: float) -> pd.Series:
    historical_counts = build_historical_counts(draws)
    weighted_scores, _, _ = build_weighted_scores(draws, recency_decay)
    gap_scores = build_gap_scores(draws)

    combined_scores = pd.Series(0.0, index=np.arange(1, 50), dtype=float)
    historical_max = max(historical_counts.values(), default=1)
    weighted_max = float(weighted_scores.max()) or 1.0
    gap_max = float(gap_scores.max()) or 1.0

    for number in range(1, 50):
        hot_score = historical_counts.get(number, 0) / historical_max
        recent_score = float(weighted_scores.loc[number]) / weighted_max
        cold_score = float(gap_scores.loc[number]) / gap_max
        combined_scores[number] = (0.45 * hot_score) + (0.30 * recent_score) + (0.25 * cold_score)

    return normalize_score_series(combined_scores)


def build_gap_score_map(draws: pd.DataFrame) -> pd.Series:
    return normalize_score_series(build_gap_scores(draws))


def score_candidate_set_from_number_map(
    numbers: tuple[int, ...],
    score_map: pd.Series,
) -> float:
    return float(score_map.loc[list(numbers)].mean())


def score_candidate_set_from_values(
    numbers: tuple[int, ...],
    score_values: np.ndarray,
) -> float:
    return float(sum(float(score_values[number - 1]) for number in numbers) / len(numbers))


def build_band_membership_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    low_flags = np.zeros(49, dtype=float)
    mid_flags = np.zeros(49, dtype=float)
    high_flags = np.zeros(49, dtype=float)
    for range_start, range_end in NUMBER_RANGE_BUCKETS:
        low_band, mid_band, high_band = default_band_ranges(range_start, range_end)
        low_flags[low_band[0] - 1:low_band[1]] = 1.0
        mid_flags[mid_band[0] - 1:mid_band[1]] = 1.0
        high_flags[high_band[0] - 1:high_band[1]] = 1.0
    return low_flags, mid_flags, high_flags


def build_markov_transition_score_map(draws: pd.DataFrame) -> pd.Series:
    return normalize_score_series(build_markov_transition_scores(draws))


def build_model_score_maps(draws: pd.DataFrame, recency_decay: float) -> dict[str, pd.Series]:
    return {
        METHOD_FREQUENCY: build_frequency_score_map(draws),
        METHOD_RECENCY: build_recency_score_map(draws, recency_decay),
        METHOD_HOT_COLD: build_hot_cold_score_map(draws, recency_decay),
        METHOD_GAP: build_gap_score_map(draws),
        METHOD_MARKOV: build_markov_transition_score_map(draws),
    }


def build_model_recommendations(
    score_maps: dict[str, pd.Series],
    range_constraints: RangeConstraints | None,
    odd_even_constraints: OddEvenConstraints | None,
    band_constraints: BandConstraints | None,
    include_exclude_constraints: IncludeExcludeConstraints | None,
    custom_number_pool: CustomNumberPool | None = None,
) -> list[Recommendation]:
    recommendations: list[Recommendation] = []
    for method_name, score_map in score_maps.items():
        selected_numbers = select_numbers_with_constraints(
            score_map,
            range_constraints,
            odd_even_constraints,
            band_constraints,
            include_exclude_constraints,
            custom_number_pool,
        )
        recommendations.append(Recommendation(method_name, selected_numbers, score_candidate_set_from_number_map(selected_numbers, score_map)))
    return recommendations


def score_structural_balance(numbers: tuple[int, ...]) -> float:
    odd_count = sum(number % 2 == 1 for number in numbers)
    parity_score = 1.0 - (abs(odd_count - 3) / 3.0)

    decade_counts = [sum(range_start <= number <= range_end for number in numbers) for range_start, range_end in NUMBER_RANGE_BUCKETS]
    occupied_decades = sum(count > 0 for count in decade_counts)
    decade_score = occupied_decades / len(NUMBER_RANGE_BUCKETS)

    consecutive_pairs = sum(1 for left, right in zip(numbers, numbers[1:], strict=False) if right - left == 1)
    consecutive_penalty = consecutive_pairs / max(len(numbers) - 1, 1)

    spread_score = min((numbers[-1] - numbers[0]) / 48.0, 1.0)
    structural_score = (0.35 * parity_score) + (0.35 * decade_score) + (0.30 * spread_score) - (0.20 * consecutive_penalty)
    return float(max(0.0, min(structural_score, 1.0)))


def count_valid_candidate_sets(
    allowed_numbers: set[int],
    range_constraints: RangeConstraints,
    odd_even_constraints: OddEvenConstraints,
    include_exclude_constraints: IncludeExcludeConstraints,
    count: int = 6,
) -> int:
    sorted_numbers = sorted(allowed_numbers)
    included_numbers = tuple(sorted(include_exclude_constraints.get("include", tuple())))
    included_set = set(included_numbers)
    optional_numbers = [number for number in sorted_numbers if number not in included_set]

    base_range_counts = [0] * len(NUMBER_RANGE_BUCKETS)
    base_odd_count = 0
    base_even_count = 0
    for number in included_numbers:
        range_index = next(index for index, (range_start, range_end) in enumerate(NUMBER_RANGE_BUCKETS) if range_start <= number <= range_end)
        base_range_counts[range_index] += 1
        if number % 2 == 1:
            base_odd_count += 1
        else:
            base_even_count += 1

    states: dict[tuple[tuple[int, ...], int, int, int], int] = {
        (tuple(base_range_counts), base_odd_count, base_even_count, len(included_numbers)): 1,
    }
    for number in optional_numbers:
        range_index = next(index for index, (range_start, range_end) in enumerate(NUMBER_RANGE_BUCKETS) if range_start <= number <= range_end)
        parity_index = 0 if number % 2 == 1 else 1
        next_states = dict(states)
        for state, ways in states.items():
            range_counts, odd_count, even_count, selected_count = state
            if selected_count >= count:
                continue
            updated_range_counts = list(range_counts)
            updated_range_counts[range_index] += 1
            next_state = (
                tuple(updated_range_counts),
                odd_count + (1 if parity_index == 0 else 0),
                even_count + (1 if parity_index == 1 else 0),
                selected_count + 1,
            )
            next_states[next_state] = next_states.get(next_state, 0) + ways
        states = next_states

    range_requirements = tuple(range_constraints.get(range_bucket, 0) for range_bucket in NUMBER_RANGE_BUCKETS)
    odd_requirement = odd_even_constraints.get("odd", 0)
    even_requirement = odd_even_constraints.get("even", 0)
    return sum(
        ways
        for (range_counts, odd_count, even_count, selected_count), ways in states.items()
        if selected_count == count
        and all(actual >= required for actual, required in zip(range_counts, range_requirements, strict=False))
        and odd_count >= odd_requirement
        and even_count >= even_requirement
    )


def build_sampling_constraint_context(
    range_constraints: RangeConstraints | None,
    odd_even_constraints: OddEvenConstraints | None,
    band_constraints: BandConstraints | None,
    include_exclude_constraints: IncludeExcludeConstraints | None,
    custom_number_pool: CustomNumberPool | None,
    count: int = 6,
) -> tuple[
    RangeConstraints,
    OddEvenConstraints,
    BandConstraints,
    IncludeExcludeConstraints,
    set[int],
    np.ndarray,
    tuple[int, ...],
    set[int],
    tuple[int, ...],
    int,
    int,
]:
    normalized_ranges, normalized_odd_even = normalize_constraints(range_constraints, odd_even_constraints)
    normalized_band_constraints = normalize_band_constraints(band_constraints)
    normalized_include_exclude = normalize_include_exclude_constraints(include_exclude_constraints)
    allowed_numbers = build_allowed_numbers(normalized_band_constraints, normalized_include_exclude, custom_number_pool)
    validate_allowed_numbers(allowed_numbers, normalized_ranges, normalized_odd_even, normalized_include_exclude, count)

    allowed_lookup = np.zeros(50, dtype=bool)
    allowed_lookup[list(allowed_numbers)] = True
    included_numbers = tuple(sorted(normalized_include_exclude.get("include", tuple())))
    included_set = set(included_numbers)
    range_requirements = tuple(normalized_ranges.get(range_bucket, 0) for range_bucket in NUMBER_RANGE_BUCKETS)
    odd_requirement = normalized_odd_even.get("odd", 0)
    even_requirement = normalized_odd_even.get("even", 0)
    return (
        normalized_ranges,
        normalized_odd_even,
        normalized_band_constraints,
        normalized_include_exclude,
        allowed_numbers,
        allowed_lookup,
        included_numbers,
        included_set,
        range_requirements,
        odd_requirement,
        even_requirement,
    )


def normalize_probability_vector(weights: np.ndarray) -> np.ndarray:
    if len(weights) == 0:
        return weights
    total = float(weights.sum())
    if total <= 0:
        return np.full(len(weights), 1.0 / len(weights), dtype=float)
    return weights / total


def fast_matches_constraints(
    numbers: tuple[int, ...],
    allowed_lookup: np.ndarray,
    included_numbers: set[int],
    range_requirements: tuple[int, ...],
    odd_requirement: int,
    even_requirement: int,
) -> bool:
    if included_numbers and not included_numbers.issubset(numbers):
        return False

    range_counts = [0, 0, 0, 0, 0]
    odd_count = 0
    for number in numbers:
        if not allowed_lookup[number]:
            return False
        range_counts[NUMBER_BUCKET_INDEX[number - 1]] += 1
        odd_count += number & 1

    if odd_count < odd_requirement:
        return False

    even_count = len(numbers) - odd_count
    if even_count < even_requirement:
        return False

    return all(actual >= required for actual, required in zip(range_counts, range_requirements, strict=False))


def generate_candidate_pool(
    draws: pd.DataFrame,
    simulations: int,
    recency_decay: float,
    seed: int,
    range_constraints: RangeConstraints | None,
    odd_even_constraints: OddEvenConstraints | None,
    band_constraints: BandConstraints | None,
    band_weights: BandWeights | None,
    include_exclude_constraints: IncludeExcludeConstraints | None,
    custom_number_pool: CustomNumberPool | None,
    target_candidate_count: int | None = None,
) -> tuple[Counter[tuple[int, ...]], pd.Series, int]:
    probabilities, _, _ = build_number_probabilities(draws, recency_decay)
    rng = np.random.default_rng(seed)
    (
        normalized_ranges,
        normalized_odd_even,
        normalized_band_constraints,
        normalized_include_exclude,
        allowed_numbers,
        allowed_lookup,
        included_numbers,
        included_set,
        range_requirements,
        odd_requirement,
        even_requirement,
    ) = build_sampling_constraint_context(
        range_constraints,
        odd_even_constraints,
        band_constraints,
        include_exclude_constraints,
        custom_number_pool,
        6,
    )

    band_weight_vector = build_band_weight_vector(normalized_band_constraints, band_weights)
    adjusted_probabilities = probabilities * band_weight_vector
    adjusted_probabilities = normalize_probability_vector(adjusted_probabilities)

    target = target_candidate_count or min(max(simulations // 10, MIN_CANDIDATE_SET_TARGET), MAX_CANDIDATE_SET_TARGET)
    optional_population = np.array([number for number in sorted(allowed_numbers) if number not in included_set], dtype=int)
    base_probabilities = adjusted_probabilities[optional_population - 1] if len(optional_population) else np.array([], dtype=float)
    base_probabilities = normalize_probability_vector(base_probabilities)
    remaining_slots = 6 - len(included_numbers)

    candidate_counts: Counter[tuple[int, ...]] = Counter()
    usage_counts: Counter[int] = Counter(included_numbers)
    attempts = 0
    max_attempts = max(target * 40, 4000)

    while len(candidate_counts) < target and attempts < max_attempts:
        if remaining_slots == 0:
            sampled = included_numbers
        else:
            strategy = attempts % 3
            if strategy == 0:
                sample_probabilities = base_probabilities
            elif strategy == 1:
                sample_probabilities = np.full(len(optional_population), 1.0 / len(optional_population), dtype=float)
            else:
                coverage_weights = np.array([1.0 / (1.0 + usage_counts.get(number, 0)) for number in optional_population], dtype=float)
                sample_probabilities = normalize_probability_vector(base_probabilities * coverage_weights)

            sampled_optional = rng.choice(optional_population, size=remaining_slots, replace=False, p=sample_probabilities)
            sampled = tuple(sorted((*included_numbers, *sampled_optional.tolist())))
        attempts += 1
        if not fast_matches_constraints(
            sampled,
            allowed_lookup,
            included_set,
            range_requirements,
            odd_requirement,
            even_requirement,
        ):
            continue
        candidate_counts[sampled] += 1
        usage_counts.update(sampled)

    monte_carlo_support = pd.Series(0.0, index=np.arange(1, 50), dtype=float)
    total_hits = sum(candidate_counts.values())
    if total_hits > 0:
        number_support_counts: Counter[int] = Counter()
        for combination, hits in candidate_counts.items():
            for number in combination:
                number_support_counts[number] += hits
        for number in range(1, 50):
            monte_carlo_support[number] = number_support_counts.get(number, 0) / total_hits
        monte_carlo_support = normalize_score_series(monte_carlo_support)

    return candidate_counts, monte_carlo_support, attempts


def resolve_backtest_candidate_pool_target(
    backtest_simulations: int,
    candidate_pool_target: int | None,
) -> int:
    if candidate_pool_target is not None:
        return candidate_pool_target
    return min(
        max(backtest_simulations // 2, DEFAULT_BACKTEST_CANDIDATE_SET_TARGET),
        MAX_BACKTEST_CANDIDATE_SET_TARGET,
    )


def generate_all_candidate_sets(
    range_constraints: RangeConstraints | None,
    odd_even_constraints: OddEvenConstraints | None,
    band_constraints: BandConstraints | None,
    include_exclude_constraints: IncludeExcludeConstraints | None,
    custom_number_pool: CustomNumberPool | None,
    count: int = 6,
) -> Counter[tuple[int, ...]]:
    (
        _normalized_ranges,
        _normalized_odd_even,
        _normalized_band_constraints,
        _normalized_include_exclude,
        allowed_numbers,
        allowed_lookup,
        included_numbers,
        included_set,
        range_requirements,
        odd_requirement,
        even_requirement,
    ) = build_sampling_constraint_context(
        range_constraints,
        odd_even_constraints,
        band_constraints,
        include_exclude_constraints,
        custom_number_pool,
        count,
    )

    remaining_slots = count - len(included_numbers)
    optional_numbers = [number for number in sorted(allowed_numbers) if number not in included_set]
    candidate_counts: Counter[tuple[int, ...]] = Counter()

    if remaining_slots == 0:
        sampled = included_numbers
        if fast_matches_constraints(sampled, allowed_lookup, included_set, range_requirements, odd_requirement, even_requirement):
            candidate_counts[sampled] = 1
        return candidate_counts

    for optional_selection in combinations(optional_numbers, remaining_slots):
        candidate = tuple(sorted((*included_numbers, *optional_selection)))
        if fast_matches_constraints(candidate, allowed_lookup, included_set, range_requirements, odd_requirement, even_requirement):
            candidate_counts[candidate] = 1

    return candidate_counts


def build_gradient_boosting_probability_map(
    draws: pd.DataFrame,
    recency_decay: float,
) -> pd.Series:
    training_draws = draws.iloc[-GRADIENT_BOOSTING_HISTORY_DRAWS:].reset_index(drop=True)
    if len(training_draws) < max(2, GRADIENT_BOOSTING_MIN_HISTORY + 1):
        return build_markov_transition_score_map(draws)

    features, labels, prediction_features = build_gradient_boosting_datasets(training_draws, recency_decay)
    if len(np.unique(labels)) < 2:
        return build_markov_transition_score_map(draws)

    weighted_scores, historical_counts, _ = build_weighted_scores(training_draws, recency_decay)
    markov_scores = build_markov_transition_scores(training_draws)
    weighted_component = weighted_scores / max(float(weighted_scores.max()), 1.0)
    frequency_component = pd.Series(
        {number: historical_counts.get(number, 0) for number in range(1, 50)},
        dtype=float,
    )
    frequency_component = frequency_component / max(float(frequency_component.max()), 1.0)
    markov_component = markov_scores / max(float(markov_scores.max()), 1.0)

    model = HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_depth=4,
        max_iter=180,
        min_samples_leaf=12,
        l2_regularization=0.2,
        random_state=20260316,
    )
    model.fit(features, labels)
    probabilities = model.predict_proba(prediction_features)[:, 1]
    model_scores = pd.Series(probabilities, index=np.arange(1, 50), dtype=float)
    blended_scores = (
        GRADIENT_BOOSTING_BLEND_WEIGHTS["model"] * model_scores
        + GRADIENT_BOOSTING_BLEND_WEIGHTS["markov"] * markov_component
        + GRADIENT_BOOSTING_BLEND_WEIGHTS["weighted"] * weighted_component
        + GRADIENT_BOOSTING_BLEND_WEIGHTS["frequency"] * frequency_component
    )
    return normalize_score_series(blended_scores)


def build_explanation_for_candidate(
    numbers: tuple[int, ...],
    component_scores: dict[str, float],
    gradient_boost_scores: np.ndarray,
    markov_scores: np.ndarray,
    monte_carlo_support: np.ndarray,
) -> dict[str, str]:
    return {
        "frequency_rank": ", ".join(str(number) for number in numbers),
        "gradient_boost_mean": f"{component_scores['gradient_boost']:.3f}",
        "markov_score": f"{component_scores['markov']:.3f}",
        "monte_carlo_support": f"{component_scores['monte_carlo']:.3f}",
        "structural_balance": f"{component_scores['structural']:.3f}",
        "number_breakdown": ", ".join(
            f"{number}: gb={gradient_boost_scores[number - 1]:.3f}, mk={markov_scores[number - 1]:.3f}, mc={monte_carlo_support[number - 1]:.3f}"
            for number in numbers
        ),
    }


def score_candidate_pool(
    candidate_counts: Counter[tuple[int, ...]],
    score_maps: dict[str, pd.Series],
    gradient_boost_scores: pd.Series,
    markov_scores: pd.Series,
    monte_carlo_support: pd.Series,
    monte_carlo_hit_counts: Counter[tuple[int, ...]] | None = None,
) -> list[CandidateSetScore]:
    if not candidate_counts:
        return []

    frequency_values = score_maps[METHOD_FREQUENCY].to_numpy(dtype=float)
    recency_values = score_maps[METHOD_RECENCY].to_numpy(dtype=float)
    hot_cold_values = score_maps[METHOD_HOT_COLD].to_numpy(dtype=float)
    gap_values = score_maps[METHOD_GAP].to_numpy(dtype=float)
    markov_values = markov_scores.to_numpy(dtype=float)
    gradient_boost_values = gradient_boost_scores.to_numpy(dtype=float)
    monte_carlo_values = monte_carlo_support.to_numpy(dtype=float)
    scored_candidates: list[CandidateSetScore] = []
    for numbers, hits in candidate_counts.items():
        monte_carlo_hits = (monte_carlo_hit_counts or candidate_counts).get(numbers, hits)
        component_scores = {
            "frequency": score_candidate_set_from_values(numbers, frequency_values),
            "recency": score_candidate_set_from_values(numbers, recency_values),
            "hot_cold": score_candidate_set_from_values(numbers, hot_cold_values),
            "gap": score_candidate_set_from_values(numbers, gap_values),
            "markov": score_candidate_set_from_values(numbers, markov_values),
            "gradient_boost": score_candidate_set_from_values(numbers, gradient_boost_values),
            "monte_carlo": score_candidate_set_from_values(numbers, monte_carlo_values),
            "structural": score_structural_balance(numbers),
        }
        final_score = sum(ENSEMBLE_SCORE_WEIGHTS[key] * component_scores[key] for key in ENSEMBLE_SCORE_WEIGHTS)
        scored_candidates.append(
            CandidateSetScore(
                numbers=numbers,
                final_score=float(final_score),
                component_scores=component_scores,
                explanation=build_explanation_for_candidate(numbers, component_scores, gradient_boost_values, markov_values, monte_carlo_values),
                monte_carlo_hits=monte_carlo_hits,
            )
        )

    return sorted(scored_candidates, key=lambda candidate: (-candidate.final_score, candidate.numbers))


def rerank_for_diversity(
    candidates: list[CandidateSetScore],
    top_n: int = DIVERSIFIED_TOP_SET_COUNT,
    coverage_numbers: set[int] | None = None,
) -> list[CandidateSetScore]:
    diversified: list[CandidateSetScore] = []
    covered_numbers: set[int] = set()
    normalized_coverage_numbers = coverage_numbers or set()
    for candidate in candidates:
        if len(diversified) >= top_n:
            break
        overlap_penalty = 0.0
        if diversified:
            overlap_penalty = sum(len(set(candidate.numbers).intersection(selected.numbers)) / 6.0 for selected in diversified) / len(diversified)
        coverage_bonus = 0.0
        if normalized_coverage_numbers:
            new_coverage = len((set(candidate.numbers) & normalized_coverage_numbers) - covered_numbers)
            coverage_bonus = new_coverage / len(normalized_coverage_numbers)
        adjusted_score = candidate.final_score - (0.12 * overlap_penalty) + (0.08 * coverage_bonus)
        diversified_candidate = CandidateSetScore(
            numbers=candidate.numbers,
            final_score=adjusted_score,
            component_scores=candidate.component_scores,
            explanation=candidate.explanation,
            monte_carlo_hits=candidate.monte_carlo_hits,
            overlap_penalty=overlap_penalty,
        )

        if not diversified:
            diversified.append(diversified_candidate)
            covered_numbers.update(candidate.numbers)
            continue

        better_index = next(
            (
                index
                for index, selected in enumerate(diversified)
                if adjusted_score > selected.final_score
            ),
            None,
        )
        if better_index is None:
            diversified.append(diversified_candidate)
        else:
            diversified.insert(better_index, diversified_candidate)
            diversified = diversified[:top_n]
        covered_numbers.update(candidate.numbers)

    return diversified[:top_n]


def build_model_overlap_rows(recommendations: list[Recommendation]) -> list[ModelOverlapRow]:
    overlap_rows: list[ModelOverlapRow] = []
    for left_index, left_recommendation in enumerate(recommendations):
        for right_recommendation in recommendations[left_index + 1:]:
            shared_numbers = tuple(sorted(set(left_recommendation.numbers).intersection(right_recommendation.numbers)))
            overlap_rows.append(
                ModelOverlapRow(
                    model_a=left_recommendation.method_name,
                    model_b=right_recommendation.method_name,
                    overlap_count=len(shared_numbers),
                    shared_numbers=shared_numbers,
                )
            )
    return overlap_rows


def build_number_agreement_rows(recommendations: list[Recommendation]) -> list[NumberAgreementRow]:
    support_map: dict[int, list[str]] = {number: [] for number in range(1, 50)}
    for recommendation in recommendations:
        for number in recommendation.numbers:
            support_map[number].append(recommendation.method_name)

    rows = [
        NumberAgreementRow(number=number, support_count=len(models), models=tuple(models))
        for number, models in support_map.items()
        if models
    ]
    return sorted(rows, key=lambda row: (-row.support_count, row.number))


def build_allowed_numbers_by_bucket(
    band_constraints: BandConstraints | None,
    include_exclude_constraints: IncludeExcludeConstraints | None,
    custom_number_pool: CustomNumberPool | None = None,
) -> dict[tuple[int, int], tuple[int, ...]]:
    normalized_bands = normalize_band_constraints(band_constraints)
    normalized_include_exclude = normalize_include_exclude_constraints(include_exclude_constraints)
    normalized_custom_pool = normalize_custom_number_pool(custom_number_pool)
    base_pool = set(normalized_custom_pool) if normalized_custom_pool else set(range(1, 50))
    excluded = set(normalized_include_exclude.get("exclude", tuple()))
    included = set(normalized_include_exclude.get("include", tuple()))
    allowed_by_bucket: dict[tuple[int, int], tuple[int, ...]] = {}
    for range_start, range_end in NUMBER_RANGE_BUCKETS:
        bucket_base_numbers = {number for number in base_pool if range_start <= number <= range_end}
        bands = normalized_bands.get((range_start, range_end))
        if bands:
            band_numbers = set(apply_band_constraint(range_start, range_end, True, bands))
            bucket_numbers = bucket_base_numbers.intersection(band_numbers)
        else:
            bucket_numbers = bucket_base_numbers
        bucket_numbers.difference_update(excluded)
        if normalized_custom_pool:
            bucket_numbers.update(number for number in included if number in base_pool and range_start <= number <= range_end)
        else:
            bucket_numbers.update(number for number in included if range_start <= number <= range_end)
        allowed_by_bucket[(range_start, range_end)] = tuple(sorted(bucket_numbers))
    return allowed_by_bucket


def build_diagnostics_summary(
    diversified_sets: list[CandidateSetScore],
    candidate_numbers_before: int,
    candidate_numbers_after: int,
    candidate_space_size: int,
    candidate_pool_generated: int,
    unique_candidate_sets: int,
) -> DiagnosticsSummary:
    if diversified_sets:
        overlaps: list[float] = []
        for left_index, left_candidate in enumerate(diversified_sets):
            for right_candidate in diversified_sets[left_index + 1:]:
                overlaps.append(len(set(left_candidate.numbers).intersection(right_candidate.numbers)))
        average_overlap = float(np.mean(overlaps)) if overlaps else 0.0

        number_counts: Counter[int] = Counter()
        decade_distribution = {f"{range_start}-{range_end}": 0 for range_start, range_end in NUMBER_RANGE_BUCKETS}
        structural_average = float(np.mean([candidate.component_scores["structural"] for candidate in diversified_sets]))
        total_numbers = len(diversified_sets) * 6
        for candidate in diversified_sets:
            number_counts.update(candidate.numbers)
            for number in candidate.numbers:
                for range_start, range_end in NUMBER_RANGE_BUCKETS:
                    if range_start <= number <= range_end:
                        decade_distribution[f"{range_start}-{range_end}"] += 1
                        break
        entropy = 0.0
        for count in number_counts.values():
            probability = count / total_numbers
            entropy -= probability * math.log(probability, 2)
    else:
        average_overlap = 0.0
        entropy = 0.0
        structural_average = 0.0
        decade_distribution = {f"{range_start}-{range_end}": 0 for range_start, range_end in NUMBER_RANGE_BUCKETS}

    return DiagnosticsSummary(
        candidate_numbers_before=candidate_numbers_before,
        candidate_numbers_after=candidate_numbers_after,
        candidate_space_size=candidate_space_size,
        candidate_pool_generated=candidate_pool_generated,
        unique_candidate_sets=unique_candidate_sets,
        average_top_set_overlap=average_overlap,
        number_entropy=entropy,
        decade_distribution=decade_distribution,
        structural_average=structural_average,
    )


def top_numbers_from_scores(scores: Counter[int] | pd.Series, count: int = 6) -> tuple[int, ...]:
    if isinstance(scores, pd.Series):
        items = [(number, float(scores.loc[number])) for number in range(1, 50)]
    else:
        items = [(number, float(score)) for number, score in scores.items()]
    ranked = sorted(items, key=lambda item: (-item[1], item[0]))[:count]
    return tuple(sorted(number for number, _ in ranked))


def apply_band_constraint(
    range_start: int,
    range_end: int,
    bands_enabled: bool,
    bands: tuple[tuple[int, int], ...] | list[tuple[int, int]],
) -> list[int]:
    full_range = list(range(range_start, range_end + 1))

    if not bands_enabled:
        return full_range

    filtered_numbers: set[int] = set()
    for band_start, band_end in bands:
        filtered_numbers.update(range(int(band_start), int(band_end) + 1))

    return sorted(number for number in filtered_numbers if range_start <= number <= range_end)


def default_band_ranges(range_start: int, range_end: int) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    bucket_size = range_end - range_start + 1
    low_size = max(1, bucket_size // 3)
    remaining_after_low = bucket_size - low_size
    high_size = max(1, remaining_after_low // 2)
    mid_size = bucket_size - low_size - high_size

    low_end = range_start + low_size - 1
    mid_start = low_end + 1
    mid_end = mid_start + mid_size - 1
    high_start = mid_end + 1

    return (
        (range_start, low_end),
        (mid_start, mid_end),
        (high_start, range_end),
    )


def normalize_range_constraints(range_constraints: RangeConstraints | None) -> RangeConstraints:
    if not range_constraints:
        return {}

    normalized: RangeConstraints = {}
    total_requested = 0

    for range_start, range_end in NUMBER_RANGE_BUCKETS:
        requested_count = int(range_constraints.get((range_start, range_end), 0))
        if requested_count < 0:
            raise ValueError("Range constraint counts cannot be negative.")
        bucket_size = range_end - range_start + 1
        if requested_count > bucket_size:
            raise ValueError(f"Range {range_start}-{range_end} only contains {bucket_size} numbers.")
        normalized[(range_start, range_end)] = requested_count
        total_requested += requested_count

    if total_requested > 6:
        raise ValueError("Range constraint counts cannot exceed 6 numbers in total.")

    return normalized


def normalize_band_constraints(band_constraints: BandConstraints | None) -> BandConstraints:
    if not band_constraints:
        return {}

    normalized: BandConstraints = {}

    for range_start, range_end in NUMBER_RANGE_BUCKETS:
        raw_bands = band_constraints.get((range_start, range_end))
        if not raw_bands:
            continue

        normalized_bands: list[tuple[int, int]] = []
        for raw_start, raw_end in raw_bands:
            band_start = int(raw_start)
            band_end = int(raw_end)
            if band_start > band_end:
                raise ValueError(f"Band {band_start}-{band_end} is invalid for range {range_start}-{range_end}.")
            if band_start < range_start or band_end > range_end:
                raise ValueError(f"Band {band_start}-{band_end} must stay inside range {range_start}-{range_end}.")
            normalized_bands.append((band_start, band_end))

        allowed_numbers = apply_band_constraint(range_start, range_end, True, normalized_bands)
        if not allowed_numbers:
            raise ValueError(f"Band controls for range {range_start}-{range_end} leave no available numbers.")

        normalized[(range_start, range_end)] = tuple(normalized_bands)

    return normalized


def normalize_band_weights(
    band_constraints: BandConstraints | None,
    band_weights: BandWeights | None,
) -> BandWeights:
    normalized_constraints = normalize_band_constraints(band_constraints)
    if not normalized_constraints:
        return {}

    normalized: BandWeights = {}
    for range_bucket, bands in normalized_constraints.items():
        raw_weights = band_weights.get(range_bucket) if band_weights else None
        if raw_weights is None:
            normalized[range_bucket] = tuple(1.0 for _ in bands)
            continue

        if len(raw_weights) != len(bands):
            raise ValueError(f"Band weight count does not match the number of bands for range {range_bucket[0]}-{range_bucket[1]}.")

        normalized_weights = tuple(float(weight) for weight in raw_weights)
        if any(weight < 0 for weight in normalized_weights):
            raise ValueError(f"Band weights cannot be negative for range {range_bucket[0]}-{range_bucket[1]}.")
        if sum(normalized_weights) <= 0:
            raise ValueError(f"Band weights must add up to more than zero for range {range_bucket[0]}-{range_bucket[1]}.")
        normalized[range_bucket] = normalized_weights

    return normalized


def normalize_odd_even_constraints(odd_even_constraints: OddEvenConstraints | None) -> OddEvenConstraints:
    if not odd_even_constraints:
        return {}

    odd_count = int(odd_even_constraints.get("odd", 0))
    even_count = int(odd_even_constraints.get("even", 0))
    if odd_count < 0 or even_count < 0:
        raise ValueError("Odd/even constraint counts cannot be negative.")
    if odd_count > 6 or even_count > 6:
        raise ValueError("Odd/even constraint counts cannot exceed 6.")
    if odd_count + even_count > 6:
        raise ValueError("Odd and even constraint counts cannot exceed 6 numbers in total.")

    return {"odd": odd_count, "even": even_count}


def normalize_include_exclude_constraints(
    include_exclude_constraints: IncludeExcludeConstraints | None,
) -> IncludeExcludeConstraints:
    if not include_exclude_constraints:
        return {"include": tuple(), "exclude": tuple()}

    include_numbers = tuple(sorted({int(number) for number in include_exclude_constraints.get("include", ())}))
    exclude_numbers = tuple(sorted({int(number) for number in include_exclude_constraints.get("exclude", ())}))

    invalid_include = [number for number in include_numbers if number < 1 or number > 49]
    invalid_exclude = [number for number in exclude_numbers if number < 1 or number > 49]
    if invalid_include or invalid_exclude:
        raise ValueError("Include/exclude numbers must stay within 1-49.")

    overlapping = sorted(set(include_numbers).intersection(exclude_numbers))
    if overlapping:
        raise ValueError(f"Numbers cannot be both included and excluded: {', '.join(str(number) for number in overlapping)}.")

    if len(include_numbers) > 6:
        raise ValueError("Cannot force more than 6 included numbers.")

    return {"include": include_numbers, "exclude": exclude_numbers}


def normalize_custom_number_pool(custom_number_pool: CustomNumberPool | None) -> CustomNumberPool:
    if not custom_number_pool:
        return tuple()

    pool_numbers = tuple(sorted({int(number) for number in custom_number_pool}))
    invalid_numbers = [number for number in pool_numbers if number < 1 or number > 49]
    if invalid_numbers:
        raise ValueError("Custom number pool must stay within 1-49.")
    if len(pool_numbers) < 6:
        raise ValueError("Custom number pool must contain at least 6 unique numbers.")
    return pool_numbers


def normalize_constraints(
    range_constraints: RangeConstraints | None,
    odd_even_constraints: OddEvenConstraints | None,
) -> tuple[RangeConstraints, OddEvenConstraints]:
    return normalize_range_constraints(range_constraints), normalize_odd_even_constraints(odd_even_constraints)


def build_allowed_numbers(
    band_constraints: BandConstraints | None,
    include_exclude_constraints: IncludeExcludeConstraints | None = None,
    custom_number_pool: CustomNumberPool | None = None,
) -> set[int]:
    normalized_bands = normalize_band_constraints(band_constraints)
    normalized_include_exclude = normalize_include_exclude_constraints(include_exclude_constraints)
    normalized_custom_pool = normalize_custom_number_pool(custom_number_pool)
    base_pool = set(normalized_custom_pool) if normalized_custom_pool else set(range(1, 50))
    allowed_numbers: set[int] = set()

    for range_start, range_end in NUMBER_RANGE_BUCKETS:
        bucket_base_numbers = {number for number in base_pool if range_start <= number <= range_end}
        bands = normalized_bands.get((range_start, range_end))
        if bands:
            band_numbers = set(apply_band_constraint(range_start, range_end, True, bands))
            allowed_numbers.update(bucket_base_numbers.intersection(band_numbers))
        else:
            allowed_numbers.update(bucket_base_numbers)

    allowed_numbers.difference_update(normalized_include_exclude["exclude"])
    if normalized_custom_pool:
        pool_numbers = set(normalized_custom_pool)
        allowed_numbers.update(number for number in normalized_include_exclude["include"] if number in pool_numbers)
    else:
        allowed_numbers.update(normalized_include_exclude["include"])

    return allowed_numbers


def build_band_weight_vector(
    band_constraints: BandConstraints | None,
    band_weights: BandWeights | None,
) -> np.ndarray:
    normalized_constraints = normalize_band_constraints(band_constraints)
    normalized_weights = normalize_band_weights(normalized_constraints, band_weights)
    weight_vector = np.ones(49, dtype=float)

    for range_bucket, bands in normalized_constraints.items():
        weights = normalized_weights.get(range_bucket, tuple(1.0 for _ in bands))
        for number in apply_band_constraint(range_bucket[0], range_bucket[1], True, bands):
            number_weight = 0.0
            for band, band_weight in zip(bands, weights, strict=False):
                if band[0] <= number <= band[1]:
                    number_weight = max(number_weight, band_weight)
            weight_vector[number - 1] = number_weight

    return weight_vector


def validate_allowed_numbers(
    allowed_numbers: set[int],
    range_constraints: RangeConstraints,
    odd_even_constraints: OddEvenConstraints,
    include_exclude_constraints: IncludeExcludeConstraints,
    count: int,
) -> None:
    if len(allowed_numbers) < count:
        raise ValueError(f"Band controls leave only {len(allowed_numbers)} candidate numbers, fewer than the required {count}.")

    included_numbers = include_exclude_constraints.get("include", tuple())
    if len(included_numbers) > count:
        raise ValueError("Included numbers exceed the 6-number draw size.")
    missing_included = [number for number in included_numbers if number not in allowed_numbers]
    if missing_included:
        raise ValueError(f"Included numbers are not available after constraints: {', '.join(str(number) for number in missing_included)}.")

    for range_start, range_end in NUMBER_RANGE_BUCKETS:
        required_count = range_constraints.get((range_start, range_end), 0)
        available_count = sum(range_start <= number <= range_end for number in allowed_numbers)
        if required_count > available_count:
            raise ValueError(
                f"Band controls in range {range_start}-{range_end} leave only {available_count} available numbers, below the requested {required_count}."
            )

    odd_available = sum(number % 2 == 1 for number in allowed_numbers)
    even_available = len(allowed_numbers) - odd_available
    odd_required = odd_even_constraints.get("odd", 0)
    even_required = odd_even_constraints.get("even", 0)
    if odd_required > odd_available:
        raise ValueError(f"Band controls leave only {odd_available} odd numbers, below the requested {odd_required}.")
    if even_required > even_available:
        raise ValueError(f"Band controls leave only {even_available} even numbers, below the requested {even_required}.")


def matches_constraints(
    numbers: tuple[int, ...],
    range_constraints: RangeConstraints | None,
    odd_even_constraints: OddEvenConstraints | None = None,
    band_constraints: BandConstraints | None = None,
    include_exclude_constraints: IncludeExcludeConstraints | None = None,
) -> bool:
    normalized_ranges, normalized_odd_even = normalize_constraints(range_constraints, odd_even_constraints)
    normalized_include_exclude = normalize_include_exclude_constraints(include_exclude_constraints)
    allowed_numbers = build_allowed_numbers(band_constraints, normalized_include_exclude)
    if any(number not in allowed_numbers for number in numbers):
        return False
    included_numbers = set(normalized_include_exclude.get("include", tuple()))
    if not included_numbers.issubset(numbers):
        return False

    for range_start, range_end in NUMBER_RANGE_BUCKETS:
        required_count = normalized_ranges.get((range_start, range_end), 0)
        actual_count = sum(range_start <= number <= range_end for number in numbers)
        if actual_count < required_count:
            return False

    odd_count = sum(number % 2 == 1 for number in numbers)
    even_count = len(numbers) - odd_count
    if odd_count < normalized_odd_even.get("odd", 0):
        return False
    if even_count < normalized_odd_even.get("even", 0):
        return False

    return True


def build_bucket_index_array() -> np.ndarray:
    bucket_indexes = np.zeros(49, dtype=int)
    for bucket_index, (range_start, range_end) in enumerate(NUMBER_RANGE_BUCKETS):
        bucket_indexes[range_start - 1:range_end] = bucket_index
    return bucket_indexes


def update_cooccurrence_matrix(cooccurrence_matrix: np.ndarray, row_numbers: np.ndarray) -> None:
    for left_number, right_number in combinations(row_numbers.tolist(), 2):
        cooccurrence_matrix[left_number, right_number] += 1.0
        cooccurrence_matrix[right_number, left_number] += 1.0


def expand_bucket_values(bucket_values: np.ndarray, bucket_indexes: np.ndarray) -> np.ndarray:
    return bucket_values[bucket_indexes]


def build_gradient_boosting_feature_block(
    history_counts: np.ndarray,
    weighted_history: np.ndarray,
    recent_window_counts: dict[int, np.ndarray],
    gap_scores: np.ndarray,
    previous_draw: np.ndarray,
    last_three_draws: np.ndarray,
    transition_scores: np.ndarray,
    pair_scores: np.ndarray,
    bucket_indexes: np.ndarray,
    history_draws: int,
) -> np.ndarray:
    low_band_flags, mid_band_flags, high_band_flags = build_band_membership_arrays()
    history_rate = history_counts / max(history_draws * 6, 1)
    weighted_rate = weighted_history / max(float(weighted_history.max()), 1.0)
    recent_3_rate = recent_window_counts[3] / min(3, history_draws)
    recent_5_rate = recent_window_counts[5] / min(5, history_draws)
    recent_10_rate = recent_window_counts[10] / min(10, history_draws)
    recent_20_rate = recent_window_counts[20] / min(20, history_draws)
    recent_40_rate = recent_window_counts[40] / min(40, history_draws)
    momentum_5_20 = recent_5_rate - recent_20_rate
    momentum_10_history = recent_10_rate - history_rate
    gap_rate = gap_scores / max(history_draws, 1)
    hot_threshold = np.quantile(history_rate, 0.75)
    cold_threshold = np.quantile(gap_rate, 0.75)
    hot_indicator = (history_rate >= hot_threshold).astype(float)
    cold_indicator = (gap_rate >= cold_threshold).astype(float)
    neighbor_recent = np.zeros(49, dtype=float)
    previous_indexes = np.flatnonzero(previous_draw)
    for index in previous_indexes:
        if index - 1 >= 0:
            neighbor_recent[index - 1] = 1.0
        if index + 1 < 49:
            neighbor_recent[index + 1] = 1.0

    bucket_history = np.zeros(len(NUMBER_RANGE_BUCKETS), dtype=float)
    bucket_recent_10 = np.zeros(len(NUMBER_RANGE_BUCKETS), dtype=float)
    bucket_recent_20 = np.zeros(len(NUMBER_RANGE_BUCKETS), dtype=float)
    for bucket_index, (range_start, range_end) in enumerate(NUMBER_RANGE_BUCKETS):
        bucket_slice = slice(range_start - 1, range_end)
        bucket_history[bucket_index] = history_counts[bucket_slice].sum() / max(history_draws * 6, 1)
        bucket_recent_10[bucket_index] = recent_window_counts[10][bucket_slice].sum() / max(min(10, history_draws) * 6, 1)
        bucket_recent_20[bucket_index] = recent_window_counts[20][bucket_slice].sum() / max(min(20, history_draws) * 6, 1)

    return np.column_stack(
        [
            np.arange(1, 50, dtype=float) / 49.0,
            history_rate,
            weighted_rate,
            recent_3_rate,
            recent_5_rate,
            recent_10_rate,
            recent_20_rate,
            recent_40_rate,
            momentum_5_20,
            momentum_10_history,
            gap_rate,
            previous_draw,
            last_three_draws / max(min(3, history_draws), 1),
            transition_scores,
            pair_scores,
            expand_bucket_values(bucket_history, bucket_indexes),
            expand_bucket_values(bucket_recent_10, bucket_indexes),
            expand_bucket_values(bucket_recent_20, bucket_indexes),
            low_band_flags,
            mid_band_flags,
            high_band_flags,
            hot_indicator,
            cold_indicator,
            neighbor_recent,
        ]
    )


def select_numbers_with_constraints(
    scores: Counter[int] | pd.Series,
    range_constraints: RangeConstraints | None,
    odd_even_constraints: OddEvenConstraints | None = None,
    band_constraints: BandConstraints | None = None,
    include_exclude_constraints: IncludeExcludeConstraints | None = None,
    custom_number_pool: CustomNumberPool | None = None,
    count: int = 6,
) -> tuple[int, ...]:
    normalized_ranges, normalized_odd_even = normalize_constraints(range_constraints, odd_even_constraints)
    normalized_include_exclude = normalize_include_exclude_constraints(include_exclude_constraints)
    allowed_numbers = build_allowed_numbers(band_constraints, normalized_include_exclude, custom_number_pool)
    validate_allowed_numbers(allowed_numbers, normalized_ranges, normalized_odd_even, normalized_include_exclude, count)
    if isinstance(scores, pd.Series):
        score_items = {number: float(scores.loc[number]) for number in sorted(allowed_numbers)}
    else:
        score_items = {number: float(scores.get(number, 0.0)) for number in sorted(allowed_numbers)}

    preselected_numbers = tuple(sorted(normalized_include_exclude.get("include", tuple())))
    remaining_numbers = [number for number in sorted(score_items) if number not in preselected_numbers]

    range_requirements = tuple(normalized_ranges.get(range_bucket, 0) for range_bucket in NUMBER_RANGE_BUCKETS)
    odd_requirement = normalized_odd_even.get("odd", 0)
    even_requirement = normalized_odd_even.get("even", 0)
    if sum(range_requirements) > count:
        raise ValueError("Range constraint counts cannot exceed 6 numbers in total.")
    if odd_requirement + even_requirement > count:
        raise ValueError("Odd and even constraint counts cannot exceed 6 numbers in total.")

    ranked_numbers = sorted(remaining_numbers, key=lambda number: (-score_items[number], number))
    number_metadata = []
    for number in ranked_numbers:
        range_index = next(
            index
            for index, (range_start, range_end) in enumerate(NUMBER_RANGE_BUCKETS)
            if range_start <= number <= range_end
        )
        parity_index = 0 if number % 2 == 1 else 1
        number_metadata.append((number, range_index, parity_index))

    initial_range_counts = [0] * len(NUMBER_RANGE_BUCKETS)
    initial_odd_count = 0
    initial_even_count = 0
    initial_score = 0.0
    for number in preselected_numbers:
        range_index = next(
            index
            for index, (range_start, range_end) in enumerate(NUMBER_RANGE_BUCKETS)
            if range_start <= number <= range_end
        )
        initial_range_counts[range_index] += 1
        if number % 2 == 1:
            initial_odd_count += 1
        else:
            initial_even_count += 1
        initial_score += score_items[number]

    initial_state = (tuple(initial_range_counts), initial_odd_count, initial_even_count, len(preselected_numbers))
    states: dict[tuple[tuple[int, ...], int, int, int], tuple[float, tuple[int, ...]]] = {
        initial_state: (initial_score, preselected_numbers),
    }

    for number, range_index, parity_index in number_metadata:
        next_states = dict(states)
        for state, (current_score, selected_numbers) in states.items():
            range_counts, odd_count, even_count, selected_count = state
            if selected_count >= count:
                continue

            updated_range_counts = list(range_counts)
            updated_range_counts[range_index] += 1
            next_odd_count = odd_count + (1 if parity_index == 0 else 0)
            next_even_count = even_count + (1 if parity_index == 1 else 0)
            next_selected_count = selected_count + 1
            next_state = (
                tuple(updated_range_counts),
                next_odd_count,
                next_even_count,
                next_selected_count,
            )
            next_score = current_score + score_items[number]
            next_selection = tuple(sorted((*selected_numbers, number)))
            existing = next_states.get(next_state)
            if existing is None or next_score > existing[0] or (
                np.isclose(next_score, existing[0]) and next_selection < existing[1]
            ):
                next_states[next_state] = (next_score, next_selection)
        states = next_states

    valid_candidates = [
        (score, selected_numbers)
        for (range_counts, odd_count, even_count, selected_count), (score, selected_numbers) in states.items()
        if selected_count == count
        and all(actual >= required for actual, required in zip(range_counts, range_requirements, strict=False))
        and odd_count >= odd_requirement
        and even_count >= even_requirement
    ]
    if not valid_candidates:
        raise ValueError("Unable to satisfy the selected range, band, and odd/even constraints.")

    valid_candidates.sort(key=lambda item: (-item[0], item[1]))
    return valid_candidates[0][1]


def score_combination(
    combination: tuple[int, ...],
    probabilities: np.ndarray,
    pair_scores: dict[tuple[int, int], float],
    pair_weight: float,
) -> float:
    index_positions = np.array(combination) - 1
    probability_score = float(np.log(probabilities[index_positions]).sum())

    pair_values = [pair_scores.get(pair, 0.0) for pair in combinations(combination, 2)]
    if pair_values:
        max_pair_score = max(pair_scores.values(), default=1.0)
        normalized_pair_score = sum(pair_values) / (len(pair_values) * max_pair_score)
    else:
        normalized_pair_score = 0.0

    return probability_score + (pair_weight * normalized_pair_score)


def recommend_frequency(
    draws: pd.DataFrame,
    range_constraints: RangeConstraints | None = None,
    odd_even_constraints: OddEvenConstraints | None = None,
    band_constraints: BandConstraints | None = None,
    include_exclude_constraints: IncludeExcludeConstraints | None = None,
) -> Recommendation:
    frequency_scores = build_frequency_score_map(draws)
    return Recommendation(
        METHOD_FREQUENCY,
        select_numbers_with_constraints(
            frequency_scores,
            range_constraints,
            odd_even_constraints,
            band_constraints,
            include_exclude_constraints,
        ),
        float(frequency_scores.mean()),
    )


def recommend_recency_weighted(
    draws: pd.DataFrame,
    recency_decay: float,
    range_constraints: RangeConstraints | None = None,
    odd_even_constraints: OddEvenConstraints | None = None,
    band_constraints: BandConstraints | None = None,
    include_exclude_constraints: IncludeExcludeConstraints | None = None,
) -> Recommendation:
    weighted_scores = build_recency_score_map(draws, recency_decay)
    return Recommendation(
        METHOD_RECENCY,
        select_numbers_with_constraints(
            weighted_scores,
            range_constraints,
            odd_even_constraints,
            band_constraints,
            include_exclude_constraints,
        ),
        float(weighted_scores.mean()),
    )


def recommend_hot_cold_blend(
    draws: pd.DataFrame,
    recency_decay: float,
    range_constraints: RangeConstraints | None = None,
    odd_even_constraints: OddEvenConstraints | None = None,
    band_constraints: BandConstraints | None = None,
    include_exclude_constraints: IncludeExcludeConstraints | None = None,
) -> Recommendation:
    combined_scores = build_hot_cold_score_map(draws, recency_decay)

    return Recommendation(
        METHOD_HOT_COLD,
        select_numbers_with_constraints(
            combined_scores,
            range_constraints,
            odd_even_constraints,
            band_constraints,
            include_exclude_constraints,
        ),
        float(combined_scores.mean()),
    )


def recommend_gap_analysis(
    draws: pd.DataFrame,
    range_constraints: RangeConstraints | None = None,
    odd_even_constraints: OddEvenConstraints | None = None,
    band_constraints: BandConstraints | None = None,
    include_exclude_constraints: IncludeExcludeConstraints | None = None,
) -> Recommendation:
    gap_scores = build_gap_score_map(draws)
    return Recommendation(
        METHOD_GAP,
        select_numbers_with_constraints(
            gap_scores,
            range_constraints,
            odd_even_constraints,
            band_constraints,
            include_exclude_constraints,
        ),
        float(gap_scores.mean()),
    )


def build_markov_transition_scores(draws: pd.DataFrame) -> pd.Series:
    if len(draws) < 2:
        historical_counts = build_historical_counts(draws)
        return pd.Series(
            {number: float(historical_counts.get(number, 0)) for number in range(1, 50)},
            dtype=float,
        )

    transitions = np.ones((49, 49), dtype=float)
    historical_counts = build_historical_counts(draws)
    latest_draw = tuple(int(number) for number in draws.iloc[-1][NUMBER_COLUMNS].tolist())

    for previous_draw, next_draw in zip(iter_number_rows(draws.iloc[:-1]), iter_number_rows(draws.iloc[1:]), strict=False):
        for previous_number in previous_draw:
            previous_index = previous_number - 1
            for next_number in next_draw:
                transitions[previous_index, next_number - 1] += 1.0

    row_sums = transitions.sum(axis=1, keepdims=True)
    probabilities = transitions / row_sums
    transition_scores = probabilities[np.array(latest_draw) - 1].mean(axis=0)

    historical_total = max(sum(historical_counts.values()), 1)
    historical_prior = np.array(
        [historical_counts.get(number, 0) / historical_total for number in range(1, 50)],
        dtype=float,
    )
    blended_scores = (0.7 * transition_scores) + (0.3 * historical_prior)
    return pd.Series(blended_scores, index=np.arange(1, 50), dtype=float)


def recommend_markov(
    draws: pd.DataFrame,
    range_constraints: RangeConstraints | None = None,
    odd_even_constraints: OddEvenConstraints | None = None,
    band_constraints: BandConstraints | None = None,
    include_exclude_constraints: IncludeExcludeConstraints | None = None,
) -> Recommendation:
    markov_scores = build_markov_transition_score_map(draws)
    return Recommendation(
        METHOD_MARKOV,
        select_numbers_with_constraints(
            markov_scores,
            range_constraints,
            odd_even_constraints,
            band_constraints,
            include_exclude_constraints,
        ),
        float(markov_scores.mean()),
    )


def windowed_counts(prefix_counts: np.ndarray, end_index: int, window_size: int) -> np.ndarray:
    counts = prefix_counts[end_index].astype(float).copy()
    start_index = end_index - window_size
    if start_index >= 0:
        counts -= prefix_counts[start_index]
    return counts


def build_gradient_boosting_datasets(
    draws: pd.DataFrame,
    recency_decay: float,
    min_history: int = GRADIENT_BOOSTING_MIN_HISTORY,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    draw_count = len(draws)
    if draw_count < max(2, min_history + 1):
        raise ValueError("Not enough draws for gradient boosting analysis.")

    draw_matrix = np.zeros((draw_count, 49), dtype=np.int8)
    for draw_index, row in enumerate(iter_number_rows(draws)):
        draw_matrix[draw_index, np.array(row) - 1] = 1

    prefix_counts = draw_matrix.cumsum(axis=0)
    transition_matrix = np.ones((49, 49), dtype=float)
    cooccurrence_matrix = np.ones((49, 49), dtype=float)
    last_seen = np.full(49, -1, dtype=int)
    bucket_indexes = build_bucket_index_array()
    weighted_history = np.zeros(49, dtype=float)
    feature_blocks: list[np.ndarray] = []
    labels: list[np.ndarray] = []

    for draw_index in range(1, draw_count):
        previous_index = draw_index - 1
        previous_draw = draw_matrix[previous_index].astype(float)
        previous_numbers = np.flatnonzero(previous_draw)
        last_seen[previous_numbers] = previous_index
        weighted_history = (weighted_history * recency_decay) + previous_draw
        update_cooccurrence_matrix(cooccurrence_matrix, previous_numbers)

        history_counts = prefix_counts[previous_index].astype(float)
        recent_window_counts = {
            window_size: windowed_counts(prefix_counts, previous_index, window_size)
            for window_size in GRADIENT_BOOSTING_RECENT_WINDOWS
        }
        transition_scores = transition_matrix[previous_numbers].mean(axis=0)
        pair_scores = cooccurrence_matrix[previous_numbers].mean(axis=0)
        history_draws = previous_index + 1
        gap_scores = np.where(last_seen >= 0, previous_index - last_seen, history_draws).astype(float)
        last_three_draws = draw_matrix[max(0, previous_index - 2):previous_index + 1].sum(axis=0).astype(float)

        feature_block = build_gradient_boosting_feature_block(
            history_counts=history_counts,
            weighted_history=weighted_history,
            recent_window_counts=recent_window_counts,
            gap_scores=gap_scores,
            previous_draw=previous_draw,
            last_three_draws=last_three_draws,
            transition_scores=transition_scores,
            pair_scores=pair_scores,
            bucket_indexes=bucket_indexes,
            history_draws=history_draws,
        )

        if draw_index >= min_history:
            feature_blocks.append(feature_block)
            labels.append(draw_matrix[draw_index].astype(int))

        current_numbers = np.flatnonzero(draw_matrix[draw_index])
        for previous_number in previous_numbers:
            transition_matrix[previous_number, current_numbers] += 1.0

    latest_index = draw_count - 1
    latest_draw = draw_matrix[latest_index].astype(float)
    latest_numbers = np.flatnonzero(latest_draw)
    last_seen[latest_numbers] = latest_index
    weighted_history = (weighted_history * recency_decay) + latest_draw
    update_cooccurrence_matrix(cooccurrence_matrix, latest_numbers)
    history_counts = prefix_counts[latest_index].astype(float)
    recent_window_counts = {
        window_size: windowed_counts(prefix_counts, latest_index, window_size)
        for window_size in GRADIENT_BOOSTING_RECENT_WINDOWS
    }
    transition_scores = transition_matrix[latest_numbers].mean(axis=0)
    pair_scores = cooccurrence_matrix[latest_numbers].mean(axis=0)
    history_draws = latest_index + 1
    gap_scores = np.where(last_seen >= 0, latest_index - last_seen, history_draws).astype(float)
    last_three_draws = draw_matrix[max(0, latest_index - 2):latest_index + 1].sum(axis=0).astype(float)

    prediction_features = build_gradient_boosting_feature_block(
        history_counts=history_counts,
        weighted_history=weighted_history,
        recent_window_counts=recent_window_counts,
        gap_scores=gap_scores,
        previous_draw=latest_draw,
        last_three_draws=last_three_draws,
        transition_scores=transition_scores,
        pair_scores=pair_scores,
        bucket_indexes=bucket_indexes,
        history_draws=history_draws,
    )

    return np.vstack(feature_blocks), np.concatenate(labels), prediction_features


def recommend_gradient_boosting(
    draws: pd.DataFrame,
    recency_decay: float,
    range_constraints: RangeConstraints | None = None,
    odd_even_constraints: OddEvenConstraints | None = None,
    band_constraints: BandConstraints | None = None,
    include_exclude_constraints: IncludeExcludeConstraints | None = None,
) -> Recommendation:
    blended_scores = build_gradient_boosting_probability_map(draws, recency_decay)
    return Recommendation(
        METHOD_GRADIENT_BOOSTING,
        select_numbers_with_constraints(
            blended_scores,
            range_constraints,
            odd_even_constraints,
            band_constraints,
            include_exclude_constraints,
        ),
        float(blended_scores.mean()),
    )


def run_monte_carlo(
    draws: pd.DataFrame,
    simulations: int,
    recency_decay: float,
    pair_weight: float,
    seed: int,
    top_count: int,
    range_constraints: RangeConstraints | None = None,
    odd_even_constraints: OddEvenConstraints | None = None,
    band_constraints: BandConstraints | None = None,
    band_weights: BandWeights | None = None,
    include_exclude_constraints: IncludeExcludeConstraints | None = None,
    custom_number_pool: CustomNumberPool | None = None,
    candidate_pool_target: int | None = None,
    precomputed_candidate_counts: Counter[tuple[int, ...]] | None = None,
    precomputed_monte_carlo_support: pd.Series | None = None,
) -> MonteCarloResult:
    if simulations <= 0:
        raise ValueError("--simulations must be a positive integer.")
    if top_count <= 0:
        raise ValueError("--top must be a positive integer.")

    probabilities, historical_counts, row_weights = build_number_probabilities(draws, recency_decay)
    pair_scores = build_pair_scores(draws, row_weights)
    if precomputed_candidate_counts is None or precomputed_monte_carlo_support is None:
        candidate_counts, monte_carlo_support, _ = generate_candidate_pool(
            draws=draws,
            simulations=simulations,
            recency_decay=recency_decay,
            seed=seed,
            range_constraints=range_constraints,
            odd_even_constraints=odd_even_constraints,
            band_constraints=band_constraints,
            band_weights=band_weights,
            include_exclude_constraints=include_exclude_constraints,
            custom_number_pool=custom_number_pool,
            target_candidate_count=candidate_pool_target,
        )
    else:
        candidate_counts = Counter(precomputed_candidate_counts)
        monte_carlo_support = precomputed_monte_carlo_support.copy()

    if candidate_counts:
        best_combination, best_hits = max(candidate_counts.items(), key=lambda item: (item[1], item[0]))
    else:
        fallback_scores = normalize_score_series(pd.Series(probabilities, index=np.arange(1, 50), dtype=float))
        best_combination = select_numbers_with_constraints(
            fallback_scores,
            range_constraints,
            odd_even_constraints,
            band_constraints,
            include_exclude_constraints,
            custom_number_pool,
        )
        candidate_counts[best_combination] = 1
        best_hits = 1

    simulated_number_counts: Counter[int] = Counter()
    for combination, hits in candidate_counts.items():
        for number in combination:
            simulated_number_counts[number] += hits

    best_score = score_combination(best_combination, probabilities, pair_scores, pair_weight) + float(monte_carlo_support.loc[list(best_combination)].mean())

    return MonteCarloResult(
        recommended_numbers=best_combination,
        recommendation_score=best_score,
        simulated_number_counts=simulated_number_counts,
        top_combinations=candidate_counts.most_common(top_count),
        historical_counts=historical_counts,
        draw_count=len(draws),
    )


def count_hits(prediction: tuple[int, ...], actual: tuple[int, ...]) -> int:
    return len(set(prediction).intersection(actual))


def calculate_estimated_prize(hits: int) -> float:
    return EST_PRIZES.get(hits, 0.0)


def summarize_hits(method_name: str, hits: list[int]) -> BacktestSummary:
    distribution = Counter(hits)
    draws_evaluated = len(hits)
    average_hits = float(sum(hits) / draws_evaluated) if draws_evaluated else 0.0
    best_hits = max(hits, default=0)
    total_winnings = float(sum(calculate_estimated_prize(hit_count) for hit_count in hits))
    total_investment = float(draws_evaluated * BET_COST)
    estimated_roi = ((total_winnings - total_investment) / total_investment * 100.0) if total_investment else 0.0
    return BacktestSummary(
        method_name=method_name,
        draws_evaluated=draws_evaluated,
        average_hits=average_hits,
        best_hits=best_hits,
        hit_distribution={hit_count: distribution.get(hit_count, 0) for hit_count in range(7)},
        total_winnings=total_winnings,
        total_investment=total_investment,
        estimated_roi=estimated_roi,
    )


def backtest_methods(
    draws: pd.DataFrame,
    backtest_draws: int,
    backtest_simulations: int,
    recency_decay: float,
    pair_weight: float,
    seed: int,
    range_constraints: RangeConstraints | None = None,
    odd_even_constraints: OddEvenConstraints | None = None,
    band_constraints: BandConstraints | None = None,
    band_weights: BandWeights | None = None,
    include_exclude_constraints: IncludeExcludeConstraints | None = None,
    custom_number_pool: CustomNumberPool | None = None,
    candidate_pool_target: int | None = None,
) -> list[BacktestSummary]:
    if backtest_draws <= 0:
        raise ValueError("--backtest-draws must be a positive integer.")
    if backtest_simulations <= 0:
        raise ValueError("--backtest-simulations must be a positive integer.")
    if len(draws) < 2:
        raise ValueError("At least two draws are required for backtesting.")

    evaluation_start = max(1, len(draws) - backtest_draws)
    effective_candidate_pool_target = resolve_backtest_candidate_pool_target(
        backtest_simulations,
        candidate_pool_target,
    )
    method_hits: dict[str, list[int]] = {
        METHOD_FREQUENCY: [],
        METHOD_RECENCY: [],
        METHOD_HOT_COLD: [],
        METHOD_GAP: [],
        METHOD_MARKOV: [],
        METHOD_GRADIENT_BOOSTING: [],
        METHOD_MONTE_CARLO: [],
    }

    for draw_index in range(evaluation_start, len(draws)):
        training_draws = draws.iloc[:draw_index]
        actual_draw = tuple(sorted(int(number) for number in draws.iloc[draw_index][NUMBER_COLUMNS].tolist()))

        recommendations = build_recommendations(
            training_draws,
            recency_decay,
            range_constraints,
            odd_even_constraints,
            band_constraints,
            include_exclude_constraints,
            custom_number_pool,
        )
        monte_carlo_recommendation = run_monte_carlo(
            draws=training_draws,
            simulations=backtest_simulations,
            recency_decay=recency_decay,
            pair_weight=pair_weight,
            seed=seed + draw_index,
            top_count=1,
            range_constraints=range_constraints,
            odd_even_constraints=odd_even_constraints,
            band_constraints=band_constraints,
            band_weights=band_weights,
            include_exclude_constraints=include_exclude_constraints,
            custom_number_pool=custom_number_pool,
            candidate_pool_target=effective_candidate_pool_target,
        )

        for recommendation in recommendations:
            method_hits[recommendation.method_name].append(count_hits(recommendation.numbers, actual_draw))
        method_hits[METHOD_MONTE_CARLO].append(count_hits(monte_carlo_recommendation.recommended_numbers, actual_draw))

    summaries = [summarize_hits(method_name, hits) for method_name, hits in method_hits.items()]
    return sorted(summaries, key=lambda summary: (-summary.average_hits, -summary.best_hits, summary.method_name))


def build_recommendations(
    draws: pd.DataFrame,
    recency_decay: float,
    range_constraints: RangeConstraints | None = None,
    odd_even_constraints: OddEvenConstraints | None = None,
    band_constraints: BandConstraints | None = None,
    include_exclude_constraints: IncludeExcludeConstraints | None = None,
    custom_number_pool: CustomNumberPool | None = None,
) -> list[Recommendation]:
    score_maps = build_model_score_maps(draws, recency_decay)
    gradient_boost_scores = build_gradient_boosting_probability_map(draws, recency_decay)
    recommendations = build_model_recommendations(
        score_maps,
        range_constraints,
        odd_even_constraints,
        band_constraints,
        include_exclude_constraints,
        custom_number_pool,
    )
    recommendations.append(
        Recommendation(
            METHOD_GRADIENT_BOOSTING,
            select_numbers_with_constraints(
                gradient_boost_scores,
                range_constraints,
                odd_even_constraints,
                band_constraints,
                include_exclude_constraints,
                custom_number_pool,
            ),
            float(gradient_boost_scores.mean()),
        )
    )
    return recommendations


def run_analysis(
    draws: pd.DataFrame,
    simulations: int,
    recency_decay: float,
    pair_weight: float,
    seed: int,
    top_count: int,
    backtest_draws: int,
    backtest_simulations: int,
    skip_backtest: bool,
    range_constraints: RangeConstraints | None = None,
    odd_even_constraints: OddEvenConstraints | None = None,
    band_constraints: BandConstraints | None = None,
    band_weights: BandWeights | None = None,
    include_exclude_constraints: IncludeExcludeConstraints | None = None,
    custom_number_pool: CustomNumberPool | None = None,
    candidate_pool_target: int | None = None,
) -> AnalysisResult:
    normalized_range_constraints, normalized_odd_even_constraints = normalize_constraints(
        range_constraints,
        odd_even_constraints,
    )
    normalized_band_constraints = normalize_band_constraints(band_constraints)
    normalized_band_weights = normalize_band_weights(normalized_band_constraints, band_weights)
    normalized_include_exclude_constraints = normalize_include_exclude_constraints(include_exclude_constraints)
    normalized_custom_number_pool = normalize_custom_number_pool(custom_number_pool)

    allowed_numbers_by_bucket = build_allowed_numbers_by_bucket(
        normalized_band_constraints,
        normalized_include_exclude_constraints,
        normalized_custom_number_pool,
    )
    candidate_numbers_before = len(normalized_custom_number_pool) if normalized_custom_number_pool else 49
    candidate_numbers_after = sum(len(numbers) for numbers in allowed_numbers_by_bucket.values())
    all_allowed_numbers = build_allowed_numbers(
        normalized_band_constraints,
        normalized_include_exclude_constraints,
        normalized_custom_number_pool,
    )
    validate_allowed_numbers(
        all_allowed_numbers,
        normalized_range_constraints,
        normalized_odd_even_constraints,
        normalized_include_exclude_constraints,
        6,
    )
    candidate_space_size = count_valid_candidate_sets(
        all_allowed_numbers,
        normalized_range_constraints,
        normalized_odd_even_constraints,
        normalized_include_exclude_constraints,
    )
    candidate_space_warning = None
    if candidate_space_size < 100:
        candidate_space_warning = f"Only {candidate_space_size} valid sets remain after constraints."

    score_maps = build_model_score_maps(draws, recency_decay)
    gradient_boost_scores = build_gradient_boosting_probability_map(draws, recency_decay)
    markov_scores = score_maps[METHOD_MARKOV]
    recommendations = build_model_recommendations(
        score_maps,
        normalized_range_constraints,
        normalized_odd_even_constraints,
        normalized_band_constraints,
        normalized_include_exclude_constraints,
        normalized_custom_number_pool,
    )
    recommendations.append(
        Recommendation(
            METHOD_GRADIENT_BOOSTING,
            select_numbers_with_constraints(
                gradient_boost_scores,
                normalized_range_constraints,
                normalized_odd_even_constraints,
                normalized_band_constraints,
                normalized_include_exclude_constraints,
                normalized_custom_number_pool,
            ),
            float(gradient_boost_scores.mean()),
        )
    )

    candidate_counts, monte_carlo_support, candidate_generation_attempts = generate_candidate_pool(
        draws=draws,
        simulations=simulations,
        recency_decay=recency_decay,
        seed=seed,
        range_constraints=normalized_range_constraints,
        odd_even_constraints=normalized_odd_even_constraints,
        band_constraints=normalized_band_constraints,
        band_weights=normalized_band_weights,
        include_exclude_constraints=normalized_include_exclude_constraints,
        custom_number_pool=normalized_custom_number_pool,
        target_candidate_count=candidate_pool_target,
    )

    if normalized_custom_number_pool:
        scoring_candidate_counts = generate_all_candidate_sets(
            normalized_range_constraints,
            normalized_odd_even_constraints,
            normalized_band_constraints,
            normalized_include_exclude_constraints,
            normalized_custom_number_pool,
        )
    else:
        scoring_candidate_counts = candidate_counts

    scored_candidates = score_candidate_pool(
        scoring_candidate_counts,
        score_maps,
        gradient_boost_scores,
        markov_scores,
        monte_carlo_support,
        monte_carlo_hit_counts=candidate_counts,
    )
    diversified_sets = rerank_for_diversity(
        scored_candidates,
        DIVERSIFIED_TOP_SET_COUNT,
        coverage_numbers=set(normalized_custom_number_pool),
    )

    monte_carlo_result = run_monte_carlo(
        draws=draws,
        simulations=simulations,
        recency_decay=recency_decay,
        pair_weight=pair_weight,
        seed=seed,
        top_count=top_count,
        range_constraints=normalized_range_constraints,
        odd_even_constraints=normalized_odd_even_constraints,
        band_constraints=normalized_band_constraints,
        band_weights=normalized_band_weights,
        include_exclude_constraints=normalized_include_exclude_constraints,
        custom_number_pool=normalized_custom_number_pool,
        candidate_pool_target=candidate_pool_target,
        precomputed_candidate_counts=candidate_counts,
        precomputed_monte_carlo_support=monte_carlo_support,
    )

    if skip_backtest:
        backtest_summaries: list[BacktestSummary] = []
    else:
        backtest_summaries = backtest_methods(
            draws=draws,
            backtest_draws=backtest_draws,
            backtest_simulations=backtest_simulations,
            recency_decay=recency_decay,
            pair_weight=pair_weight,
            seed=seed,
            range_constraints=normalized_range_constraints,
            odd_even_constraints=normalized_odd_even_constraints,
            band_constraints=normalized_band_constraints,
            band_weights=normalized_band_weights,
            include_exclude_constraints=normalized_include_exclude_constraints,
            custom_number_pool=normalized_custom_number_pool,
            candidate_pool_target=candidate_pool_target,
        )

    ensemble_recommendation = Recommendation(
        "Ensemble",
        diversified_sets[0].numbers if diversified_sets else monte_carlo_result.recommended_numbers,
        diversified_sets[0].final_score if diversified_sets else monte_carlo_result.recommendation_score,
    )
    monte_carlo_recommendation = Recommendation(
        METHOD_MONTE_CARLO,
        monte_carlo_result.recommended_numbers,
        monte_carlo_result.recommendation_score,
    )
    displayed_recommendations = recommendations + [monte_carlo_recommendation, ensemble_recommendation]

    model_overlap_rows = build_model_overlap_rows(displayed_recommendations)
    number_agreement_rows = build_number_agreement_rows(displayed_recommendations)
    diagnostics = build_diagnostics_summary(
        diversified_sets,
        candidate_numbers_before=candidate_numbers_before,
        candidate_numbers_after=len(all_allowed_numbers),
        candidate_space_size=candidate_space_size,
        candidate_pool_generated=candidate_generation_attempts,
        unique_candidate_sets=len(scoring_candidate_counts),
    )

    return AnalysisResult(
        recommendations=displayed_recommendations,
        monte_carlo_result=monte_carlo_result,
        backtest_summaries=backtest_summaries,
        diversified_sets=diversified_sets,
        model_overlap_rows=model_overlap_rows,
        number_agreement_rows=number_agreement_rows,
        diagnostics=diagnostics,
        allowed_numbers_by_bucket=allowed_numbers_by_bucket,
        candidate_pool_size=len(scoring_candidate_counts),
        candidate_space_size=candidate_space_size,
        candidate_space_warning=candidate_space_warning,
    )


def create_export_workbook_bytes(
    analysis: AnalysisResult,
    saved_constraint_presets: dict[str, dict[str, object]] | None = None,
) -> bytes:
    recommendation_rows = [
        {
            "Method": recommendation.method_name,
            "Numbers": format_numbers(recommendation.numbers),
            "Score": recommendation.score,
        }
        for recommendation in analysis.recommendations
    ]

    top_combination_rows = [
        {
            "Combination": format_numbers(candidate.numbers),
            "Final Score": candidate.final_score,
            "Monte Carlo Hits": candidate.monte_carlo_hits,
            "Overlap Penalty": candidate.overlap_penalty,
            **candidate.component_scores,
        }
        for candidate in analysis.diversified_sets
    ]
    historical_rows = [
        {"Number": number, "Historical Count": count}
        for number, count in analysis.monte_carlo_result.historical_counts.most_common()
    ]
    simulated_rows = [
        {"Number": number, "Simulation Count": count}
        for number, count in analysis.monte_carlo_result.simulated_number_counts.most_common()
    ]
    backtest_rows = [
        {
            "Method": summary.method_name,
            "Draws Evaluated": summary.draws_evaluated,
            "Average Hits": summary.average_hits,
            "Best Hits": summary.best_hits,
            "Est. Winnings": summary.total_winnings,
            "Est. Cost": summary.total_investment,
            "Est. ROI %": summary.estimated_roi,
            **{f"Hits {hit_count}": summary.hit_distribution.get(hit_count, 0) for hit_count in range(7)},
        }
        for summary in analysis.backtest_summaries
    ]
    overlap_rows = [
        {
            "Model A": row.model_a,
            "Model B": row.model_b,
            "Overlap Count": row.overlap_count,
            "Shared Numbers": format_numbers(row.shared_numbers) if row.shared_numbers else "",
        }
        for row in analysis.model_overlap_rows
    ]
    agreement_rows = [
        {
            "Number": row.number,
            "Support Count": row.support_count,
            "Models": ", ".join(row.models),
        }
        for row in analysis.number_agreement_rows
    ]
    diagnostics_rows = [
        {"Metric": "Candidate numbers before constraints", "Value": analysis.diagnostics.candidate_numbers_before},
        {"Metric": "Candidate numbers after constraints", "Value": analysis.diagnostics.candidate_numbers_after},
        {"Metric": "Candidate space size", "Value": analysis.diagnostics.candidate_space_size},
        {"Metric": "Generation attempts", "Value": analysis.diagnostics.candidate_pool_generated},
        {"Metric": "Unique candidate sets", "Value": analysis.diagnostics.unique_candidate_sets},
        {"Metric": "Average overlap", "Value": analysis.diagnostics.average_top_set_overlap},
        {"Metric": "Number entropy", "Value": analysis.diagnostics.number_entropy},
        {"Metric": "Average structural score", "Value": analysis.diagnostics.structural_average},
    ]
    preset_rows = []
    for preset_name, preset in sorted((saved_constraint_presets or {}).items()):
        raw_custom_pool = preset.get("custom_pool", [])
        raw_include_numbers = preset.get("include_numbers", [])
        raw_exclude_numbers = preset.get("exclude_numbers", [])
        raw_range_counts = preset.get("range_counts", [])
        raw_band_settings = preset.get("range_band_settings", [])
        raw_odd_count = preset.get("odd_count", 0)
        raw_even_count = preset.get("even_count", 0)

        custom_pool = tuple(int(number) for number in raw_custom_pool) if isinstance(raw_custom_pool, list) else tuple()
        include_numbers = tuple(int(number) for number in raw_include_numbers) if isinstance(raw_include_numbers, list) else tuple()
        exclude_numbers = tuple(int(number) for number in raw_exclude_numbers) if isinstance(raw_exclude_numbers, list) else tuple()
        range_counts = [int(count) for count in raw_range_counts] if isinstance(raw_range_counts, list) else []
        band_settings = raw_band_settings if isinstance(raw_band_settings, list) else []
        odd_minimum = int(raw_odd_count) if isinstance(raw_odd_count, (int, float, str)) else 0
        even_minimum = int(raw_even_count) if isinstance(raw_even_count, (int, float, str)) else 0
        range_summary = ", ".join(
            f"{range_start}-{range_end}:{count}"
            for (range_start, range_end), count in zip(NUMBER_RANGE_BUCKETS, range_counts, strict=False)
            if count > 0
        )
        band_parts: list[str] = []
        weight_parts: list[str] = []
        for (range_start, range_end), setting in zip(NUMBER_RANGE_BUCKETS, band_settings, strict=False):
            if not isinstance(setting, dict):
                continue
            if not bool(setting.get("enabled", False)):
                continue
            raw_low_band = setting.get("low_band", [])
            raw_mid_band = setting.get("mid_band", [])
            raw_high_band = setting.get("high_band", [])
            if not isinstance(raw_low_band, list) or not isinstance(raw_mid_band, list) or not isinstance(raw_high_band, list):
                continue
            if len(raw_low_band) != 2 or len(raw_mid_band) != 2 or len(raw_high_band) != 2:
                continue
            low_start, low_end = (int(value) for value in raw_low_band)
            mid_start, mid_end = (int(value) for value in raw_mid_band)
            high_start, high_end = (int(value) for value in raw_high_band)
            band_parts.append(
                f"{range_start}-{range_end}: L {low_start}-{low_end}, M {mid_start}-{mid_end}, H {high_start}-{high_end}"
            )
            weight_parts.append(
                f"{range_start}-{range_end}: L {float(setting.get('low_weight', 0.0)):.0%}, M {float(setting.get('mid_weight', 0.0)):.0%}, H {float(setting.get('high_weight', 0.0)):.0%}"
            )

        preset_rows.append(
            {
                "Preset Name": preset_name,
                "Custom Pool": format_numbers(custom_pool) if custom_pool else "",
                "Pool Size": len(custom_pool),
                "Include Numbers": format_numbers(include_numbers) if include_numbers else "",
                "Exclude Numbers": format_numbers(exclude_numbers) if exclude_numbers else "",
                "Use Range Constraints": bool(preset.get("use_range_constraints", False)),
                "Range Counts": range_summary,
                "Use Odd/Even Constraints": bool(preset.get("use_odd_even_constraints", False)),
                "Odd Minimum": odd_minimum,
                "Even Minimum": even_minimum,
                "Use Band Weighting": bool(preset.get("show_band_weighting", True)),
                "Band Controls": " | ".join(band_parts),
                "Band Weights": " | ".join(weight_parts),
            }
        )

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame(recommendation_rows).to_excel(writer, sheet_name="Recommendations", index=False)
        pd.DataFrame(top_combination_rows).to_excel(writer, sheet_name="Diversified Sets", index=False)
        pd.DataFrame(historical_rows).to_excel(writer, sheet_name="Historical Counts", index=False)
        pd.DataFrame(simulated_rows).to_excel(writer, sheet_name="Simulation Counts", index=False)
        pd.DataFrame(backtest_rows).to_excel(writer, sheet_name="Backtest", index=False)
        pd.DataFrame(overlap_rows).to_excel(writer, sheet_name="Model Overlap", index=False)
        pd.DataFrame(agreement_rows).to_excel(writer, sheet_name="Agreement", index=False)
        pd.DataFrame(diagnostics_rows).to_excel(writer, sheet_name="Diagnostics", index=False)
        if preset_rows:
            pd.DataFrame(preset_rows).to_excel(writer, sheet_name="Saved Presets", index=False)
    return output.getvalue()


def export_analysis_to_excel(
    export_path: Path,
    analysis: AnalysisResult,
    saved_constraint_presets: dict[str, dict[str, object]] | None = None,
) -> None:
    export_path.write_bytes(create_export_workbook_bytes(analysis, saved_constraint_presets=saved_constraint_presets))


def format_number_counts(counter: Counter[int], limit: int = 10) -> str:
    return ", ".join(f"{number} ({count})" for number, count in counter.most_common(limit))


def format_numbers(numbers: tuple[int, ...]) -> str:
    return " ".join(f"{number:02d}" for number in numbers)


def print_recommendation(recommendation: Recommendation) -> None:
    print(f"{recommendation.method_name}: {format_numbers(recommendation.numbers)}")


def print_backtest_summary(summaries: list[BacktestSummary]) -> None:
    if not summaries:
        return

    print("Backtest comparison:")
    print("  Estimated ROI uses a simplified fixed-prize model and $1 ordinary bet cost.")
    for summary in summaries:
        hit_distribution = " ".join(f"{hit_count}:{summary.hit_distribution[hit_count]}" for hit_count in range(7))
        print(
            f"  {summary.method_name:<17} avg hits={summary.average_hits:.3f} "
            f"best={summary.best_hits} draws={summary.draws_evaluated} "
            f"roi={summary.estimated_roi:.2f}% dist={hit_distribution}"
        )
    print(f"Best historical average: {summaries[0].method_name}")


def main() -> None:
    args = parse_args()
    workbook_path = Path(args.file)
    draws = load_draw_history(workbook_path, args.sheet)
    include_exclude_constraints = normalize_include_exclude_constraints(
        {
            "include": parse_cli_number_list(args.include),
            "exclude": parse_cli_number_list(args.exclude),
        }
    )
    custom_number_pool = normalize_custom_number_pool(parse_cli_number_list(args.pool))
    candidate_pool_target = int(args.candidate_pool_target)
    if not MIN_CANDIDATE_SET_TARGET <= candidate_pool_target <= MAX_CANDIDATE_SET_TARGET:
        raise ValueError(
            f"--candidate-pool-target must be between {MIN_CANDIDATE_SET_TARGET} and {MAX_CANDIDATE_SET_TARGET}."
        )

    analysis = run_analysis(
        draws=draws,
        simulations=args.simulations,
        recency_decay=args.recency_decay,
        pair_weight=args.pair_weight,
        seed=args.seed,
        top_count=args.top,
        backtest_draws=args.backtest_draws,
        backtest_simulations=args.backtest_simulations,
        skip_backtest=args.skip_backtest,
        include_exclude_constraints=include_exclude_constraints,
        custom_number_pool=custom_number_pool,
        candidate_pool_target=candidate_pool_target,
    )

    print("Toto Method Comparison")
    print(f"Workbook: {workbook_path}")
    print(f"Draws analyzed: {len(draws)}")
    print(f"Final Monte Carlo simulations: {args.simulations:,}")
    print(f"Candidate pool target: {candidate_pool_target:,}")
    if include_exclude_constraints["include"]:
        print("Included numbers: " + ", ".join(str(number) for number in include_exclude_constraints["include"]))
    if include_exclude_constraints["exclude"]:
        print("Excluded numbers: " + ", ".join(str(number) for number in include_exclude_constraints["exclude"]))
    if custom_number_pool:
        print("Custom pool: " + ", ".join(str(number) for number in custom_number_pool))
    print()
    print("Recommendations:")
    for recommendation in analysis.recommendations:
        print_recommendation(recommendation)
    print(f"Monte Carlo score: {analysis.monte_carlo_result.recommendation_score:.4f}")
    print()
    print("Most common numbers in the historical data:")
    print(format_number_counts(analysis.monte_carlo_result.historical_counts))
    print()
    print("Most common numbers across the final Monte Carlo simulation:")
    print(format_number_counts(analysis.monte_carlo_result.simulated_number_counts))
    print()
    print("Top diversified combinations:")
    for candidate in analysis.diversified_sets:
        print(
            f"  {format_numbers(candidate.numbers)} -> score={candidate.final_score:.4f} "
            f"mc_hits={candidate.monte_carlo_hits} overlap_penalty={candidate.overlap_penalty:.3f}"
        )
    print()
    print(f"Candidate space size: {analysis.candidate_space_size:,}")
    if analysis.candidate_space_warning:
        print(analysis.candidate_space_warning)
    print()

    if args.skip_backtest:
        print("Backtest comparison skipped.")
    else:
        print_backtest_summary(analysis.backtest_summaries)
    if args.export:
        export_path = Path(args.export_file)
        export_analysis_to_excel(export_path, analysis)
        print()
        print(f"Export written: {export_path}")
    print()
    print("Note: these methods rank combinations differently, but they do not create reliable predictive power for a fair lottery.")


if __name__ == "__main__":
    main()