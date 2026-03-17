from __future__ import annotations

import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import streamlit as st

from toto_monte_carlo import (
    DEFAULT_FILE,
    METHOD_MONTE_CARLO,
    NUMBER_RANGE_BUCKETS,
    apply_band_constraint,
    build_allowed_numbers,
    build_allowed_numbers_by_bucket,
    count_valid_candidate_sets,
    create_export_workbook_bytes,
    default_band_ranges,
    format_number_counts,
    format_numbers,
    load_draw_history,
    normalize_constraints,
    normalize_custom_number_pool,
    normalize_include_exclude_constraints,
    print_backtest_summary,
    run_analysis,
    validate_allowed_numbers,
)


st.set_page_config(page_title="Toto Analysis", layout="wide")

LARGE_POOL_WARNING_THRESHOLD = 250_000
PRESET_STORAGE_PATH = Path(__file__).with_name("saved_constraint_presets.json")


@st.cache_data(show_spinner=False)
def load_local_draw_history(local_file: str, sheet_name: str) -> pd.DataFrame:
    return load_draw_history(Path(local_file), sheet_name)


@st.cache_data(show_spinner=False)
def load_uploaded_draw_history(uploaded_bytes: bytes, uploaded_name: str, sheet_name: str) -> pd.DataFrame:
    suffix = Path(uploaded_name).suffix or ".xlsx"
    with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_bytes)
        temp_path = Path(temp_file.name)
    return load_draw_history(temp_path, sheet_name)


def load_uploaded_or_local_file(uploaded_file, local_file: str, sheet_name: str) -> pd.DataFrame:
    if uploaded_file is not None:
        return load_uploaded_draw_history(uploaded_file.getvalue(), uploaded_file.name, sheet_name)

    return load_local_draw_history(local_file, sheet_name)


@st.cache_data(show_spinner=False)
def run_cached_analysis(
    draws: pd.DataFrame,
    simulations: int,
    recency_decay: float,
    pair_weight: float,
    seed: int,
    top_count: int,
    backtest_draws: int,
    backtest_simulations: int,
    skip_backtest: bool,
    range_constraints: dict[tuple[int, int], int] | None,
    odd_even_constraints: dict[str, int] | None,
    band_constraints: dict[tuple[int, int], tuple[tuple[int, int], ...]] | None,
    band_weights: dict[tuple[int, int], tuple[float, ...]] | None,
    include_exclude_constraints: dict[str, tuple[int, ...]] | None,
    custom_number_pool: tuple[int, ...] | None,
):
    return run_analysis(
        draws=draws,
        simulations=simulations,
        recency_decay=recency_decay,
        pair_weight=pair_weight,
        seed=seed,
        top_count=top_count,
        backtest_draws=backtest_draws,
        backtest_simulations=backtest_simulations,
        skip_backtest=skip_backtest,
        range_constraints=range_constraints,
        odd_even_constraints=odd_even_constraints,
        band_constraints=band_constraints,
        band_weights=band_weights,
        include_exclude_constraints=include_exclude_constraints,
        custom_number_pool=custom_number_pool,
    )


st.title("Toto Number Analysis")
st.write("Compare frequency, recency-weighted, hot-cold, gap, Markov, gradient boosting, and Monte Carlo methods against your Toto history.")


def build_range_constraints(use_range_constraints: bool, range_counts: list[int]) -> dict[tuple[int, int], int] | None:
    if not use_range_constraints:
        return None

    return {
        range_bucket: count
        for range_bucket, count in zip(NUMBER_RANGE_BUCKETS, range_counts, strict=False)
    }


def build_odd_even_constraints(use_odd_even_constraints: bool, odd_count: int, even_count: int) -> dict[str, int] | None:
    if not use_odd_even_constraints:
        return None

    return {"odd": odd_count, "even": even_count}


def build_band_constraints(range_band_settings: list[dict[str, object]]) -> dict[tuple[int, int], tuple[tuple[int, int], ...]] | None:
    constraints: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}

    for range_bucket, band_settings in zip(NUMBER_RANGE_BUCKETS, range_band_settings, strict=False):
        if not bool(band_settings["enabled"]):
            continue

        low_band = tuple(int(value) for value in band_settings["low_band"])
        mid_band = tuple(int(value) for value in band_settings["mid_band"])
        high_band = tuple(int(value) for value in band_settings["high_band"])
        constraints[range_bucket] = (low_band, mid_band, high_band)

    return constraints or None


def build_band_weights(range_band_settings: list[dict[str, object]]) -> dict[tuple[int, int], tuple[float, ...]] | None:
    weights: dict[tuple[int, int], tuple[float, ...]] = {}

    for range_bucket, band_settings in zip(NUMBER_RANGE_BUCKETS, range_band_settings, strict=False):
        if not bool(band_settings["enabled"]):
            continue

        low_weight = float(band_settings["low_weight"])
        mid_weight = float(band_settings["mid_weight"])
        high_weight = float(band_settings["high_weight"])
        weights[range_bucket] = (low_weight, mid_weight, high_weight)

    return weights or None


def format_allowed_numbers_preview(numbers: list[int]) -> str:
    return ", ".join(str(number) for number in numbers)


def parse_number_list(raw_value: str) -> tuple[int, ...]:
    if not raw_value.strip():
        return tuple()
    parts = [part.strip() for part in re.split(r"[\s,;]+", raw_value.strip())]
    return tuple(int(part) for part in parts if part)


def build_include_exclude_constraints(include_raw: str, exclude_raw: str) -> dict[str, tuple[int, ...]] | None:
    include_numbers = parse_number_list(include_raw)
    exclude_numbers = parse_number_list(exclude_raw)
    if not include_numbers and not exclude_numbers:
        return None
    return {"include": include_numbers, "exclude": exclude_numbers}


def parse_include_exclude_inputs(include_raw: str, exclude_raw: str) -> tuple[dict[str, tuple[int, ...]] | None, str | None]:
    try:
        constraints = build_include_exclude_constraints(include_raw, exclude_raw)
        normalized_constraints = normalize_include_exclude_constraints(constraints)
    except Exception as error:
        return None, str(error)

    if not normalized_constraints["include"] and not normalized_constraints["exclude"]:
        return None, None

    return normalized_constraints, None


def parse_custom_number_pool_input(pool_raw: str) -> tuple[tuple[int, ...] | None, str | None]:
    try:
        normalized_pool = normalize_custom_number_pool(parse_number_list(pool_raw))
    except Exception as error:
        return None, str(error)

    if not normalized_pool:
        return None, None

    return normalized_pool, None


def serialize_number_sequence(numbers: tuple[int, ...] | list[int]) -> str:
    return ", ".join(str(number) for number in numbers)


def build_default_range_band_setting(range_start: int, range_end: int) -> dict[str, object]:
    low_band, mid_band, high_band = default_band_ranges(range_start, range_end)
    return {
        "enabled": False,
        "low_band": list(low_band),
        "mid_band": list(mid_band),
        "high_band": list(high_band),
        "low_weight": 0.34,
        "mid_weight": 0.33,
        "high_weight": 0.33,
    }


def normalize_saved_constraint_preset(raw_preset: dict[str, object]) -> dict[str, object]:
    custom_pool = sorted({int(number) for number in raw_preset.get("custom_pool", [])})
    include_numbers = sorted({int(number) for number in raw_preset.get("include_numbers", [])})
    exclude_numbers = sorted({int(number) for number in raw_preset.get("exclude_numbers", [])})

    raw_range_counts = list(raw_preset.get("range_counts", []))
    range_counts = []
    for index, _range_bucket in enumerate(NUMBER_RANGE_BUCKETS):
        value = raw_range_counts[index] if index < len(raw_range_counts) else 0
        range_counts.append(int(value))

    raw_band_settings = list(raw_preset.get("range_band_settings", []))
    range_band_settings: list[dict[str, object]] = []
    for index, (range_start, range_end) in enumerate(NUMBER_RANGE_BUCKETS):
        default_setting = build_default_range_band_setting(range_start, range_end)
        raw_setting = raw_band_settings[index] if index < len(raw_band_settings) and isinstance(raw_band_settings[index], dict) else {}
        range_band_settings.append(
            {
                "enabled": bool(raw_setting.get("enabled", default_setting["enabled"])),
                "low_band": [int(value) for value in raw_setting.get("low_band", default_setting["low_band"])],
                "mid_band": [int(value) for value in raw_setting.get("mid_band", default_setting["mid_band"])],
                "high_band": [int(value) for value in raw_setting.get("high_band", default_setting["high_band"])],
                "low_weight": float(raw_setting.get("low_weight", default_setting["low_weight"])),
                "mid_weight": float(raw_setting.get("mid_weight", default_setting["mid_weight"])),
                "high_weight": float(raw_setting.get("high_weight", default_setting["high_weight"])),
            }
        )

    return {
        "custom_pool": custom_pool,
        "include_numbers": include_numbers,
        "exclude_numbers": exclude_numbers,
        "use_range_constraints": bool(raw_preset.get("use_range_constraints", False)),
        "range_counts": range_counts,
        "range_band_settings": range_band_settings,
        "show_band_weighting": bool(raw_preset.get("show_band_weighting", True)),
        "use_odd_even_constraints": bool(raw_preset.get("use_odd_even_constraints", False)),
        "odd_count": int(raw_preset.get("odd_count", 0)),
        "even_count": int(raw_preset.get("even_count", 0)),
    }


def load_constraint_presets_from_disk() -> dict[str, dict[str, object]]:
    if not PRESET_STORAGE_PATH.exists():
        return {}

    try:
        raw_data = json.loads(PRESET_STORAGE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    if not isinstance(raw_data, dict):
        return {}

    normalized_presets: dict[str, dict[str, object]] = {}
    for preset_name, raw_preset in raw_data.items():
        if not isinstance(preset_name, str) or not isinstance(raw_preset, dict):
            continue
        normalized_presets[preset_name] = normalize_saved_constraint_preset(raw_preset)
    return normalized_presets


def persist_constraint_presets_to_disk(presets: dict[str, dict[str, object]]) -> None:
    PRESET_STORAGE_PATH.write_text(json.dumps(presets, indent=2), encoding="utf-8")


def initialize_constraint_preset_state() -> None:
    if "saved-constraint-presets" not in st.session_state:
        st.session_state["saved-constraint-presets"] = load_constraint_presets_from_disk()
    st.session_state.setdefault("custom-pool-raw", "")
    st.session_state.setdefault("preset-name", "")
    st.session_state.setdefault("selected-constraint-preset", "")
    st.session_state.setdefault("include-numbers-raw", "")
    st.session_state.setdefault("exclude-numbers-raw", "")
    st.session_state.setdefault("constraint-preset-feedback", "")


def queue_load_constraint_preset() -> None:
    preset_name = st.session_state.get("selected-constraint-preset", "")
    if preset_name:
        st.session_state["pending-preset-action"] = "load"
        st.session_state["pending-preset-name"] = preset_name


def queue_delete_constraint_preset() -> None:
    preset_name = st.session_state.get("selected-constraint-preset", "")
    if preset_name:
        st.session_state["pending-preset-action"] = "delete"
        st.session_state["pending-preset-name"] = preset_name


def apply_constraint_preset_to_session(preset_name: str, preset: dict[str, object]) -> None:
    st.session_state["preset-name"] = preset_name
    st.session_state["selected-constraint-preset"] = preset_name
    st.session_state["custom-pool-raw"] = serialize_number_sequence(preset.get("custom_pool", []))
    st.session_state["include-numbers-raw"] = serialize_number_sequence(preset.get("include_numbers", []))
    st.session_state["exclude-numbers-raw"] = serialize_number_sequence(preset.get("exclude_numbers", []))
    st.session_state["use-range-constraints"] = bool(preset.get("use_range_constraints", False))
    st.session_state["show-band-weighting"] = bool(preset.get("show_band_weighting", True))
    st.session_state["use-odd-even-constraints"] = bool(preset.get("use_odd_even_constraints", False))
    st.session_state["odd-count"] = int(preset.get("odd_count", 0))
    st.session_state["even-count"] = int(preset.get("even_count", 0))

    range_counts = list(preset.get("range_counts", []))
    range_band_settings = list(preset.get("range_band_settings", []))
    for index, (range_start, range_end) in enumerate(NUMBER_RANGE_BUCKETS):
        default_setting = build_default_range_band_setting(range_start, range_end)
        st.session_state[f"range-count-{range_start}"] = int(range_counts[index]) if index < len(range_counts) else 0
        setting = range_band_settings[index] if index < len(range_band_settings) and isinstance(range_band_settings[index], dict) else default_setting
        st.session_state[f"band-enabled-{range_start}"] = bool(setting.get("enabled", False))
        st.session_state[f"low-band-{range_start}"] = tuple(int(value) for value in setting.get("low_band", default_setting["low_band"]))
        st.session_state[f"mid-band-{range_start}"] = tuple(int(value) for value in setting.get("mid_band", default_setting["mid_band"]))
        st.session_state[f"high-band-{range_start}"] = tuple(int(value) for value in setting.get("high_band", default_setting["high_band"]))
        st.session_state[f"low-weight-{range_start}"] = float(setting.get("low_weight", default_setting["low_weight"])) * 100.0
        st.session_state[f"mid-weight-{range_start}"] = float(setting.get("mid_weight", default_setting["mid_weight"])) * 100.0
        st.session_state[f"high-weight-{range_start}"] = float(setting.get("high_weight", default_setting["high_weight"])) * 100.0


def apply_pending_constraint_preset_action() -> None:
    action = st.session_state.pop("pending-preset-action", None)
    preset_name = st.session_state.pop("pending-preset-name", None)
    presets = st.session_state.get("saved-constraint-presets", {})
    if not action or not preset_name:
        return

    if action == "load" and preset_name in presets:
        apply_constraint_preset_to_session(preset_name, presets[preset_name])
    elif action == "delete" and preset_name in presets:
        updated_presets = dict(presets)
        updated_presets.pop(preset_name, None)
        st.session_state["saved-constraint-presets"] = updated_presets
        st.session_state["selected-constraint-preset"] = ""
        persist_constraint_presets_to_disk(updated_presets)


def queue_saved_constraint_preset_feedback(message: str) -> None:
    st.session_state["constraint-preset-feedback"] = message


def build_constraint_preset_payload(
    custom_pool_raw: str,
    include_raw: str,
    exclude_raw: str,
    use_range_constraints: bool,
    range_counts: list[int],
    range_band_settings: list[dict[str, object]],
    show_band_weighting: bool,
    use_odd_even_constraints: bool,
    odd_count: int,
    even_count: int,
) -> dict[str, object]:
    custom_pool, custom_pool_error = parse_custom_number_pool_input(custom_pool_raw)
    if custom_pool_error:
        raise ValueError(custom_pool_error)

    include_exclude_constraints, include_exclude_error = parse_include_exclude_inputs(include_raw, exclude_raw)
    if include_exclude_error:
        raise ValueError(include_exclude_error)

    normalized_include_exclude = normalize_include_exclude_constraints(include_exclude_constraints)
    serialized_band_settings = [
        {
            "enabled": bool(setting["enabled"]),
            "low_band": [int(value) for value in setting["low_band"]],
            "mid_band": [int(value) for value in setting["mid_band"]],
            "high_band": [int(value) for value in setting["high_band"]],
            "low_weight": float(setting["low_weight"]),
            "mid_weight": float(setting["mid_weight"]),
            "high_weight": float(setting["high_weight"]),
        }
        for setting in range_band_settings
    ]
    return {
        "custom_pool": list(custom_pool or tuple()),
        "include_numbers": list(normalized_include_exclude["include"]),
        "exclude_numbers": list(normalized_include_exclude["exclude"]),
        "use_range_constraints": bool(use_range_constraints),
        "range_counts": [int(count) for count in range_counts],
        "range_band_settings": serialized_band_settings,
        "show_band_weighting": bool(show_band_weighting),
        "use_odd_even_constraints": bool(use_odd_even_constraints),
        "odd_count": int(odd_count),
        "even_count": int(even_count),
    }


def save_constraint_preset(
    preset_name_raw: str,
    custom_pool_raw: str,
    include_raw: str,
    exclude_raw: str,
    use_range_constraints: bool,
    range_counts: list[int],
    range_band_settings: list[dict[str, object]],
    show_band_weighting: bool,
    use_odd_even_constraints: bool,
    odd_count: int,
    even_count: int,
) -> str | None:
    preset_name = preset_name_raw.strip()
    if not preset_name:
        return "Preset name is required."

    try:
        preset_payload = build_constraint_preset_payload(
            custom_pool_raw,
            include_raw,
            exclude_raw,
            use_range_constraints,
            range_counts,
            range_band_settings,
            show_band_weighting,
            use_odd_even_constraints,
            odd_count,
            even_count,
        )
    except Exception as error:
        return str(error)

    updated_presets = dict(st.session_state.get("saved-constraint-presets", {}))
    updated_presets[preset_name] = preset_payload
    st.session_state["saved-constraint-presets"] = updated_presets
    persist_constraint_presets_to_disk(updated_presets)
    st.session_state["pending-preset-action"] = "load"
    st.session_state["pending-preset-name"] = preset_name
    queue_saved_constraint_preset_feedback(f"Saved preset: {preset_name}")
    return None


def build_combination_explorer_rows(analysis) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    for recommendation in analysis.recommendations:
        rows.append(
            {
                "Source": "Technique",
                "Technique": recommendation.method_name,
                "Label": recommendation.method_name,
                "Numbers": format_numbers(recommendation.numbers),
                "Score": recommendation.score,
                "Monte Carlo Hits": None,
                "Overlap Penalty": None,
                "_numbers": recommendation.numbers,
            }
        )

    for rank, candidate in enumerate(analysis.diversified_sets, start=1):
        rows.append(
            {
                "Source": "Diversified Set",
                "Technique": "Ensemble Candidate",
                "Label": f"Top Set {rank}",
                "Numbers": format_numbers(candidate.numbers),
                "Score": candidate.final_score,
                "Monte Carlo Hits": candidate.monte_carlo_hits,
                "Overlap Penalty": candidate.overlap_penalty,
                "_numbers": candidate.numbers,
            }
        )

    return rows


def build_selection_heatmap_frame(analysis) -> pd.DataFrame:
    heatmap_rows: list[dict[str, object]] = []

    recommendation_sets = {
        recommendation.method_name: set(recommendation.numbers)
        for recommendation in analysis.recommendations
    }
    diversified_sets = {
        f"Top Set {rank}": set(candidate.numbers)
        for rank, candidate in enumerate(analysis.diversified_sets, start=1)
    }

    for number in range(1, 50):
        row: dict[str, object] = {"Number": number}
        for label, numbers in recommendation_sets.items():
            row[label] = 1 if number in numbers else 0
        for label, numbers in diversified_sets.items():
            row[label] = 1 if number in numbers else 0
        heatmap_rows.append(row)

    return pd.DataFrame(heatmap_rows)


def build_support_heatmap_frame(analysis) -> pd.DataFrame:
    historical_counts = analysis.monte_carlo_result.historical_counts
    simulated_counts = analysis.monte_carlo_result.simulated_number_counts
    historical_total = max(sum(historical_counts.values()), 1)
    simulated_total = max(sum(simulated_counts.values()), 1)
    agreement_lookup = {row.number: row.support_count for row in analysis.number_agreement_rows}

    return pd.DataFrame(
        [
            {
                "Number": number,
                "Historical %": historical_counts.get(number, 0) / historical_total,
                "Simulation %": simulated_counts.get(number, 0) / simulated_total,
                "Model Support": agreement_lookup.get(number, 0),
            }
            for number in range(1, 50)
        ]
    )


def build_analysis_context(
    use_range_constraints: bool,
    range_constraints: dict[tuple[int, int], int] | None,
    band_constraints: dict[tuple[int, int], tuple[tuple[int, int], ...]] | None,
    band_weights: dict[tuple[int, int], tuple[float, ...]] | None,
    include_exclude_constraints: dict[str, tuple[int, ...]] | None,
    custom_number_pool: tuple[int, ...] | None,
    use_odd_even_constraints: bool,
    odd_count: int,
    even_count: int,
) -> dict[str, object]:
    return {
        "use_range_constraints": use_range_constraints,
        "range_constraints": range_constraints,
        "band_constraints": band_constraints,
        "band_weights": band_weights,
        "include_exclude_constraints": include_exclude_constraints,
        "custom_number_pool": custom_number_pool,
        "use_odd_even_constraints": use_odd_even_constraints,
        "odd_count": odd_count,
        "even_count": even_count,
    }


def filter_combination_explorer_rows(
    rows: list[dict[str, object]],
    selected_techniques: list[str],
    focus_numbers_raw: str,
    require_all_focus_numbers: bool,
) -> tuple[list[dict[str, object]], str | None]:
    try:
        focus_numbers = parse_number_list(focus_numbers_raw)
    except ValueError as error:
        return [], str(error)

    focus_set = set(focus_numbers)
    filtered_rows: list[dict[str, object]] = []
    for row in rows:
        if selected_techniques and str(row["Technique"]) not in selected_techniques:
            continue

        row_numbers = set(row["_numbers"])
        if focus_set:
            matches_focus = focus_set.issubset(row_numbers) if require_all_focus_numbers else bool(row_numbers.intersection(focus_set))
            if not matches_focus:
                continue

        filtered_rows.append({key: value for key, value in row.items() if key != "_numbers"})

    return filtered_rows, None


def queue_default_band_splits() -> None:
    st.session_state["pending-constraint-action"] = "default-splits"


def queue_high_band_test_preset() -> None:
    st.session_state["pending-constraint-action"] = "high-band-test"


def apply_default_band_splits() -> None:
    st.session_state["show-band-weighting"] = True
    for range_start, range_end in NUMBER_RANGE_BUCKETS:
        low_band, mid_band, high_band = default_band_ranges(range_start, range_end)
        st.session_state[f"band-enabled-{range_start}"] = True
        st.session_state[f"low-band-{range_start}"] = low_band
        st.session_state[f"mid-band-{range_start}"] = mid_band
        st.session_state[f"high-band-{range_start}"] = high_band
        st.session_state[f"low-weight-{range_start}"] = 34.0
        st.session_state[f"mid-weight-{range_start}"] = 33.0
        st.session_state[f"high-weight-{range_start}"] = 33.0


def load_high_band_test_preset() -> None:
    st.session_state["use-range-constraints"] = True
    st.session_state["show-band-weighting"] = True
    st.session_state["use-odd-even-constraints"] = False
    st.session_state["odd-count"] = 0
    st.session_state["even-count"] = 0

    for range_start, range_end in NUMBER_RANGE_BUCKETS:
        low_band, mid_band, high_band = default_band_ranges(range_start, range_end)
        st.session_state[f"range-count-{range_start}"] = 0
        st.session_state[f"band-enabled-{range_start}"] = False
        st.session_state[f"low-band-{range_start}"] = low_band
        st.session_state[f"mid-band-{range_start}"] = mid_band
        st.session_state[f"high-band-{range_start}"] = high_band
        st.session_state[f"low-weight-{range_start}"] = 34.0
        st.session_state[f"mid-weight-{range_start}"] = 33.0
        st.session_state[f"high-weight-{range_start}"] = 33.0

    st.session_state["range-count-1"] = 1
    st.session_state["band-enabled-1"] = True
    st.session_state["low-band-1"] = (1, 3)
    st.session_state["mid-band-1"] = (4, 7)
    st.session_state["high-band-1"] = (8, 10)
    st.session_state["low-weight-1"] = 0.0
    st.session_state["mid-weight-1"] = 0.0
    st.session_state["high-weight-1"] = 100.0


pending_constraint_action = st.session_state.pop("pending-constraint-action", None)
if pending_constraint_action == "default-splits":
    apply_default_band_splits()
elif pending_constraint_action == "high-band-test":
    load_high_band_test_preset()

initialize_constraint_preset_state()
apply_pending_constraint_preset_action()

with st.sidebar:
    st.header("Inputs")
    uploaded_file = st.file_uploader("Upload Excel workbook", type=["xlsx", "xls"])
    local_file = st.text_input("Or use local workbook path", value=DEFAULT_FILE)
    sheet_name = st.text_input("Sheet name", value="Data")
    simulations = st.number_input("Monte Carlo simulations", min_value=1000, value=20000, step=1000)
    top_count = st.number_input("Top combinations", min_value=1, value=10, step=1)
    recency_decay = st.number_input("Recency decay", min_value=0.9, max_value=1.0, value=0.997, step=0.001, format="%.3f")
    pair_weight = st.number_input("Pair weight", min_value=0.0, max_value=2.0, value=0.35, step=0.05, format="%.2f")
    seed = st.number_input("Seed", min_value=1, value=20260316, step=1)
    backtest_draws = st.number_input("Backtest draws", min_value=5, value=20, step=5)
    backtest_simulations = st.number_input("Backtest simulations", min_value=100, value=200, step=100)
    skip_backtest = st.checkbox("Skip backtest", value=True)
    st.caption("Backtest is the slowest step. Leave it skipped for faster recommendations, then enable it only when you need method comparison.")
    custom_pool_raw = st.text_input(
        "Custom number pool",
        help="Optional. If provided, only these numbers are used to build candidate combinations.",
        key="custom-pool-raw",
    )
    preset_name_raw = st.text_input("Preset name", key="preset-name")
    saved_constraint_presets = st.session_state.get("saved-constraint-presets", {})
    selected_constraint_preset = st.selectbox(
        "Saved presets",
        options=[""] + sorted(saved_constraint_presets),
        format_func=lambda value: "Select a saved preset" if not value else value,
        key="selected-constraint-preset",
    )
    preset_action_columns = st.columns(3)
    with preset_action_columns[0]:
        save_constraint_preset_clicked = st.button("Save preset", width="stretch")
    with preset_action_columns[1]:
        st.button("Load preset", width="stretch", on_click=queue_load_constraint_preset, disabled=not selected_constraint_preset)
    with preset_action_columns[2]:
        st.button("Delete preset", width="stretch", on_click=queue_delete_constraint_preset, disabled=not selected_constraint_preset)
    include_numbers_raw = st.text_input("Include numbers", help="Up to 6 numbers. Spaces, commas, and semicolons are accepted.", key="include-numbers-raw")
    exclude_numbers_raw = st.text_input("Exclude numbers", help="Spaces, commas, and semicolons are accepted.", key="exclude-numbers-raw")
    st.caption("Leave the custom pool empty to use the full 1-49 range.")
    st.caption("Include numbers is limited to 6 picks because each Toto set contains 6 numbers.")
    if saved_constraint_presets:
        st.caption(f"Saved presets on disk: {len(saved_constraint_presets)}")
    st.subheader("Odd/Even constraints")
    use_odd_even_constraints = st.checkbox("Apply odd/even constraints", value=False, key="use-odd-even-constraints")
    odd_count = int(
        st.number_input(
            "Minimum odd numbers",
            min_value=0,
            max_value=6,
            value=0,
            step=1,
            disabled=not use_odd_even_constraints,
            key="odd-count",
        )
    )
    even_count = int(
        st.number_input(
            "Minimum even numbers",
            min_value=0,
            max_value=6,
            value=0,
            step=1,
            disabled=not use_odd_even_constraints,
            key="even-count",
        )
    )
    requested_odd_even_total = odd_count + even_count
    if use_odd_even_constraints:
        st.caption(
            f"Requested minimum parity picks: odd {odd_count}, even {even_count}. Remaining slots can be either parity."
        )

st.subheader("Constraint Studio")
st.caption("Build range cards here, then run the models with or without decade and band constraints.")

action_columns = st.columns(2)
with action_columns[0]:
    st.button(
        "Apply Default Low/Mid/High Splits",
        width="stretch",
        on_click=queue_default_band_splits,
    )
with action_columns[1]:
    st.button(
        "Load High-Band Test Preset",
        width="stretch",
        on_click=queue_high_band_test_preset,
    )

constraint_toggle_columns = st.columns([1, 1])
with constraint_toggle_columns[0]:
    use_range_constraints = st.checkbox("Apply range constraints", value=False, key="use-range-constraints")
with constraint_toggle_columns[1]:
    show_band_weighting = st.checkbox("Use band priority weights for Monte Carlo", value=True, key="show-band-weighting")

range_counts: list[int] = []
range_band_settings: list[dict[str, object]] = []
range_card_columns = st.columns(2)
for range_index, (range_start, range_end) in enumerate(NUMBER_RANGE_BUCKETS):
    default_low_band, default_mid_band, default_high_band = default_band_ranges(range_start, range_end)
    card_column = range_card_columns[range_index % len(range_card_columns)]
    with card_column:
        with st.container(border=True):
            st.markdown(f"### Range {range_start}-{range_end}")
            range_count = int(
                st.number_input(
                    f"Numbers required from {range_start}-{range_end}",
                    min_value=0,
                    max_value=min(6, range_end - range_start + 1),
                    value=0,
                    step=1,
                    disabled=not use_range_constraints,
                    key=f"range-count-{range_start}",
                )
            )
            range_counts.append(range_count)

            bands_enabled = st.checkbox(
                "Enable band control",
                value=False,
                key=f"band-enabled-{range_start}",
            )

            low_band = default_low_band
            mid_band = default_mid_band
            high_band = default_high_band
            low_weight = 34.0
            mid_weight = 33.0
            high_weight = 33.0
            allowed_numbers = list(range(range_start, range_end + 1))
            if bands_enabled:
                st.markdown("Low / Mid / High")
                low_band = st.slider(
                    "Low band slider",
                    min_value=range_start,
                    max_value=range_end,
                    value=default_low_band,
                    key=f"low-band-{range_start}",
                )
                mid_band = st.slider(
                    "Mid band slider",
                    min_value=range_start,
                    max_value=range_end,
                    value=default_mid_band,
                    key=f"mid-band-{range_start}",
                )
                high_band = st.slider(
                    "High band slider",
                    min_value=range_start,
                    max_value=range_end,
                    value=default_high_band,
                    key=f"high-band-{range_start}",
                )
                allowed_numbers = apply_band_constraint(range_start, range_end, True, [low_band, mid_band, high_band])
                if show_band_weighting:
                    weight_columns = st.columns(3)
                    with weight_columns[0]:
                        low_weight = float(
                            st.number_input(
                                "Low weight %",
                                min_value=0.0,
                                max_value=100.0,
                                value=34.0,
                                step=5.0,
                                key=f"low-weight-{range_start}",
                            )
                        )
                    with weight_columns[1]:
                        mid_weight = float(
                            st.number_input(
                                "Mid weight %",
                                min_value=0.0,
                                max_value=100.0,
                                value=33.0,
                                step=5.0,
                                key=f"mid-weight-{range_start}",
                            )
                        )
                    with weight_columns[2]:
                        high_weight = float(
                            st.number_input(
                                "High weight %",
                                min_value=0.0,
                                max_value=100.0,
                                value=33.0,
                                step=5.0,
                                key=f"high-weight-{range_start}",
                            )
                        )
                    if low_weight + mid_weight + high_weight <= 0:
                        st.caption("At least one band weight must be above zero.")
                st.caption(f"Allowed numbers: {format_allowed_numbers_preview(allowed_numbers)}")
                if show_band_weighting:
                    st.caption(f"Band priority: Low {low_weight:.0f}% | Mid {mid_weight:.0f}% | High {high_weight:.0f}%")
                if use_range_constraints and range_count > len(allowed_numbers):
                    st.caption(
                        f"Only {len(allowed_numbers)} numbers remain in this range, below the requested {range_count}."
                    )

            range_band_settings.append(
                {
                    "enabled": bands_enabled,
                    "low_band": low_band,
                    "mid_band": mid_band,
                    "high_band": high_band,
                    "low_weight": low_weight / 100.0,
                    "mid_weight": mid_weight / 100.0,
                    "high_weight": high_weight / 100.0,
                }
            )

requested_range_total = sum(range_counts)
if use_range_constraints:
    st.caption(f"Requested fixed picks: {requested_range_total} of 6. Remaining slots are filled from the highest-ranked numbers.")

preview_range_constraints = build_range_constraints(use_range_constraints, range_counts)
preview_band_constraints = build_band_constraints(range_band_settings)
preview_band_weights = build_band_weights(range_band_settings) if show_band_weighting else None
preview_odd_even_constraints = build_odd_even_constraints(use_odd_even_constraints, odd_count, even_count)
include_exclude_constraints, include_exclude_error = parse_include_exclude_inputs(include_numbers_raw, exclude_numbers_raw)
custom_number_pool, custom_number_pool_error = parse_custom_number_pool_input(custom_pool_raw)
if save_constraint_preset_clicked:
    save_constraint_preset_error = save_constraint_preset(
        preset_name_raw,
        custom_pool_raw,
        include_numbers_raw,
        exclude_numbers_raw,
        use_range_constraints,
        range_counts,
        range_band_settings,
        show_band_weighting,
        use_odd_even_constraints,
        odd_count,
        even_count,
    )
    if save_constraint_preset_error:
        st.error(save_constraint_preset_error)
    else:
        st.rerun()

constraint_preset_feedback = st.session_state.pop("constraint-preset-feedback", "")
if constraint_preset_feedback:
    st.success(constraint_preset_feedback)

if include_exclude_constraints:
    st.caption(
        f"Include picks: {len(include_exclude_constraints['include'])}/6 | Excluded numbers: {len(include_exclude_constraints['exclude'])}"
    )
if custom_number_pool:
    st.caption(f"Custom pool size: {len(custom_number_pool)} numbers")
    st.caption("All candidate combinations will be generated only from this pool.")
elif not custom_number_pool_error:
    st.caption("No custom pool provided. The engine will use the full 1-49 range.")
if include_exclude_error:
    st.error(include_exclude_error)
if custom_number_pool_error:
    st.error(custom_number_pool_error)

if not include_exclude_error and not custom_number_pool_error:
    try:
        normalized_range_constraints, normalized_odd_even_constraints = normalize_constraints(
            preview_range_constraints,
            preview_odd_even_constraints,
        )
        normalized_include_exclude_constraints = normalize_include_exclude_constraints(include_exclude_constraints)
        preview_allowed_numbers = build_allowed_numbers(
            preview_band_constraints,
            normalized_include_exclude_constraints,
            custom_number_pool,
        )
        validate_allowed_numbers(
            preview_allowed_numbers,
            normalized_range_constraints,
            normalized_odd_even_constraints,
            normalized_include_exclude_constraints,
            6,
        )
        preview_candidate_space_size = count_valid_candidate_sets(
            preview_allowed_numbers,
            normalized_range_constraints,
            normalized_odd_even_constraints,
            normalized_include_exclude_constraints,
        )
        preview_allowed_by_bucket = build_allowed_numbers_by_bucket(
            preview_band_constraints,
            normalized_include_exclude_constraints,
            custom_number_pool,
        )
    except Exception as preview_error:
        preview_candidate_space_size = 0
        preview_allowed_by_bucket = {}
        st.warning(str(preview_error))
    else:
        st.caption(f"Valid candidate numbers remaining: {len(preview_allowed_numbers)}")
        st.caption(f"Valid 6-number sets remaining: {preview_candidate_space_size}")
        if preview_candidate_space_size < 100:
            st.warning(f"Only {preview_candidate_space_size} valid sets remain after active constraints.")
        if custom_number_pool and preview_candidate_space_size > LARGE_POOL_WARNING_THRESHOLD:
            st.warning(
                f"Large custom pool detected: {preview_candidate_space_size:,} valid sets will be scored exhaustively. Confirm before running."
            )
else:
    preview_candidate_space_size = 0
    preview_allowed_by_bucket = {}

confirm_large_pool_run = False
if custom_number_pool and preview_candidate_space_size > LARGE_POOL_WARNING_THRESHOLD:
    confirm_large_pool_run = st.checkbox(
        f"Confirm exhaustive scoring for {preview_candidate_space_size:,} valid pool combinations",
        value=False,
        key="confirm-large-pool-run",
    )

run_button = st.button("Run analysis", type="primary")


if run_button:
    try:
        range_constraints = build_range_constraints(use_range_constraints, range_counts)
        band_constraints = build_band_constraints(range_band_settings)
        band_weights = build_band_weights(range_band_settings) if show_band_weighting else None
        odd_even_constraints = build_odd_even_constraints(use_odd_even_constraints, odd_count, even_count)
        if use_range_constraints and requested_range_total > 6:
            raise ValueError("Range constraint counts cannot exceed 6 numbers in total.")
        if use_odd_even_constraints and requested_odd_even_total > 6:
            raise ValueError("Odd and even constraint counts cannot exceed 6 numbers in total.")
        if include_exclude_error:
            raise ValueError(include_exclude_error)
        if custom_number_pool_error:
            raise ValueError(custom_number_pool_error)
        if custom_number_pool and preview_candidate_space_size > LARGE_POOL_WARNING_THRESHOLD and not confirm_large_pool_run:
            raise ValueError("Please confirm the large custom-pool exhaustive scoring step before running analysis.")

        draws = load_uploaded_or_local_file(uploaded_file, local_file, sheet_name)
        analysis = run_cached_analysis(
            draws=draws,
            simulations=int(simulations),
            recency_decay=float(recency_decay),
            pair_weight=float(pair_weight),
            seed=int(seed),
            top_count=int(top_count),
            backtest_draws=int(backtest_draws),
            backtest_simulations=int(backtest_simulations),
            skip_backtest=skip_backtest,
            range_constraints=range_constraints,
            odd_even_constraints=odd_even_constraints,
            band_constraints=band_constraints,
            band_weights=band_weights,
            include_exclude_constraints=include_exclude_constraints,
            custom_number_pool=custom_number_pool,
        )
    except Exception as error:
        st.error(str(error))
    else:
        st.session_state["analysis-result"] = analysis
        st.session_state["analysis-draws-head"] = draws.head(20).copy()
        st.session_state["analysis-context"] = build_analysis_context(
            use_range_constraints=use_range_constraints,
            range_constraints=range_constraints,
            band_constraints=band_constraints,
            band_weights=band_weights,
            include_exclude_constraints=include_exclude_constraints,
            custom_number_pool=custom_number_pool,
            use_odd_even_constraints=use_odd_even_constraints,
            odd_count=odd_count,
            even_count=even_count,
        )

analysis = st.session_state.get("analysis-result")
draws_head = st.session_state.get("analysis-draws-head")
analysis_context = st.session_state.get("analysis-context", {})

if analysis is not None:
        result_use_range_constraints = bool(analysis_context.get("use_range_constraints", False))
        result_range_constraints = analysis_context.get("range_constraints")
        result_band_constraints = analysis_context.get("band_constraints")
        result_band_weights = analysis_context.get("band_weights")
        result_include_exclude_constraints = analysis_context.get("include_exclude_constraints")
        result_custom_number_pool = analysis_context.get("custom_number_pool")
        result_use_odd_even_constraints = bool(analysis_context.get("use_odd_even_constraints", False))
        result_odd_count = int(analysis_context.get("odd_count", 0))
        result_even_count = int(analysis_context.get("even_count", 0))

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
                "Frequency": candidate.component_scores["frequency"],
                "Recency": candidate.component_scores["recency"],
                "Hot/Cold": candidate.component_scores["hot_cold"],
                "Gap": candidate.component_scores["gap"],
                "Markov": candidate.component_scores["markov"],
                "GB": candidate.component_scores["gradient_boost"],
                "Monte Carlo": candidate.component_scores["monte_carlo"],
                "Structural": candidate.component_scores["structural"],
            }
            for candidate in analysis.diversified_sets
        ]
        backtest_rows = [
            {
                "Method": summary.method_name,
                "Average Hits": summary.average_hits,
                "Best Hits": summary.best_hits,
                "Draws": summary.draws_evaluated,
                "Est. Winnings": summary.total_winnings,
                "Est. Cost": summary.total_investment,
                "Est. ROI %": summary.estimated_roi,
            }
            for summary in analysis.backtest_summaries
        ]
        overlap_rows = [
            {
                "Model A": row.model_a,
                "Model B": row.model_b,
                "Overlap": f"{row.overlap_count}/6",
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
        explanation_rows = [
            {
                "Set": format_numbers(candidate.numbers),
                "Why Selected": candidate.explanation["number_breakdown"],
                "GB Mean": candidate.explanation["gradient_boost_mean"],
                "Markov": candidate.explanation["markov_score"],
                "Monte Carlo": candidate.explanation["monte_carlo_support"],
                "Structural": candidate.explanation["structural_balance"],
            }
            for candidate in analysis.diversified_sets
        ]
        allowed_preview_rows = [
            {
                "Range": f"{range_start}-{range_end}",
                "Allowed Numbers": format_allowed_numbers_preview(list(numbers)),
            }
            for (range_start, range_end), numbers in analysis.allowed_numbers_by_bucket.items()
        ]

        left, right = st.columns([1, 1])
        with left:
            st.subheader("Recommendations")
            if result_use_range_constraints:
                active_ranges = [
                    f"{range_start}-{range_end}: {count}"
                    for (range_start, range_end), count in (result_range_constraints or {}).items()
                    if count > 0
                ]
                if active_ranges:
                    st.caption("Applied range constraints: " + ", ".join(active_ranges))
            if result_band_constraints:
                active_band_constraints = [
                    f"{range_start}-{range_end}: L {low_start}-{low_end}, M {mid_start}-{mid_end}, H {high_start}-{high_end}"
                    for (range_start, range_end), ((low_start, low_end), (mid_start, mid_end), (high_start, high_end)) in result_band_constraints.items()
                ]
                if active_band_constraints:
                    st.caption("Applied band controls: " + ", ".join(active_band_constraints))
            if result_band_constraints and result_band_weights:
                active_band_weights = [
                    f"{range_start}-{range_end}: L {low_weight:.0%}, M {mid_weight:.0%}, H {high_weight:.0%}"
                    for (range_start, range_end), (low_weight, mid_weight, high_weight) in result_band_weights.items()
                ]
                if active_band_weights:
                    st.caption("Band priority weights: " + ", ".join(active_band_weights))
            if result_include_exclude_constraints:
                include_numbers = result_include_exclude_constraints.get("include", tuple())
                exclude_numbers = result_include_exclude_constraints.get("exclude", tuple())
                include_exclude_parts = []
                if include_numbers:
                    include_exclude_parts.append("include: " + ", ".join(str(number) for number in include_numbers))
                if exclude_numbers:
                    include_exclude_parts.append("exclude: " + ", ".join(str(number) for number in exclude_numbers))
                if include_exclude_parts:
                    st.caption("Include/Exclude rules: " + " | ".join(include_exclude_parts))
            if result_custom_number_pool:
                st.caption("Custom pool: " + ", ".join(str(number) for number in result_custom_number_pool))
            if result_use_odd_even_constraints:
                active_parity_constraints = []
                if result_odd_count > 0:
                    active_parity_constraints.append(f"odd: {result_odd_count}")
                if result_even_count > 0:
                    active_parity_constraints.append(f"even: {result_even_count}")
                if active_parity_constraints:
                    st.caption("Applied odd/even constraints: " + ", ".join(active_parity_constraints))
            st.dataframe(pd.DataFrame(recommendation_rows), width="stretch", hide_index=True)
            st.metric("Monte Carlo score", f"{analysis.monte_carlo_result.recommendation_score:.4f}")
            st.metric("Valid candidate sets", f"{analysis.candidate_space_size:,}")
            if analysis.candidate_space_warning:
                st.warning(analysis.candidate_space_warning)
            st.write("Historical top numbers")
            st.caption(format_number_counts(analysis.monte_carlo_result.historical_counts))
            st.write("Simulation top numbers")
            st.caption(format_number_counts(analysis.monte_carlo_result.simulated_number_counts))

        with right:
            st.subheader("Top diversified combinations")
            st.dataframe(pd.DataFrame(top_combination_rows), width="stretch", hide_index=True)

        st.subheader("Combination Explorer")
        explorer_rows = build_combination_explorer_rows(analysis)
        explorer_techniques = sorted({str(row["Technique"]) for row in explorer_rows})
        explorer_filter_columns = st.columns([2, 2, 1, 1])
        with explorer_filter_columns[0]:
            selected_techniques = st.multiselect(
                "Techniques",
                options=explorer_techniques,
                default=explorer_techniques,
                help="Explore combinations produced by the different techniques and the diversified ensemble sets.",
            )
        with explorer_filter_columns[1]:
            focus_numbers_raw = st.text_input(
                "Focus numbers",
                value="",
                help="Optional filter. Show combinations containing these numbers.",
            )
        with explorer_filter_columns[2]:
            require_all_focus_numbers = st.checkbox("Require all focus numbers", value=False)
        with explorer_filter_columns[3]:
            explorer_sort = st.selectbox("Sort by", options=["Score descending", "Technique", "Numbers"])

        filtered_explorer_rows, explorer_error = filter_combination_explorer_rows(
            explorer_rows,
            selected_techniques,
            focus_numbers_raw,
            require_all_focus_numbers,
        )
        if explorer_error:
            st.error(explorer_error)
        else:
            explorer_frame = pd.DataFrame(filtered_explorer_rows)
            if not explorer_frame.empty:
                if explorer_sort == "Score descending":
                    explorer_frame = explorer_frame.sort_values(by=["Score", "Technique", "Numbers"], ascending=[False, True, True], na_position="last")
                elif explorer_sort == "Technique":
                    explorer_frame = explorer_frame.sort_values(by=["Technique", "Score", "Numbers"], ascending=[True, False, True], na_position="last")
                else:
                    explorer_frame = explorer_frame.sort_values(by=["Numbers", "Score"], ascending=[True, False], na_position="last")
                st.dataframe(explorer_frame, width="stretch", hide_index=True)
            else:
                st.info("No combinations match the current explorer filters.")

        st.subheader("Number Heat Maps")
        st.caption("See which numbers each technique selected and how strongly the Monte Carlo process favored each number.")
        heatmap_left, heatmap_right = st.columns([1.35, 1])
        with heatmap_left:
            st.write("Selections by technique")
            selection_heatmap = build_selection_heatmap_frame(analysis).set_index("Number")
            st.dataframe(
                selection_heatmap.style.background_gradient(cmap="YlOrRd", axis=None).format(
                    lambda value: "" if value == 0 else "1"
                ),
                width="stretch",
                height=960,
            )
        with heatmap_right:
            st.write("Number intensity")
            support_heatmap = build_support_heatmap_frame(analysis).set_index("Number")
            st.dataframe(
                support_heatmap.style.background_gradient(cmap="Blues", axis=0).format(
                    {
                        "Historical %": "{:.1%}",
                        "Simulation %": "{:.1%}",
                        "Model Support": "{:.0f}",
                    }
                ),
                width="stretch",
                height=960,
            )

        st.subheader("Constraint Preview")
        st.dataframe(pd.DataFrame(allowed_preview_rows), width="stretch", hide_index=True)

        diagnostics_columns = st.columns(4)
        diagnostics_columns[0].metric("Allowed numbers", analysis.diagnostics.candidate_numbers_after)
        diagnostics_columns[1].metric("Candidate pool", analysis.diagnostics.unique_candidate_sets)
        diagnostics_columns[2].metric("Avg overlap", f"{analysis.diagnostics.average_top_set_overlap:.2f}")
        diagnostics_columns[3].metric("Entropy", f"{analysis.diagnostics.number_entropy:.2f}")

        st.subheader("Model Agreement")
        agreement_left, agreement_right = st.columns([1, 1])
        with agreement_left:
            st.write("Model overlap matrix")
            st.dataframe(pd.DataFrame(overlap_rows), width="stretch", hide_index=True)
        with agreement_right:
            st.write("Number agreement count")
            st.dataframe(pd.DataFrame(agreement_rows), width="stretch", hide_index=True)

        st.subheader("Why Selected")
        st.dataframe(pd.DataFrame(explanation_rows), width="stretch", hide_index=True)

        st.subheader("Diagnostics")
        decade_distribution_rows = [
            {"Range": bucket, "Selections Across Top Sets": count}
            for bucket, count in analysis.diagnostics.decade_distribution.items()
        ]
        diagnostics_detail_rows = [
            {"Metric": "Candidate numbers before constraints", "Value": analysis.diagnostics.candidate_numbers_before},
            {"Metric": "Candidate numbers after constraints", "Value": analysis.diagnostics.candidate_numbers_after},
            {"Metric": "Candidate space size", "Value": analysis.diagnostics.candidate_space_size},
            {"Metric": "Generation attempts", "Value": analysis.diagnostics.candidate_pool_generated},
            {"Metric": "Unique candidate sets", "Value": analysis.diagnostics.unique_candidate_sets},
            {"Metric": "Average overlap", "Value": analysis.diagnostics.average_top_set_overlap},
            {"Metric": "Number entropy", "Value": analysis.diagnostics.number_entropy},
            {"Metric": "Average structural score", "Value": analysis.diagnostics.structural_average},
        ]
        diagnostics_left, diagnostics_right = st.columns([1, 1])
        with diagnostics_left:
            st.dataframe(pd.DataFrame(diagnostics_detail_rows), width="stretch", hide_index=True)
        with diagnostics_right:
            st.dataframe(pd.DataFrame(decade_distribution_rows), width="stretch", hide_index=True)

        st.subheader("Backtest")
        if backtest_rows:
            st.caption("Estimated ROI uses a simplified fixed-prize model and assumes a $1 cost per ordinary entry.")
            st.dataframe(pd.DataFrame(backtest_rows), width="stretch", hide_index=True)
        else:
            st.info("Backtest comparison skipped.")

        export_bytes = create_export_workbook_bytes(
            analysis,
            saved_constraint_presets=st.session_state.get("saved-constraint-presets", {}),
        )
        st.download_button(
            label="Download Excel export",
            data=export_bytes,
            file_name="toto_analysis_export.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        if st.session_state.get("saved-constraint-presets"):
            st.caption("Saved presets are exported to the 'Saved Presets' sheet in the Excel workbook and persisted in saved_constraint_presets.json.")

        with st.expander("Raw draw sample"):
            st.dataframe(draws_head, width="stretch")