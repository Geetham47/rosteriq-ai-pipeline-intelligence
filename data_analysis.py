#!/usr/bin/env python3
"""
Data analysis helpers for pipeline + market CSV datasets

Exported functions match the names expected by dashboard.py
"""

import sys
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd


# ──────────────────────────────────────────────
# File loading
# ──────────────────────────────────────────────

def load_data(
    pipeline_path: str = "pipeline_data.csv",
    market_path: str = "market_data.csv",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load both CSV files with basic existence and parse checks.
    """
    pp = Path(pipeline_path)
    mp = Path(market_path)

    if not pp.is_file():
        raise FileNotFoundError(f"Pipeline CSV missing: {pp}")
    if not mp.is_file():
        raise FileNotFoundError(f"Market CSV missing: {mp}")

    try:
        pipeline = pd.read_csv(pp, low_memory=False)
        market   = pd.read_csv(mp, low_memory=False)
    except pd.errors.EmptyDataError:
        raise ValueError("One of the CSV files is empty")
    except pd.errors.ParserError as e:
        raise ValueError(f"CSV parsing error: {e}") from e
    except Exception as e:
        raise RuntimeError(f"Failed to load CSV files: {e}") from e

    return pipeline, market


# ──────────────────────────────────────────────
# Flexible column detection
# ──────────────────────────────────────────────

def _find_failure_column(df: pd.DataFrame) -> str | None:
    """Try to locate the column that holds failure count"""
    for candidate in ["fail_rec_cnt", "fail_count", "failures", "fail", "failure_count"]:
        if candidate in df.columns:
            return candidate
    return None


def _find_stuck_column(df: pd.DataFrame) -> str | None:
    """Try to locate the stuck/stall/hanging indicator column"""
    for candidate in ["is_stuck", "stuck", "stalled", "is_hanging", "hang"]:
        if candidate in df.columns:
            return candidate
    return None


# ──────────────────────────────────────────────
# Core metrics
# ──────────────────────────────────────────────

def pipeline_summary(df: pd.DataFrame) -> Dict[str, int]:
    """Basic pipeline health numbers — used by dashboard"""
    if df.empty:
        return {"total_records": 0, "failures": 0, "stalled": 0}

    fail_col = _find_failure_column(df)
    stuck_col = _find_stuck_column(df)

    n_failures = 0
    if fail_col:
        n_failures = int((df[fail_col].fillna(0) > 0).sum())

    n_stalled = 0
    if stuck_col:
        n_stalled = int((df[stuck_col].fillna(0) == 1).sum())

    return {
        "total_records": len(df),
        "failures": n_failures,
        "stalled": n_stalled,
    }


def stage_failures(df: pd.DataFrame) -> Dict[str, int]:
    """Failure count per stage — sorted descending"""
    fail_col = _find_failure_column(df)
    if "stage" not in df.columns or fail_col is None:
        return {}

    return (
        df.groupby("stage", observed=True)[fail_col]
        .sum()
        .fillna(0)
        .sort_values(ascending=False)
        .astype(int)
        .to_dict()
    )


def org_failures(df: pd.DataFrame) -> Dict[str, int]:
    """Failure count per organization — sorted descending"""
    fail_col = _find_failure_column(df)
    if "org" not in df.columns or fail_col is None:
        return {}

    return (
        df.groupby("org", observed=True)[fail_col]
        .sum()
        .fillna(0)
        .sort_values(ascending=False)
        .astype(int)
        .to_dict()
    )


def market_success(df: pd.DataFrame) -> Dict[str, float]:
    """Average success rate per market — sorted worst to best"""
    if "market" not in df.columns or "scs_percent" not in df.columns:
        return {}

    return (
        df.groupby("market", observed=True)["scs_percent"]
        .mean()
        .sort_values(ascending=True)
        .round(2)
        .to_dict()
    )


def correlate_pipeline_market(
    pipeline_df: pd.DataFrame,
    market_df: pd.DataFrame
) -> Dict[str, Dict[str, float]]:
    """
    Match organizations ↔ client_ids and compare pipeline failures vs market success.

    Returns dict with org/client as key and sub-dict with both metrics.
    """
    fail_col = _find_failure_column(pipeline_df)
    if fail_col is None or "org" not in pipeline_df.columns:
        return {}

    if "client_id" not in market_df.columns or "scs_percent" not in market_df.columns:
        return {}

    pipe_side = (
        pipeline_df.groupby("org")[fail_col]
        .sum()
        .rename("pipeline_failures")
        .astype(int)
    )

    market_side = (
        market_df.groupby("client_id")["scs_percent"]
        .mean()
        .rename("market_success")
        .round(2)
    )

    joined = pd.concat([pipe_side, market_side], axis=1, join="inner")
    joined = joined.dropna()

    if joined.empty:
        return {}

    return joined.to_dict(orient="index")


# ──────────────────────────────────────────────
# Compatibility aliases (used by dashboard.py)
# ──────────────────────────────────────────────

get_pipeline_summary     = pipeline_summary
get_stage_failure_counts = stage_failures
get_org_failure_counts   = org_failures
get_market_success_rates = market_success
correlate_org_performance = correlate_pipeline_market


# ──────────────────────────────────────────────
# Quick debug / smoke test when run directly
# ──────────────────────────────────────────────

if __name__ == "__main__":
    try:
        print("Loading data...\n")
        pipe, mkt = load_data()

        print("Pipeline Summary:")
        print(pipeline_summary(pipe))
        print()

        print("Stage failures (top 8):")
        print(dict(list(stage_failures(pipe).items())[:8]))
        print()

        print("Organization failures (top 8):")
        print(dict(list(org_failures(pipe).items())[:8]))
        print()

        print("Market success rates (worst first, top 6):")
        print(dict(list(market_success(mkt).items())[:6]))
        print()

        print("Pipeline ↔ Market correlation (sample):")
        corr = correlate_pipeline_market(pipe, mkt)
        for k, v in list(corr.items())[:6]:
            print(f"  {k:22}  failures: {v['pipeline_failures']:4d}   success: {v['market_success']:5.2f}%")

    except FileNotFoundError as e:
        print(f"File not found: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error during debug run: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)