"""
Sector-neutral stock selection module.

Add this to generate_all_predictions.py to fix the STAR board bias (96.4% → 20%).

Usage:
    from sector_neutral_selection import apply_sector_neutral

    # After computing composite_scores in process_date():
    df = apply_sector_neutral(df)
"""
import pandas as pd
import numpy as np


def get_board(stock_code):
    """Identify board from stock code."""
    if stock_code.endswith('.SH'):
        if stock_code.startswith('688'):
            return 'STAR'
        elif stock_code.startswith('60'):
            return 'MAIN_SH'
    elif stock_code.endswith('.SZ'):
        if stock_code.startswith('300'):
            return 'GEM'
        elif stock_code.startswith('00'):
            return 'MAIN_SZ'
    return 'OTHER'


def apply_sector_neutral(df, max_star_ratio=0.2, select_top_n=None):
    """
    Apply sector-neutral selection to fix STAR board bias.

    Strategy:
    1. Classify stocks by board
    2. Z-score normalize within each board
    3. If select_top_n is specified, enforce sector quotas during selection

    Args:
        df: DataFrame with columns ['stock_code', 'composite_score', ...]
        max_star_ratio: Maximum ratio of STAR board stocks (0.0-1.0)
        select_top_n: If specified (e.g., 10), return only top N with quota enforcement

    Returns:
        df: DataFrame with added 'board' and 'score_normalized' columns
            If select_top_n specified, returns only the selected stocks
    """
    if len(df) == 0:
        return df

    df = df.copy()

    # Add board classification
    df['board'] = df['stock_code'].apply(get_board)

    # Z-score normalize within each board
    df['score_normalized'] = df.groupby('board')['composite_score'].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-8) if x.std() > 1e-8 else 0.0
    )

    # Clip to prevent outlier explosion
    df['score_normalized'] = df['score_normalized'].clip(-3.0, 3.0)

    # If selection is requested, enforce sector quotas
    if select_top_n is not None:
        return select_top_n_sector_neutral(df, n=select_top_n, max_star_ratio=max_star_ratio)

    return df


def select_top_n_sector_neutral(df, n=10, max_star_ratio=0.2):
    """
    Select top N stocks with sector neutralization.

    CRITICAL: This enforces hard quota on STAR board.

    Args:
        df: DataFrame with 'board' and 'score_normalized' columns
        n: Number of stocks to select
        max_star_ratio: Max ratio of STAR board stocks

    Returns:
        DataFrame of selected stocks
    """
    max_star = int(n * max_star_ratio)

    # Ensure df has required columns
    if 'board' not in df.columns or 'score_normalized' not in df.columns:
        raise ValueError("df must have 'board' and 'score_normalized' columns. Call apply_sector_neutral() first.")

    # Select top max_star from STAR board
    star_df = df[df['board'] == 'STAR']
    if len(star_df) > 0:
        star_picks = star_df.nlargest(max_star, 'score_normalized')
    else:
        star_picks = pd.DataFrame()

    # Select top (n - star_count) from other boards
    other_df = df[df['board'] != 'STAR']
    n_other = n - len(star_picks)
    if len(other_df) > 0 and n_other > 0:
        other_picks = other_df.nlargest(n_other, 'score_normalized')
    else:
        other_picks = pd.DataFrame()

    # Combine and sort by normalized score
    result = pd.concat([star_picks, other_picks])
    result = result.sort_values('score_normalized', ascending=False)

    return result.head(n)
