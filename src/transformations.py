"""
Time Series Transformations for Forecasting

This module provides functions to apply justified transformations to time series data
based on stationarity tests (ADF/KPSS). Transformations aim to achieve stationarity
required for ARIMA/SARIMAX modeling.

Key transformations:
- Log-diff: For trending positive series (stabilizes mean & variance)
- Diff: For series with trend but no variance issues
- Log1p-diff: For non-negative series with zeros (conflict data)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, Optional, Tuple, Dict
from statsmodels.tsa.stattools import adfuller, kpss
import warnings


def load_processed_data(
    filepath: Union[str, Path] = 'data/processed/claims_with_conflicts.csv',
    date_col: str = 'Unnamed: 0',
    freq: str = 'QS'
) -> pd.DataFrame:
    """
    Load processed time series data with proper datetime index.
    
    Args:
        filepath: Path to processed CSV file
        date_col: Name of the date column
        freq: Frequency string for DatetimeIndex (default: 'QS' for quarterly start)
    
    Returns:
        DataFrame with DatetimeIndex
    """
    df = pd.read_csv(filepath)
    df = df.rename(columns={date_col: 'date'})
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index('date').sort_index()
    df.index = pd.DatetimeIndex(df.index, freq=freq)
    
    return df


def test_stationarity(
    series: pd.Series,
    alpha: float = 0.05,
    verbose: bool = False
) -> Dict[str, any]:
    """
    Perform ADF and KPSS stationarity tests.
    
    Args:
        series: Time series to test
        alpha: Significance level (default: 0.05)
        verbose: Print test results
    
    Returns:
        Dictionary with test statistics and interpretation
    """
    # ADF test (H0: unit root, non-stationary)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore')
        try:
            adf_stat, adf_p, _, _, adf_crit, _ = adfuller(series.dropna(), regression='c', autolag='AIC')
            adf_stationary = adf_p < alpha
        except Exception as e:
            adf_stat, adf_p, adf_stationary = np.nan, np.nan, False
            adf_crit = {}
    
    # KPSS test (H0: stationary)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore')
        try:
            kpss_stat, kpss_p, _, kpss_crit = kpss(series.dropna(), regression='c', nlags='auto')
            kpss_stationary = kpss_p > alpha
        except Exception as e:
            kpss_stat, kpss_p, kpss_stationary = np.nan, np.nan, False
            kpss_crit = {}
    
    # Both tests agree on stationarity
    is_stationary = adf_stationary and kpss_stationary
    
    result = {
        'adf_statistic': adf_stat,
        'adf_pvalue': adf_p,
        'adf_stationary': adf_stationary,
        'kpss_statistic': kpss_stat,
        'kpss_pvalue': kpss_p,
        'kpss_stationary': kpss_stationary,
        'is_stationary': is_stationary,
        'n_obs': len(series.dropna())
    }
    
    if verbose:
        print(f"ADF: stat={adf_stat:.4f}, p={adf_p:.4f}, stationary={adf_stationary}")
        print(f"KPSS: stat={kpss_stat:.4f}, p={kpss_p:.4f}, stationary={kpss_stationary}")
        print(f"Conclusion: {'STATIONARY' if is_stationary else 'NON-STATIONARY'}")
    
    return result


def apply_transformations(
    df: pd.DataFrame,
    transformation_spec: Optional[Dict[str, str]] = None
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Apply specified transformations to achieve stationarity.
    
    Default transformation spec based on stationarity analysis:
    - Target (claims): log-diff
    - GDP: log-diff (trending)
    - Unemployment: diff (trending, no variance issue)
    - CPIH inflation: level (borderline stationary)
    - EPU index: log-diff (trending with variance)
    - Exchange rate: log-diff (trending)
    - All conflict vars (ged_*, battle_*, ucdp_*): log1p-diff (non-negative, trending)
    
    Args:
        df: Original DataFrame with raw series
        transformation_spec: Dictionary mapping column names to transformations
                           ('level', 'diff', 'log', 'log_diff', 'log1p_diff')
    
    Returns:
        Tuple of (transformed DataFrame, applied transformations dict)
    """
    if transformation_spec is None:
        # Default specification based on stationarity tests
        transformation_spec = {
            'claims': 'log_diff',
            'gdp': 'log_diff',
            'unemployment_rate': 'diff',
            'cpih_inflation': 'level',
            'epu_index': 'log_diff',
            'exchange_rate': 'log_diff',
        }
        
        # All conflict variables get log1p_diff
        conflict_cols = [col for col in df.columns if any(
            col.startswith(prefix) for prefix in ['ged_', 'battle_', 'ucdp_']
        )]
        for col in conflict_cols:
            transformation_spec[col] = 'log1p_diff'
    
    transformed = pd.DataFrame(index=df.index)
    applied = {}
    
    for col in df.columns:
        if col not in transformation_spec:
            continue
        
        trans = transformation_spec[col]
        series = df[col]
        
        if trans == 'level':
            transformed[col] = series
            applied[col] = 'level'
        
        elif trans == 'diff':
            transformed[col] = series.diff()
            applied[col] = 'diff'
        
        elif trans == 'log':
            if (series <= 0).any():
                raise ValueError(f"Cannot apply log to {col}: contains non-positive values")
            transformed[col] = np.log(series)
            applied[col] = 'log'
        
        elif trans == 'log_diff':
            if (series <= 0).any():
                raise ValueError(f"Cannot apply log_diff to {col}: contains non-positive values")
            transformed[col] = np.log(series).diff()
            applied[col] = 'log_diff'
        
        elif trans == 'log1p_diff':
            # log1p handles zeros gracefully
            transformed[col] = np.log1p(series).diff()
            applied[col] = 'log1p_diff'
        
        else:
            raise ValueError(f"Unknown transformation: {trans}")
    
    # Drop NaN rows created by differencing
    transformed = transformed.dropna()
    
    return transformed, applied


def validate_transformations(
    transformed_df: pd.DataFrame,
    transformation_dict: Dict[str, str],
    alpha: float = 0.05
) -> pd.DataFrame:
    """
    Validate that transformations achieved stationarity.
    
    Args:
        transformed_df: DataFrame with transformed series
        transformation_dict: Dictionary of applied transformations
        alpha: Significance level for tests
    
    Returns:
        DataFrame summarizing stationarity test results
    """
    results = []
    
    for col in transformed_df.columns:
        series = transformed_df[col].dropna()
        test_result = test_stationarity(series, alpha=alpha, verbose=False)
        
        results.append({
            'variable': col,
            'transformation': transformation_dict.get(col, 'unknown'),
            'n_obs': test_result['n_obs'],
            'adf_pvalue': test_result['adf_pvalue'],
            'adf_stationary': test_result['adf_stationary'],
            'kpss_pvalue': test_result['kpss_pvalue'],
            'kpss_stationary': test_result['kpss_stationary'],
            'is_stationary': test_result['is_stationary']
        })
    
    return pd.DataFrame(results)


def create_train_test_split(
    df: pd.DataFrame,
    test_size: Union[int, float] = 0.2,
    return_indices: bool = False
) -> Union[Tuple[pd.DataFrame, pd.DataFrame], 
           Tuple[pd.DataFrame, pd.DataFrame, pd.Index, pd.Index]]:
    """
    Split time series data into train and test sets (temporal order preserved).
    
    Args:
        df: DataFrame with time series data
        test_size: If int, number of observations for test set
                  If float, proportion of observations for test set
        return_indices: If True, also return train and test indices
    
    Returns:
        (train_df, test_df) or (train_df, test_df, train_idx, test_idx)
    """
    n = len(df)
    
    if isinstance(test_size, float):
        n_test = int(n * test_size)
    else:
        n_test = test_size
    
    n_train = n - n_test
    
    # Ensure we have enough data
    if n_train < 20:
        raise ValueError(f"Training set too small: {n_train} observations")
    if n_test < 10:
        raise ValueError(f"Test set too small: {n_test} observations")
    
    train = df.iloc[:n_train]
    test = df.iloc[n_train:]
    
    if return_indices:
        return train, test, train.index, test.index
    
    return train, test


def inverse_transform(
    transformed_series: pd.Series,
    original_series: pd.Series,
    transformation: str
) -> pd.Series:
    """
    Reverse a transformation to get back to original scale.
    
    Args:
        transformed_series: Transformed time series
        original_series: Original series (needed for cumsum operations)
        transformation: Type of transformation applied
    
    Returns:
        Series in original scale
    """
    if transformation == 'level':
        return transformed_series
    
    elif transformation == 'diff':
        # Cumulative sum starting from last known value
        return original_series.iloc[-1] + transformed_series.cumsum()
    
    elif transformation == 'log':
        return np.exp(transformed_series)
    
    elif transformation == 'log_diff':
        # Convert log differences back to levels
        log_levels = np.log(original_series.iloc[-1]) + transformed_series.cumsum()
        return np.exp(log_levels)
    
    elif transformation == 'log1p_diff':
        # Convert log1p differences back to levels
        log_levels = np.log1p(original_series.iloc[-1]) + transformed_series.cumsum()
        return np.expm1(log_levels)
    
    else:
        raise ValueError(f"Unknown transformation: {transformation}")


def save_transformed_data(
    df: pd.DataFrame,
    transformation_dict: Dict[str, str],
    output_dir: Union[str, Path] = 'data/processed',
    filename: str = 'transformed_data.csv'
) -> Path:
    """
    Save transformed data and transformation metadata.
    
    Args:
        df: Transformed DataFrame
        transformation_dict: Dictionary of applied transformations
        output_dir: Output directory
        filename: Output filename
    
    Returns:
        Path to saved file
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save data
    output_path = output_dir / filename
    df.to_csv(output_path)
    
    # Save transformation metadata
    meta_path = output_dir / filename.replace('.csv', '_transformations.csv')
    meta_df = pd.DataFrame([
        {'variable': k, 'transformation': v} 
        for k, v in transformation_dict.items()
    ])
    meta_df.to_csv(meta_path, index=False)
    
    print(f"Saved transformed data to: {output_path}")
    print(f"Saved transformation metadata to: {meta_path}")
    
    return output_path


# =============================================================================
# Main workflow function
# =============================================================================

def transform_and_validate(
    input_filepath: Union[str, Path] = 'data/processed/claims_with_conflicts.csv',
    output_dir: Union[str, Path] = 'data/processed',
    test_size: float = 0.2,
    alpha: float = 0.05,
    save: bool = True
) -> Dict[str, any]:
    """
    Complete transformation pipeline: load, transform, validate, split, save.
    
    Args:
        input_filepath: Path to raw data
        output_dir: Directory for transformed data
        test_size: Proportion/number of observations for test set
        alpha: Significance level for stationarity tests
        save: Whether to save transformed data
    
    Returns:
        Dictionary with transformed data, splits, and validation results
    """
    print("=" * 80)
    print("TIME SERIES TRANSFORMATION PIPELINE")
    print("=" * 80)
    
    # 1. Load data
    print("\n1. Loading data...")
    df = load_processed_data(input_filepath)
    print(f"   Loaded {len(df)} observations with {len(df.columns)} variables")
    print(f"   Date range: {df.index.min()} to {df.index.max()}")
    
    # 2. Apply transformations
    print("\n2. Applying transformations...")
    transformed_df, transformation_dict = apply_transformations(df)
    print(f"   Transformed data shape: {transformed_df.shape}")
    print(f"   Observations after differencing: {len(transformed_df)}")
    
    # 3. Validate stationarity
    print("\n3. Validating stationarity...")
    validation_results = validate_transformations(transformed_df, transformation_dict, alpha=alpha)
    n_stationary = validation_results['is_stationary'].sum()
    n_total = len(validation_results)
    print(f"   Stationary series: {n_stationary}/{n_total}")
    
    if n_stationary < n_total:
        print("\n   WARNING: Some series remain non-stationary:")
        non_stationary = validation_results[~validation_results['is_stationary']]
        print(non_stationary[['variable', 'transformation', 'adf_pvalue', 'kpss_pvalue']])
    
    # 4. Train/test split
    print(f"\n4. Creating train/test split (test_size={test_size})...")
    train_df, test_df = create_train_test_split(transformed_df, test_size=test_size)
    print(f"   Train: {len(train_df)} observations ({train_df.index.min()} to {train_df.index.max()})")
    print(f"   Test:  {len(test_df)} observations ({test_df.index.min()} to {test_df.index.max()})")
    
    # 5. Save
    if save:
        print("\n5. Saving results...")
        save_transformed_data(transformed_df, transformation_dict, output_dir)
        
        # Save train/test splits
        train_path = Path(output_dir) / 'train_data.csv'
        test_path = Path(output_dir) / 'test_data.csv'
        train_df.to_csv(train_path)
        test_df.to_csv(test_path)
        print(f"   Saved train data to: {train_path}")
        print(f"   Saved test data to: {test_path}")
    
    print("\n" + "=" * 80)
    print("TRANSFORMATION PIPELINE COMPLETE")
    print("=" * 80)
    
    return {
        'original': df,
        'transformed': transformed_df,
        'train': train_df,
        'test': test_df,
        'transformations': transformation_dict,
        'validation': validation_results
    }


if __name__ == '__main__':
    # Run the complete pipeline
    results = transform_and_validate(
        input_filepath='data/processed/claims_with_conflicts.csv',
        output_dir='data/processed',
        test_size=0.2,
        save=True
    )
    
    # Display validation results
    print("\n" + "=" * 80)
    print("STATIONARITY VALIDATION SUMMARY")
    print("=" * 80)
    print(results['validation'].to_string())
