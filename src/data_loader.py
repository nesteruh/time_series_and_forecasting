import pandas as pd
from pathlib import Path
from typing import Optional, Union, Dict


def load_asylum_claims(
    filepath: Union[str, Path],
    sheet_name: str = "Data_Asy_D01",
    aggregate: bool = True
) -> pd.DataFrame:
    """Load asylum claims data from Excel file."""
    df = pd.read_excel(filepath, sheet_name=sheet_name, header=1)

    if aggregate:
        return aggregate_asylum_claims(df)
    
    return df


def aggregate_asylum_claims(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate asylum claims to quarterly totals."""
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower()
    
    year_col = None
    quarter_col = None
    claims_col = None
    
    for col in df.columns:
        col_lower = col.lower()
        if col_lower == 'year':
            year_col = col
        elif col_lower == 'quarter':
            quarter_col = col
        elif col_lower == 'claims':
            claims_col = col
    
    if year_col is None or quarter_col is None or claims_col is None:
        raise ValueError(
            f"Could not find required columns. Found: {df.columns.tolist()}\n"
            f"Detected: year={year_col}, quarter={quarter_col}, claims={claims_col}"
        )
    
    # Convert claims to numeric (handle any non-numeric values)
    df[claims_col] = pd.to_numeric(df[claims_col], errors='coerce')
    
    # Group by year and quarter to get total claims
    df_agg = df.groupby([year_col, quarter_col])[claims_col].sum().reset_index()
    df_agg.columns = ['year', 'quarter', 'claims']
    
    # Parse the quarter column (format: "2001 Q1")
    # Extract quarter number from strings like "2001 Q1"
    df_agg['quarter_num'] = df_agg['quarter'].str.extract(r'Q(\d)').astype(int)
    
    # Create proper datetime index
    df_agg['date'] = pd.to_datetime(
        df_agg['year'].astype(str) + '-' + 
        ((df_agg['quarter_num'] - 1) * 3 + 1).astype(str) + '-01'
    )
    
    # Set date as index and keep only claims
    df_agg = df_agg.set_index('date')[['claims']].sort_index()
    
    # Set frequency to quarterly start
    df_agg.index = pd.DatetimeIndex(df_agg.index, freq='QS')
    
    return df_agg


def load_uk_gdp(filepath: Union[str, Path]) -> pd.DataFrame:
    """Load UK nominal GDP data."""
    df = pd.read_csv(filepath)
    df = df.set_index('observation_date')
    df = df.sort_index()
    df.index = pd.DatetimeIndex(df.index, freq='QS')
    
    return df


def load_unemployment_rate(filepath: Union[str, Path]) -> pd.DataFrame:
    """Load UK unemployment rate data from ONS CSV file."""
    df = pd.read_csv(filepath, header=181, skipfooter=655, engine='python')
    df.columns = ["date", "unemployment_rate"]
    df['date'] = pd.PeriodIndex(df['date'].str.replace(' ', ''), freq='Q').to_timestamp()
    df = df.set_index('date').sort_index()
    df.index = pd.DatetimeIndex(df.index, freq='QS')
    return df


def load_cpih_inflation(filepath: Union[str, Path]) -> pd.DataFrame:
    """Load UK CPIH inflation rate (%) from ONS CSV file."""
    df = pd.read_csv(filepath, skiprows=8, header=None, names=['date', 'cpih_inflation'])
    df = df[df['date'].str.match(r'^\d{4}\s*Q\d$', na=False)].copy()
    df['date'] = pd.PeriodIndex(df['date'].str.replace(' ', ''), freq='Q').to_timestamp()
    df['cpih_inflation'] = pd.to_numeric(df['cpih_inflation'], errors='coerce')
    df = df.set_index('date').sort_index()
    df.index = pd.DatetimeIndex(df.index, freq='QS')
    return df


def load_epu_index(filepath: Union[str, Path]) -> pd.DataFrame:
    """Load UK Economic Policy Uncertainty Index (monthly to quarterly mean)."""
    df = pd.read_csv(filepath, parse_dates=['observation_date'], index_col='observation_date')
    df.columns = ['epu_index']
    df = df.resample('QS').mean()
    df.index = pd.DatetimeIndex(df.index, freq='QS')
    return df


def load_exchange_rate(filepath: Union[str, Path]) -> pd.DataFrame:
    """Load UK Broad Effective Exchange Rate (monthly to quarterly mean)."""
    df = pd.read_csv(filepath, parse_dates=['observation_date'], index_col='observation_date')
    df.columns = ['exchange_rate']
    df = df.resample('QS').mean()
    df.index = pd.DatetimeIndex(df.index, freq='QS')
    return df


def merge_quarterly_data(
    dataframes: Dict[str, pd.DataFrame],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    how: str = 'inner'
) -> pd.DataFrame:
    """Merge multiple quarterly time series DataFrames."""
    # Start with the first DataFrame
    names = list(dataframes.keys())
    result = dataframes[names[0]].copy()
    
    # Rename column if it's not already named
    if len(result.columns) == 1:
        result.columns = [names[0]]
    
    # Merge remaining DataFrames
    for name in names[1:]:
        df = dataframes[name].copy()
        if len(df.columns) == 1:
            df.columns = [name]
        result = result.join(df, how=how)
    
    # Filter by date range
    if start_date:
        result = result[result.index >= start_date]
    if end_date:
        result = result[result.index <= end_date]
    
    print(f"Merged data: {len(result)} observations, {len(result.columns)} variables")
    print(f"Date range: {result.index.min()} to {result.index.max()}")
    print(f"Missing values:\n{result.isnull().sum()}")
    
    return result


def save_processed_data(
    df: pd.DataFrame,
    filename: str,
    filepath: Union[str, Path] = '../data/processed'
) -> Path:
    """Save processed data to CSV."""
    filepath = Path(filepath)
    filepath.mkdir(parents=True, exist_ok=True)
    
    output_path = filepath / f"{filename}.csv"
    df.to_csv(output_path)
    return output_path


# =====================================================================
# CONFLICT DATA PROCESSING FUNCTIONS
# =====================================================================

def process_battle_deaths_quarterly(
    df: pd.DataFrame,
    start_year: int = 2001
) -> pd.DataFrame:
    """
    Aggregate battle deaths to quarterly level.
    
    Returns:
        - total_deaths: Sum of best estimates
        - num_battles: Count of battle events
        - avg_deaths_per_battle: Average deaths per battle
    """
    df = df[df['year'] >= start_year].copy()
    
    # Create quarter column from year
    df['quarter'] = 1  # Default to Q1
    df['date'] = pd.to_datetime(df['year'].astype(str) + '-01-01')
    
    # Group by year and create quarterly data (simple: distribute across 4 quarters)
    # For battle deaths, we'll aggregate by year then map to quarters
    yearly = df.groupby('year').agg({
        'bd_best': 'sum',
        'bd_low': 'sum',
        'bd_high': 'sum'
    }).reset_index()
    
    # Create quarterly data by repeating each year 4 times with equal distribution
    quarterly_data = []
    for _, row in yearly.iterrows():
        year = int(row['year'])
        for q in range(1, 5):
            date = pd.to_datetime(f"{year}-{(q-1)*3 + 1:02d}-01")
            quarterly_data.append({
                'date': date,
                'battle_deaths': row['bd_best'] / 4,  # Distribute evenly
                'battle_deaths_low': row['bd_low'] / 4,
                'battle_deaths_high': row['bd_high'] / 4
            })
    
    result = pd.DataFrame(quarterly_data)
    result = result.set_index('date')
    result.index = pd.DatetimeIndex(result.index, freq='QS')
    
    return result


def process_ged_events_quarterly(
    df: pd.DataFrame,
    start_year: int = 2001
) -> pd.DataFrame:
    """
    Aggregate GED events to quarterly level.
    
    Returns:
        - total_deaths: Sum of best estimates
        - num_events: Count of events
        - deaths_a: Sum of deaths to side A
        - deaths_b: Sum of deaths to side B
        - deaths_civilians: Sum of civilian deaths
    """
    df = df[df['year'] >= start_year].copy()
    
    # Convert date columns to datetime
    df['date_start'] = pd.to_datetime(df['date_start'], errors='coerce')
    
    # Create quarterly period
    df['quarter'] = df['date_start'].dt.to_period('Q')
    
    # Aggregate by quarter
    quarterly = df.groupby('quarter').agg({
        'best': 'sum',  # Total deaths
        'low': 'sum',
        'high': 'sum',
        'deaths_a': 'sum',
        'deaths_b': 'sum',
        'deaths_civilians': 'sum',
        'id': 'count'  # Count of events
    }).reset_index()
    
    quarterly.columns = ['quarter', 'ged_deaths', 'ged_deaths_low', 'ged_deaths_high',
                         'ged_deaths_a', 'ged_deaths_b', 'ged_deaths_civilians', 'ged_num_events']
    
    # Convert period to timestamp for compatibility
    quarterly['date'] = quarterly['quarter'].dt.to_timestamp()
    quarterly = quarterly.set_index('date').drop('quarter', axis=1)
    quarterly.index = pd.DatetimeIndex(quarterly.index, freq='QS')
    
    return quarterly


def process_ucdp_prio_quarterly(
    df: pd.DataFrame,
    start_year: int = 2001
) -> pd.DataFrame:
    """
    Aggregate UCDP PRIO conflict data to quarterly level.
    
    Returns:
        - num_conflicts: Count of active conflicts
        - total_intensity: Sum of intensity levels
        - total_cum_intensity: Sum of cumulative intensity
    """
    df = df[df['year'] >= start_year].copy()
    
    # Create quarterly period
    df['quarter'] = ((df['year'] - df['year'].min()) * 4 + 1)
    df['date'] = pd.to_datetime(df['year'].astype(str) + '-01-01')
    
    # Aggregate by year (will expand to quarters)
    yearly = df.groupby('year').agg({
        'conflict_id': 'count',  # Number of conflicts
        'intensity_level': 'sum',
        'cumulative_intensity': 'sum'
    }).reset_index()
    
    # Create quarterly data
    quarterly_data = []
    for _, row in yearly.iterrows():
        year = int(row['year'])
        for q in range(1, 5):
            date = pd.to_datetime(f"{year}-{(q-1)*3 + 1:02d}-01")
            quarterly_data.append({
                'date': date,
                'ucdp_num_conflicts': row['conflict_id'] / 4,
                'ucdp_intensity': row['intensity_level'] / 4,
                'ucdp_cum_intensity': row['cumulative_intensity'] / 4
            })
    
    result = pd.DataFrame(quarterly_data)
    result = result.set_index('date')
    result.index = pd.DatetimeIndex(result.index, freq='QS')
    
    return result


def aggregate_conflict_data(
    battle_deaths_df: pd.DataFrame,
    ged_events_df: pd.DataFrame,
    ucdp_prio_df: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> pd.DataFrame:
    """
    Merge all quarterly conflict data into single DataFrame.
    
    Args:
        battle_deaths_df: Quarterly battle deaths data
        ged_events_df: Quarterly GED events data
        ucdp_prio_df: Quarterly UCDP PRIO data
        start_date: Start date for filtering (optional)
        end_date: End date for filtering (optional)
    
    Returns:
        Merged DataFrame with all conflict variables
    """
    # Start with GED events as it has the most complete coverage
    result = ged_events_df.copy()
    
    # Join battle deaths
    result = result.join(battle_deaths_df, how='left')
    
    # Join UCDP PRIO
    result = result.join(ucdp_prio_df, how='left')
    
    # Filter by date range
    if start_date:
        result = result[result.index >= start_date]
    if end_date:
        result = result[result.index <= end_date]
    
    # Fill missing values with forward fill then backward fill
    result = result.ffill().bfill().fillna(0)
    
    print(f"Aggregated conflict data: {len(result)} observations, {len(result.columns)} variables")
    print(f"Date range: {result.index.min()} to {result.index.max()}")
    print(f"Missing values:\n{result.isnull().sum()}")
    
    return result


def simplify_conflict_data(
    conflict_df: pd.DataFrame,
    keep_columns: Optional[list] = None
) -> pd.DataFrame:
    """
    Simplify conflict data by keeping only non-redundant variables.
    
    Default keeps:
    - battle_deaths: Organized warfare indicator
    - ged_num_events: Conflict frequency indicator
    - ucdp_num_conflicts: Active conflicts count
    
    Args:
        conflict_df: Full conflict dataframe
        keep_columns: List of columns to keep. If None, uses default.
    
    Returns:
        Simplified dataframe with only selected conflict variables
    """
    if keep_columns is None:
        keep_columns = ['battle_deaths', 'ged_num_events', 'ucdp_num_conflicts']
    
    # Keep only the specified columns that exist
    available = [col for col in keep_columns if col in conflict_df.columns]
    missing = [col for col in keep_columns if col not in conflict_df.columns]
    
    if missing:
        print(f"Warning: These columns not found: {missing}")
    
    result = conflict_df[available].copy()
    
    print(f"Simplified conflict data to {len(result.columns)} variables:")
    print(f"Columns: {available}")
    
    return result
