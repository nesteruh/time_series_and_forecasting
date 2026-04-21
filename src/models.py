"""
Time Series Forecasting Models

This module provides benchmark and advanced models for time series forecasting,
along with evaluation utilities and cross-validation schemes.

Benchmark Models:
- Mean (constant mean forecast)
- Random Walk (no-change forecast)
- Random Walk with Drift (linear trend)
- Seasonal Random Walk (naive seasonal)
- ARIMA (autoregressive integrated moving average)

Evaluation:
- Rolling and Expanding window cross-validation
- RMSFE, MAFE, and directional accuracy metrics
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional, Union
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.arima.model import ARIMA
import warnings

warnings.filterwarnings('ignore')


# =============================================================================
# BENCHMARK MODELS
# =============================================================================

class MeanModel:
    """
    Mean (Constant) Model: y_{t+h|t} = mean(y_1, ..., y_t)
    
    Suitable for mean-reverting stationary series with no trend or seasonality.
    """
    def __init__(self):
        self.mean = None
        self.name = "Mean"
    
    def fit(self, y: pd.Series):
        """Fit model by computing sample mean."""
        self.mean = y.mean()
        return self
    
    def forecast(self, h: int = 1) -> np.ndarray:
        """Forecast h steps ahead (constant forecast)."""
        return np.full(h, self.mean)
    
    def predict_one_step(self) -> float:
        """One-step ahead forecast."""
        return self.mean


class RandomWalkModel:
    """
    Random Walk (No-Change) Model: y_{t+h|t} = y_t
    
    Suitable for non-stationary series with stochastic trend.
    Implies: Delta y = 0 (no expected change)
    """
    def __init__(self):
        self.last_value = None
        self.name = "Random Walk"
    
    def fit(self, y: pd.Series):
        """Fit model by storing last observation."""
        self.last_value = y.iloc[-1]
        return self
    
    def forecast(self, h: int = 1) -> np.ndarray:
        """Forecast h steps ahead (flat forecast)."""
        return np.full(h, self.last_value)
    
    def predict_one_step(self) -> float:
        """One-step ahead forecast."""
        return self.last_value


class RandomWalkDriftModel:
    """
    Random Walk with Drift: y_{t+h|t} = y_t + h * c
    where c = (y_T - y_1) / (T-1) is the average change.
    
    Suitable for series with linear trend.
    """
    def __init__(self):
        self.last_value = None
        self.drift = None
        self.name = "RW with Drift"
    
    def fit(self, y: pd.Series):
        """Fit model by computing drift."""
        self.last_value = y.iloc[-1]
        self.drift = (y.iloc[-1] - y.iloc[0]) / (len(y) - 1)
        return self
    
    def forecast(self, h: int = 1) -> np.ndarray:
        """Forecast h steps ahead with drift."""
        return np.array([self.last_value + (i+1) * self.drift for i in range(h)])
    
    def predict_one_step(self) -> float:
        """One-step ahead forecast."""
        return self.last_value + self.drift


class SeasonalRandomWalkModel:
    """
    Seasonal Random Walk: y_{t+h|t} = y_{t+h-s}
    
    Uses the value from the same season last year as forecast.
    Suitable for series with strong seasonality.
    """
    def __init__(self, seasonal_period: int = 4):
        self.s = seasonal_period
        self.history = None
        self.name = f"Seasonal RW (s={seasonal_period})"
    
    def fit(self, y: pd.Series):
        """Store the last s observations for seasonal forecasting."""
        self.history = y.iloc[-self.s:].values
        return self
    
    def forecast(self, h: int = 1) -> np.ndarray:
        """Forecast h steps ahead using seasonal naive method."""
        forecasts = []
        for i in range(h):
            idx = i % self.s
            forecasts.append(self.history[idx])
        return np.array(forecasts)
    
    def predict_one_step(self) -> float:
        """One-step ahead forecast (last year same quarter)."""
        return self.history[0]


class ARIMAModel:
    """
    ARIMA(p, d, q) Model
    
    Autoregressive Integrated Moving Average.
    Parameters p, d, q can be specified or selected via AIC/BIC grid search.
    """
    def __init__(self, order: Tuple[int, int, int] = (1, 0, 0), 
                 trend: str = 'c'):
        """
        Args:
            order: (p, d, q) tuple
            trend: 'n' (no trend), 'c' (constant), 't' (linear trend), 'ct' (both)
        """
        self.order = order
        self.trend = trend
        self.model = None
        self.fitted = None
        self.name = f"ARIMA{order}"
    
    def fit(self, y: pd.Series):
        """Fit ARIMA model."""
        self.model = ARIMA(y, order=self.order, trend=self.trend)
        self.fitted = self.model.fit()
        return self
    
    def forecast(self, h: int = 1) -> np.ndarray:
        """Forecast h steps ahead."""
        return self.fitted.forecast(steps=h).values
    
    def predict_one_step(self) -> float:
        """One-step ahead forecast."""
        return self.fitted.forecast(steps=1).iloc[0]
    
    def get_aic(self) -> float:
        """Return AIC of fitted model."""
        return self.fitted.aic
    
    def get_bic(self) -> float:
        """Return BIC of fitted model."""
        return self.fitted.bic
    
    def summary(self):
        """Return model summary."""
        return self.fitted.summary()


class SARIMAModel:
    """
    SARIMA(p, d, q)(P, D, Q)[s] Model
    
    Seasonal ARIMA with both regular and seasonal components.
    """
    def __init__(self, order: Tuple[int, int, int] = (1, 0, 0),
                 seasonal_order: Tuple[int, int, int, int] = (1, 0, 0, 4),
                 trend: str = 'c'):
        """
        Args:
            order: (p, d, q) tuple
            seasonal_order: (P, D, Q, s) tuple
            trend: 'n', 'c', 't', or 'ct'
        """
        self.order = order
        self.seasonal_order = seasonal_order
        self.trend = trend
        self.model = None
        self.fitted = None
        p, d, q = order
        P, D, Q, s = seasonal_order
        self.name = f"SARIMA({p},{d},{q})({P},{D},{Q})[{s}]"
    
    def fit(self, y: pd.Series):
        """Fit SARIMA model."""
        self.model = SARIMAX(y, order=self.order, 
                             seasonal_order=self.seasonal_order,
                             trend=self.trend)
        self.fitted = self.model.fit(disp=False)
        return self
    
    def forecast(self, h: int = 1) -> np.ndarray:
        """Forecast h steps ahead."""
        return self.fitted.forecast(steps=h).values
    
    def predict_one_step(self) -> float:
        """One-step ahead forecast."""
        return self.fitted.forecast(steps=1).iloc[0]
    
    def get_aic(self) -> float:
        """Return AIC of fitted model."""
        return self.fitted.aic
    
    def get_bic(self) -> float:
        """Return BIC of fitted model."""
        return self.fitted.bic
    
    def summary(self):
        """Return model summary."""
        return self.fitted.summary()


# =============================================================================
# MODEL SELECTION
# =============================================================================

def select_arima_order(y: pd.Series, 
                       max_p: int = 4, 
                       max_q: int = 4,
                       d: int = 0,
                       criterion: str = 'aic') -> Tuple[Tuple[int, int, int], float]:
    """
    Select best ARIMA order via grid search.
    
    Args:
        y: Time series (should be stationary if d=0)
        max_p: Maximum AR order
        max_q: Maximum MA order
        d: Differencing order (typically 0 for pre-transformed data)
        criterion: 'aic' or 'bic'
    
    Returns:
        Tuple of (best_order, best_criterion_value, results_df)
    """
    best_order = (0, d, 0)
    best_criterion = np.inf
    results = []
    
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            if p == 0 and q == 0:
                continue
            try:
                model = ARIMA(y, order=(p, d, q), trend='c')
                fitted = model.fit()
                crit_value = fitted.aic if criterion == 'aic' else fitted.bic
                results.append({'p': p, 'd': d, 'q': q, criterion: crit_value})
                
                if crit_value < best_criterion:
                    best_criterion = crit_value
                    best_order = (p, d, q)
            except:
                continue
    
    return best_order, best_criterion, pd.DataFrame(results)


def select_sarima_order(y: pd.Series,
                        max_p: int = 2,
                        max_q: int = 2,
                        max_P: int = 1,
                        max_Q: int = 1,
                        d: int = 0,
                        D: int = 0,
                        s: int = 4,
                        criterion: str = 'aic') -> Tuple[Tuple, Tuple, float]:
    """
    Select best SARIMA order via grid search.
    
    Args:
        y: Time series
        max_p, max_q: Max non-seasonal orders
        max_P, max_Q: Max seasonal orders
        d, D: Differencing orders
        s: Seasonal period
        criterion: 'aic' or 'bic'
    
    Returns:
        Tuple of (best_order, best_seasonal_order, best_criterion_value, results_df)
    """
    best_order = (1, d, 0)
    best_seasonal = (0, D, 0, s)
    best_criterion = np.inf
    results = []
    
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            for P in range(max_P + 1):
                for Q in range(max_Q + 1):
                    if p == 0 and q == 0 and P == 0 and Q == 0:
                        continue
                    try:
                        order = (p, d, q)
                        seasonal = (P, D, Q, s)
                        model = SARIMAX(y, order=order, seasonal_order=seasonal, trend='c')
                        fitted = model.fit(disp=False)
                        crit_value = fitted.aic if criterion == 'aic' else fitted.bic
                        
                        results.append({
                            'p': p, 'd': d, 'q': q,
                            'P': P, 'D': D, 'Q': Q, 's': s,
                            criterion: crit_value
                        })
                        
                        if crit_value < best_criterion:
                            best_criterion = crit_value
                            best_order = order
                            best_seasonal = seasonal
                    except:
                        continue
    
    return best_order, best_seasonal, best_criterion, pd.DataFrame(results)


# =============================================================================
# CROSS-VALIDATION SCHEMES
# =============================================================================

def expanding_window_cv(y: pd.Series,
                        model_class,
                        model_kwargs: dict,
                        initial_train_size: int,
                        h: int = 1) -> Dict:
    """
    Expanding window (recursive) cross-validation for 1-step ahead forecasts.
    
    The training set grows by one observation at each step.
    
    Args:
        y: Full time series
        model_class: Model class (e.g., ARIMAModel, RandomWalkModel)
        model_kwargs: Arguments to pass to model constructor
        initial_train_size: Initial training set size
        h: Forecast horizon (default=1 for 1-step ahead)
    
    Returns:
        Dictionary with forecasts, actuals, errors, and dates
    """
    n = len(y)
    forecasts = []
    actuals = []
    dates = []
    
    for t in range(initial_train_size, n):
        # Training data up to time t
        train = y.iloc[:t]
        
        # Actual value at time t
        actual = y.iloc[t]
        
        # Fit model and forecast
        model = model_class(**model_kwargs)
        model.fit(train)
        pred = model.predict_one_step()
        
        forecasts.append(pred)
        actuals.append(actual)
        dates.append(y.index[t])
    
    forecasts = np.array(forecasts)
    actuals = np.array(actuals)
    errors = actuals - forecasts
    
    return {
        'forecasts': forecasts,
        'actuals': actuals,
        'errors': errors,
        'dates': dates,
        'model_name': model_class(**model_kwargs).name
    }


def rolling_window_cv(y: pd.Series,
                      model_class,
                      model_kwargs: dict,
                      window_size: int,
                      h: int = 1) -> Dict:
    """
    Rolling (fixed) window cross-validation for 1-step ahead forecasts.
    
    The training window stays fixed in size, dropping oldest observations.
    
    Args:
        y: Full time series
        model_class: Model class
        model_kwargs: Arguments to pass to model constructor
        window_size: Fixed training window size
        h: Forecast horizon (default=1)
    
    Returns:
        Dictionary with forecasts, actuals, errors, and dates
    """
    n = len(y)
    forecasts = []
    actuals = []
    dates = []
    
    for t in range(window_size, n):
        # Rolling window: observations from t-window_size to t-1
        train = y.iloc[t-window_size:t]
        
        # Actual value at time t
        actual = y.iloc[t]
        
        # Fit model and forecast
        model = model_class(**model_kwargs)
        model.fit(train)
        pred = model.predict_one_step()
        
        forecasts.append(pred)
        actuals.append(actual)
        dates.append(y.index[t])
    
    forecasts = np.array(forecasts)
    actuals = np.array(actuals)
    errors = actuals - forecasts
    
    return {
        'forecasts': forecasts,
        'actuals': actuals,
        'errors': errors,
        'dates': dates,
        'model_name': model_class(**model_kwargs).name
    }


# =============================================================================
# EVALUATION METRICS
# =============================================================================

def rmsfe(errors: np.ndarray) -> float:
    """Root Mean Squared Forecast Error."""
    return np.sqrt(np.mean(errors**2))


def mafe(errors: np.ndarray) -> float:
    """Mean Absolute Forecast Error."""
    return np.mean(np.abs(errors))


def mfe(errors: np.ndarray) -> float:
    """Mean Forecast Error (bias)."""
    return np.mean(errors)


def directional_accuracy(actuals: np.ndarray, forecasts: np.ndarray) -> float:
    """
    Directional Accuracy: proportion of correct direction predictions.
    
    For differenced data, checks if forecast and actual have same sign.
    """
    correct = np.sum(np.sign(actuals) == np.sign(forecasts))
    return correct / len(actuals)


def evaluate_forecasts(results: Dict) -> Dict:
    """
    Compute all evaluation metrics for forecast results.
    
    Args:
        results: Dictionary from CV function containing forecasts, actuals, errors
    
    Returns:
        Dictionary with all metrics
    """
    errors = results['errors']
    actuals = results['actuals']
    forecasts = results['forecasts']
    
    return {
        'model': results['model_name'],
        'RMSFE': rmsfe(errors),
        'MAFE': mafe(errors),
        'MFE (Bias)': mfe(errors),
        'Directional Accuracy': directional_accuracy(actuals, forecasts),
        'n_forecasts': len(errors)
    }


def compare_models(results_list: List[Dict]) -> pd.DataFrame:
    """
    Compare multiple models based on evaluation metrics.
    
    Args:
        results_list: List of result dictionaries from CV functions
    
    Returns:
        DataFrame with comparison metrics
    """
    comparisons = []
    for results in results_list:
        metrics = evaluate_forecasts(results)
        comparisons.append(metrics)
    
    df = pd.DataFrame(comparisons)
    df = df.set_index('model')
    
    # Add relative metrics (vs best)
    df['RMSFE_rel'] = df['RMSFE'] / df['RMSFE'].min()
    df['MAFE_rel'] = df['MAFE'] / df['MAFE'].min()
    
    return df.sort_values('RMSFE')


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def inverse_log_diff(forecasts: np.ndarray, 
                     last_level: float) -> np.ndarray:
    """
    Convert log-differenced forecasts back to levels.
    
    If y_t = log(Y_t), then:
    - forecast is Delta y_{t+1} = y_{t+1} - y_t
    - Y_{t+1} = exp(y_t + Delta y_{t+1}) = Y_t * exp(Delta y_{t+1})
    
    Args:
        forecasts: Array of log-diff forecasts
        last_level: Last observed level value (Y_T, not log)
    
    Returns:
        Array of level forecasts
    """
    level_forecasts = []
    current_level = last_level
    
    for fc in forecasts:
        current_level = current_level * np.exp(fc)
        level_forecasts.append(current_level)
    
    return np.array(level_forecasts)


def create_forecast_df(results: Dict, 
                       original_levels: Optional[pd.Series] = None) -> pd.DataFrame:
    """
    Create a DataFrame with forecast results for plotting.
    
    Args:
        results: Dictionary from CV function
        original_levels: Optional series with original (non-transformed) values
    
    Returns:
        DataFrame with dates, actuals, forecasts, errors
    """
    df = pd.DataFrame({
        'date': results['dates'],
        'actual': results['actuals'],
        'forecast': results['forecasts'],
        'error': results['errors']
    })
    df = df.set_index('date')
    
    if original_levels is not None:
        df['actual_level'] = original_levels.loc[df.index]
    
    return df


# =============================================================================
# ADVANCED MODELS
# =============================================================================

class SARIMAXModel:
    """
    SARIMAX: SARIMA with exogenous variables.
    
    Combines seasonal ARIMA dynamics with external predictors.
    """
    def __init__(self, order: Tuple[int, int, int] = (1, 0, 0),
                 seasonal_order: Tuple[int, int, int, int] = (1, 0, 0, 4),
                 trend: str = 'c'):
        self.order = order
        self.seasonal_order = seasonal_order
        self.trend = trend
        self.model = None
        self.fitted = None
        self.exog_columns = None
        p, d, q = order
        P, D, Q, s = seasonal_order
        self.name = f"SARIMAX({p},{d},{q})({P},{D},{Q})[{s}]"
    
    def fit(self, y: pd.Series, X: pd.DataFrame = None):
        """Fit SARIMAX model with exogenous variables."""
        self.exog_columns = X.columns.tolist() if X is not None else None
        self.model = SARIMAX(y, exog=X, order=self.order, 
                             seasonal_order=self.seasonal_order,
                             trend=self.trend)
        self.fitted = self.model.fit(disp=False)
        return self
    
    def forecast(self, h: int = 1, X_future: pd.DataFrame = None) -> np.ndarray:
        """Forecast h steps ahead with future exogenous values."""
        return self.fitted.forecast(steps=h, exog=X_future).values
    
    def predict_one_step(self, X_next: pd.DataFrame = None) -> float:
        """One-step ahead forecast."""
        return self.fitted.forecast(steps=1, exog=X_next).iloc[0]
    
    def get_aic(self) -> float:
        return self.fitted.aic
    
    def get_bic(self) -> float:
        return self.fitted.bic
    
    def summary(self):
        return self.fitted.summary()


class VARModel:
    """
    Vector Autoregression (VAR) Model.
    
    Multivariate time series model where each variable depends on its own lags
    and lags of other variables.
    """
    def __init__(self, maxlags: int = 4, ic: str = 'aic'):
        """
        Args:
            maxlags: Maximum lag order to consider
            ic: Information criterion for lag selection ('aic', 'bic', 'hqic')
        """
        self.maxlags = maxlags
        self.ic = ic
        self.model = None
        self.fitted = None
        self.lag_order = None
        self.columns = None
        self.name = "VAR"
    
    def fit(self, data: pd.DataFrame, target_col: str = None):
        """
        Fit VAR model to multivariate data.
        
        Args:
            data: DataFrame with multiple time series columns
            target_col: Name of the target column for extracting forecasts
        """
        from statsmodels.tsa.api import VAR as StatsVAR
        
        self.columns = data.columns.tolist()
        self.target_col = target_col or self.columns[0]
        self.target_idx = self.columns.index(self.target_col)
        
        self.model = StatsVAR(data)
        self.fitted = self.model.fit(maxlags=self.maxlags, ic=self.ic)
        self.lag_order = self.fitted.k_ar
        self.name = f"VAR({self.lag_order})"
        return self
    
    def forecast(self, h: int = 1, data_for_forecast: pd.DataFrame = None) -> np.ndarray:
        """Forecast h steps ahead for target variable."""
        if data_for_forecast is None:
            data_for_forecast = self.fitted.endog
        fc = self.fitted.forecast(data_for_forecast[-self.lag_order:], steps=h)
        return fc[:, self.target_idx]
    
    def predict_one_step(self, data_for_forecast: pd.DataFrame = None) -> float:
        """One-step ahead forecast for target variable."""
        return self.forecast(h=1, data_for_forecast=data_for_forecast)[0]
    
    def summary(self):
        return self.fitted.summary()


class VARXModel:
    """
    VAR-X: VAR with exogenous variables.
    
    Extends VAR by including external predictors.
    """
    def __init__(self, maxlags: int = 4, ic: str = 'aic'):
        self.maxlags = maxlags
        self.ic = ic
        self.model = None
        self.fitted = None
        self.lag_order = None
        self.columns = None
        self.name = "VAR-X"
    
    def fit(self, endog: pd.DataFrame, exog: pd.DataFrame = None, target_col: str = None):
        """
        Fit VAR-X model.
        
        Args:
            endog: Endogenous variables DataFrame
            exog: Exogenous variables DataFrame
            target_col: Target column name
        """
        from statsmodels.tsa.api import VAR as StatsVAR
        
        self.columns = endog.columns.tolist()
        self.target_col = target_col or self.columns[0]
        self.target_idx = self.columns.index(self.target_col)
        self.exog = exog
        
        self.model = StatsVAR(endog, exog=exog)
        self.fitted = self.model.fit(maxlags=self.maxlags, ic=self.ic)
        self.lag_order = self.fitted.k_ar
        self.name = f"VAR-X({self.lag_order})"
        return self
    
    def forecast(self, h: int = 1, data_for_forecast: pd.DataFrame = None, 
                 exog_future: pd.DataFrame = None) -> np.ndarray:
        """Forecast h steps ahead."""
        if data_for_forecast is None:
            data_for_forecast = self.fitted.endog
        fc = self.fitted.forecast(data_for_forecast[-self.lag_order:], steps=h, exog_future=exog_future)
        return fc[:, self.target_idx]
    
    def predict_one_step(self, data_for_forecast: pd.DataFrame = None,
                         exog_next: pd.DataFrame = None) -> float:
        """One-step ahead forecast."""
        return self.forecast(h=1, data_for_forecast=data_for_forecast, exog_future=exog_next)[0]


class RandomForestModel:
    """
    Random Forest for Time Series Forecasting.
    
    Uses lagged features of target and exogenous variables.
    """
    def __init__(self, n_estimators: int = 100, max_depth: int = None,
                 min_samples_split: int = 2, n_lags: int = 4, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_lags = n_lags
        self.random_state = random_state
        self.model = None
        self.feature_names = None
        self.name = f"RandomForest(lags={n_lags})"
    
    def _create_lagged_features(self, y: pd.Series, X: pd.DataFrame = None) -> Tuple[pd.DataFrame, pd.Series]:
        """Create lagged features for ML model."""
        df = pd.DataFrame(index=y.index)
        
        # Lagged target
        for lag in range(1, self.n_lags + 1):
            df[f'y_lag{lag}'] = y.shift(lag)
        
        # Lagged exogenous
        if X is not None:
            for col in X.columns:
                for lag in range(1, self.n_lags + 1):
                    df[f'{col}_lag{lag}'] = X[col].shift(lag)
        
        # Drop NaN rows
        valid_idx = df.dropna().index
        df = df.loc[valid_idx]
        y_aligned = y.loc[valid_idx]
        
        return df, y_aligned
    
    def fit(self, y: pd.Series, X: pd.DataFrame = None):
        """Fit Random Forest model."""
        from sklearn.ensemble import RandomForestRegressor
        
        self.y_history = y.copy()
        self.X_history = X.copy() if X is not None else None
        
        features, target = self._create_lagged_features(y, X)
        self.feature_names = features.columns.tolist()
        
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            random_state=self.random_state,
            n_jobs=-1
        )
        self.model.fit(features.values, target.values)
        return self
    
    def _get_last_features(self, y: pd.Series, X: pd.DataFrame = None) -> np.ndarray:
        """Get features for prediction using most recent data."""
        features = []
        for lag in range(1, self.n_lags + 1):
            features.append(y.iloc[-lag])
        
        if X is not None:
            for col in X.columns:
                for lag in range(1, self.n_lags + 1):
                    features.append(X[col].iloc[-lag])
        
        return np.array(features).reshape(1, -1)
    
    def predict_one_step(self, y: pd.Series = None, X: pd.DataFrame = None) -> float:
        """One-step ahead forecast."""
        if y is None:
            y = self.y_history
        if X is None:
            X = self.X_history
        features = self._get_last_features(y, X)
        return self.model.predict(features)[0]
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Return feature importances."""
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)


class XGBoostModel:
    """
    XGBoost for Time Series Forecasting.
    
    Gradient boosting with lagged features.
    """
    def __init__(self, n_estimators: int = 100, max_depth: int = 6,
                 learning_rate: float = 0.1, n_lags: int = 4, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_lags = n_lags
        self.random_state = random_state
        self.model = None
        self.feature_names = None
        self.name = f"XGBoost(lags={n_lags})"
    
    def _create_lagged_features(self, y: pd.Series, X: pd.DataFrame = None) -> Tuple[pd.DataFrame, pd.Series]:
        """Create lagged features for ML model."""
        df = pd.DataFrame(index=y.index)
        
        for lag in range(1, self.n_lags + 1):
            df[f'y_lag{lag}'] = y.shift(lag)
        
        if X is not None:
            for col in X.columns:
                for lag in range(1, self.n_lags + 1):
                    df[f'{col}_lag{lag}'] = X[col].shift(lag)
        
        valid_idx = df.dropna().index
        df = df.loc[valid_idx]
        y_aligned = y.loc[valid_idx]
        
        return df, y_aligned
    
    def fit(self, y: pd.Series, X: pd.DataFrame = None):
        """Fit XGBoost model."""
        try:
            from xgboost import XGBRegressor
        except ImportError:
            raise ImportError("xgboost not installed. Run: pip install xgboost")
        
        self.y_history = y.copy()
        self.X_history = X.copy() if X is not None else None
        
        features, target = self._create_lagged_features(y, X)
        self.feature_names = features.columns.tolist()
        
        self.model = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            verbosity=0
        )
        self.model.fit(features.values, target.values)
        return self
    
    def _get_last_features(self, y: pd.Series, X: pd.DataFrame = None) -> np.ndarray:
        """Get features for prediction."""
        features = []
        for lag in range(1, self.n_lags + 1):
            features.append(y.iloc[-lag])
        
        if X is not None:
            for col in X.columns:
                for lag in range(1, self.n_lags + 1):
                    features.append(X[col].iloc[-lag])
        
        return np.array(features).reshape(1, -1)
    
    def predict_one_step(self, y: pd.Series = None, X: pd.DataFrame = None) -> float:
        """One-step ahead forecast."""
        if y is None:
            y = self.y_history
        if X is None:
            X = self.X_history
        features = self._get_last_features(y, X)
        return self.model.predict(features)[0]
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Return feature importances."""
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)


class LightGBMModel:
    """
    LightGBM for Time Series Forecasting.
    
    Fast gradient boosting with lagged features.
    """
    def __init__(self, n_estimators: int = 100, max_depth: int = -1,
                 learning_rate: float = 0.1, n_lags: int = 4, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_lags = n_lags
        self.random_state = random_state
        self.model = None
        self.feature_names = None
        self.name = f"LightGBM(lags={n_lags})"
    
    def _create_lagged_features(self, y: pd.Series, X: pd.DataFrame = None) -> Tuple[pd.DataFrame, pd.Series]:
        """Create lagged features."""
        df = pd.DataFrame(index=y.index)
        
        for lag in range(1, self.n_lags + 1):
            df[f'y_lag{lag}'] = y.shift(lag)
        
        if X is not None:
            for col in X.columns:
                for lag in range(1, self.n_lags + 1):
                    df[f'{col}_lag{lag}'] = X[col].shift(lag)
        
        valid_idx = df.dropna().index
        df = df.loc[valid_idx]
        y_aligned = y.loc[valid_idx]
        
        return df, y_aligned
    
    def fit(self, y: pd.Series, X: pd.DataFrame = None):
        """Fit LightGBM model."""
        try:
            from lightgbm import LGBMRegressor
        except ImportError:
            raise ImportError("lightgbm not installed. Run: pip install lightgbm")
        
        self.y_history = y.copy()
        self.X_history = X.copy() if X is not None else None
        
        features, target = self._create_lagged_features(y, X)
        self.feature_names = features.columns.tolist()
        
        self.model = LGBMRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            verbosity=-1
        )
        self.model.fit(features.values, target.values)
        return self
    
    def _get_last_features(self, y: pd.Series, X: pd.DataFrame = None) -> np.ndarray:
        """Get features for prediction."""
        features = []
        for lag in range(1, self.n_lags + 1):
            features.append(y.iloc[-lag])
        
        if X is not None:
            for col in X.columns:
                for lag in range(1, self.n_lags + 1):
                    features.append(X[col].iloc[-lag])
        
        return np.array(features).reshape(1, -1)
    
    def predict_one_step(self, y: pd.Series = None, X: pd.DataFrame = None) -> float:
        """One-step ahead forecast."""
        if y is None:
            y = self.y_history
        if X is None:
            X = self.X_history
        features = self._get_last_features(y, X)
        return self.model.predict(features)[0]
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Return feature importances."""
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)


class ProphetModel:
    """
    Facebook Prophet for Time Series Forecasting.
    
    Additive model with trend, seasonality, and holiday effects.
    Works with the original (non-differenced) data.
    """
    def __init__(self, yearly_seasonality: bool = False,
                 weekly_seasonality: bool = False,
                 daily_seasonality: bool = False,
                 seasonality_mode: str = 'additive'):
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.seasonality_mode = seasonality_mode
        self.model = None
        self.name = "Prophet"
    
    def fit(self, y: pd.Series, X: pd.DataFrame = None):
        """
        Fit Prophet model.
        
        Args:
            y: Time series with DatetimeIndex
            X: Optional exogenous regressors
        """
        try:
            from prophet import Prophet
        except ImportError:
            raise ImportError("prophet not installed. Run: pip install prophet")
        
        # Prophet requires 'ds' and 'y' columns
        df = pd.DataFrame({
            'ds': y.index,
            'y': y.values
        })
        
        self.model = Prophet(
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            seasonality_mode=self.seasonality_mode
        )
        
        # Add exogenous regressors
        self.exog_columns = None
        if X is not None:
            self.exog_columns = X.columns.tolist()
            for col in X.columns:
                self.model.add_regressor(col)
                df[col] = X[col].values
        
        self.model.fit(df)
        self.last_date = y.index[-1]
        return self
    
    def forecast(self, h: int = 1, X_future: pd.DataFrame = None) -> np.ndarray:
        """Forecast h steps ahead."""
        future = self.model.make_future_dataframe(periods=h, freq='QS')
        
        if self.exog_columns is not None and X_future is not None:
            for col in self.exog_columns:
                future[col] = X_future[col].values
        
        forecast = self.model.predict(future)
        return forecast['yhat'].iloc[-h:].values
    
    def predict_one_step(self, X_next: pd.DataFrame = None) -> float:
        """One-step ahead forecast."""
        return self.forecast(h=1, X_future=X_next)[0]


# =============================================================================
# FEATURE SELECTION
# =============================================================================

def select_features_correlation(X: pd.DataFrame, y: pd.Series, 
                                 threshold: float = 0.1) -> List[str]:
    """
    Select features based on correlation with target.
    
    Args:
        X: Feature DataFrame
        y: Target series
        threshold: Minimum absolute correlation
    
    Returns:
        List of selected feature names
    """
    correlations = X.corrwith(y).abs()
    selected = correlations[correlations >= threshold].index.tolist()
    return selected


def select_features_importance(X: pd.DataFrame, y: pd.Series,
                                n_features: int = 10) -> List[str]:
    """
    Select features using Random Forest importance.
    
    Args:
        X: Feature DataFrame
        y: Target series
        n_features: Number of top features to select
    
    Returns:
        List of selected feature names
    """
    from sklearn.ensemble import RandomForestRegressor
    
    # Align data
    common_idx = X.index.intersection(y.index)
    X_aligned = X.loc[common_idx]
    y_aligned = y.loc[common_idx]
    
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_aligned.values, y_aligned.values)
    
    importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return importance_df['feature'].head(n_features).tolist()


# =============================================================================
# CROSS-VALIDATION FOR MODELS WITH EXOGENOUS VARIABLES
# =============================================================================

def expanding_window_cv_exog(y: pd.Series,
                              X: pd.DataFrame,
                              model_class,
                              model_kwargs: dict,
                              initial_train_size: int) -> Dict:
    """
    Expanding window CV for models with exogenous variables.
    
    Args:
        y: Target time series
        X: Exogenous variables DataFrame
        model_class: Model class with fit(y, X) and predict_one_step(X_next)
        model_kwargs: Model constructor arguments
        initial_train_size: Initial training size
    
    Returns:
        Dictionary with forecasts, actuals, errors
    """
    n = len(y)
    forecasts = []
    actuals = []
    dates = []
    
    for t in range(initial_train_size, n):
        y_train = y.iloc[:t]
        X_train = X.iloc[:t]
        actual = y.iloc[t]
        X_next = X.iloc[[t]]
        
        try:
            model = model_class(**model_kwargs)
            model.fit(y_train, X_train)
            pred = model.predict_one_step(X_next)
        except Exception as e:
            # Fallback to last value
            pred = y_train.iloc[-1]
        
        forecasts.append(pred)
        actuals.append(actual)
        dates.append(y.index[t])
    
    forecasts = np.array(forecasts)
    actuals = np.array(actuals)
    errors = actuals - forecasts
    
    return {
        'forecasts': forecasts,
        'actuals': actuals,
        'errors': errors,
        'dates': dates,
        'model_name': model_class(**model_kwargs).name
    }


def expanding_window_cv_ml(y: pd.Series,
                           X: pd.DataFrame,
                           model_class,
                           model_kwargs: dict,
                           initial_train_size: int) -> Dict:
    """
    Expanding window CV for ML models (RF, XGBoost, LightGBM).
    
    These models create lagged features internally.
    """
    n = len(y)
    forecasts = []
    actuals = []
    dates = []
    
    n_lags = model_kwargs.get('n_lags', 4)
    
    for t in range(initial_train_size, n):
        y_train = y.iloc[:t]
        X_train = X.iloc[:t] if X is not None else None
        actual = y.iloc[t]
        
        try:
            model = model_class(**model_kwargs)
            model.fit(y_train, X_train)
            pred = model.predict_one_step(y_train, X_train)
        except Exception as e:
            pred = y_train.iloc[-1]
        
        forecasts.append(pred)
        actuals.append(actual)
        dates.append(y.index[t])
    
    forecasts = np.array(forecasts)
    actuals = np.array(actuals)
    errors = actuals - forecasts
    
    return {
        'forecasts': forecasts,
        'actuals': actuals,
        'errors': errors,
        'dates': dates,
        'model_name': model_class(**model_kwargs).name
    }


def expanding_window_cv_var(data: pd.DataFrame,
                            target_col: str,
                            model_kwargs: dict,
                            initial_train_size: int) -> Dict:
    """
    Expanding window CV for VAR model.
    """
    n = len(data)
    forecasts = []
    actuals = []
    dates = []
    
    for t in range(initial_train_size, n):
        train_data = data.iloc[:t]
        actual = data[target_col].iloc[t]
        
        try:
            model = VARModel(**model_kwargs)
            model.fit(train_data, target_col=target_col)
            pred = model.predict_one_step(train_data.values)
        except Exception as e:
            pred = train_data[target_col].iloc[-1]
        
        forecasts.append(pred)
        actuals.append(actual)
        dates.append(data.index[t])
    
    forecasts = np.array(forecasts)
    actuals = np.array(actuals)
    errors = actuals - forecasts
    
    return {
        'forecasts': forecasts,
        'actuals': actuals,
        'errors': errors,
        'dates': dates,
        'model_name': f"VAR(auto)"
    }

