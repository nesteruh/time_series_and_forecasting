from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import pandas as pd
from src.transformations import load_processed_data, apply_transformations
from src.models import (
    MeanModel, RandomWalkModel, RandomWalkDriftModel, SeasonalRandomWalkModel,
    ARIMAModel, SARIMAModel, expanding_window_cv, compare_models,
    select_arima_order, select_sarima_order
)

orig = load_processed_data('data/processed/claims_with_conflicts.csv')
tr, _ = apply_transformations(orig)
y = tr['claims']
train = int(len(y) * 0.8)
y_train = y.iloc[:train]

res_mean = expanding_window_cv(y=y, model_class=MeanModel, model_kwargs={}, initial_train_size=train)
res_rw = expanding_window_cv(y=y, model_class=RandomWalkModel, model_kwargs={}, initial_train_size=train)
res_rwd = expanding_window_cv(y=y, model_class=RandomWalkDriftModel, model_kwargs={}, initial_train_size=train)
res_srw = expanding_window_cv(y=y, model_class=SeasonalRandomWalkModel, model_kwargs={'seasonal_period': 4}, initial_train_size=train)

best_order, best_aic, _ = select_arima_order(y_train, max_p=4, max_q=4, d=0, criterion='aic')
res_arima = expanding_window_cv(y=y, model_class=ARIMAModel, model_kwargs={'order': best_order, 'trend': 'c'}, initial_train_size=train)

best_order_s, best_seasonal, best_aic_s, _ = select_sarima_order(
    y_train, max_p=2, max_q=2, max_P=1, max_Q=1, d=0, D=0, s=4, criterion='aic'
)
res_sarima = expanding_window_cv(
    y=y,
    model_class=SARIMAModel,
    model_kwargs={'order': best_order_s, 'seasonal_order': best_seasonal, 'trend': 'c'},
    initial_train_size=train,
)

comp = compare_models([res_mean, res_rw, res_rwd, res_srw, res_arima, res_sarima]).round(6)

print('Orders:')
print(f' ARIMA {best_order} AIC {best_aic:.2f}')
print(f' SARIMA {best_order_s} seasonal {best_seasonal} AIC {best_aic_s:.2f}')
print('\nMetrics:')
print(comp)
