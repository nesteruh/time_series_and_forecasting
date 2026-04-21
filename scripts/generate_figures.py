"""Generate key figures for the time series forecasting project.

This script reproduces the main plots used in the slides:
- Train/Test split (levels and log-diff)
- Push/Pull variables overview (z-scored)
- Benchmark comparison bars (RMSFE/MAFE/Directional Accuracy)
- Forecast vs Actuals (all models)
- Diagnostics for best model

Outputs are saved to ./figures/*.png
"""
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.transformations import load_processed_data, apply_transformations
from src.models import (
    MeanModel,
    RandomWalkModel,
    RandomWalkDriftModel,
    SeasonalRandomWalkModel,
    ARIMAModel,
    SARIMAModel,
    expanding_window_cv,
    evaluate_forecasts,
    compare_models,
    select_arima_order,
    select_sarima_order,
)

warnings.filterwarnings("ignore")

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (14, 6)
plt.rcParams["font.size"] = 11


def ensure_figures_dir() -> Path:
    figures_dir = Path("figures")
    figures_dir.mkdir(exist_ok=True)
    return figures_dir


def plot_train_test_split(y_original: pd.Series, y: pd.Series, y_train: pd.Series, y_test: pd.Series, figures_dir: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    axes[0].plot(y_original.index, y_original, linewidth=2, color="#2E86AB")
    axes[0].axvline(x=y_train.index[-1], color="red", linestyle="--", linewidth=2, label="Train/Test Split")
    axes[0].fill_between(y_original.loc[y_test.index].index, y_original.loc[y_test.index], alpha=0.3, color="red", label="Test Period")
    axes[0].set_title("UK Asylum Claims (Original Levels)", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("Claims", fontsize=12)
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.3)

    axes[1].plot(y.index, y, linewidth=2, color="#A23B72")
    axes[1].axvline(x=y_train.index[-1], color="red", linestyle="--", linewidth=2, label="Train/Test Split")
    axes[1].axhline(y=0, color="black", linestyle="-", linewidth=1, alpha=0.5)
    axes[1].fill_between(y_test.index, y_test, alpha=0.3, color="red", label="Test Period")
    axes[1].set_title("UK Asylum Claims (Log-Differenced)", fontsize=14, fontweight="bold")
    axes[1].set_ylabel("Log-Diff Claims")
    axes[1].set_xlabel("Date", fontsize=12)
    axes[1].legend(loc="upper left")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(figures_dir / "train_test_split.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_variables_overview(df_original: pd.DataFrame, y_train: pd.Series, figures_dir: Path) -> None:
    pull_vars = ["gdp", "unemployment_rate", "cpih_inflation", "epu_index", "exchange_rate"]
    push_vars = ["battle_deaths", "ged_num_events", "ucdp_num_conflicts"]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Pull factors
    pull_df = df_original[pull_vars].apply(lambda s: (s - s.mean()) / s.std())
    pull_df.plot(ax=axes[0], linewidth=1.5)
    # Add claims in red and bold
    claims_z = (df_original["claims"] - df_original["claims"].mean()) / df_original["claims"].std()
    axes[0].plot(claims_z.index, claims_z, linewidth=2.5, color="#C73E1D", label="claims", alpha=0.9)
    axes[0].set_title("Pull Factors (UK economic conditions, z-scores)", fontsize=12, fontweight="bold")
    axes[0].axvline(x=y_train.index[-1], color="red", linestyle="--", linewidth=1.5, label="Train/Test Split")
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)
    axes[0].grid(alpha=0.3)

    # Push factors
    push_df = df_original[push_vars].apply(lambda s: (s - s.mean()) / s.std())
    push_df.plot(ax=axes[1], linewidth=1.5)
    # Add claims in red and bold
    axes[1].plot(claims_z.index, claims_z, linewidth=2.5, color="#C73E1D", label="claims", alpha=0.9)
    axes[1].set_title("Push Factors (global conflict indicators, z-scores)", fontsize=12, fontweight="bold")
    axes[1].axvline(x=y_train.index[-1], color="red", linestyle="--", linewidth=1.5, label="Train/Test Split")
    axes[1].legend(loc="upper right", ncol=3, fontsize=8)
    axes[1].grid(alpha=0.3)
    axes[1].set_xlabel("Date")

    plt.tight_layout()
    fig.savefig(figures_dir / "variables_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison_bars(figures_dir: Path):
    """Generate bar chart comparing SARIMA benchmark vs SARIMAX alternative."""
    # Data from report Table 2
    models = ['SARIMA\n(0,0,0)(1,0,1)₄', 'SARIMAX\n(2,0,1)(1,0,1)₄']
    rmsfe = [0.2238, 0.2043]
    mafe = [0.1851, 0.1604]
    dir_acc = [75, 80]
    
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    colors = ['#2E86AB', '#06A77D']
    
    # RMSFE
    bars1 = axes[0].bar(models, rmsfe, color=colors, edgecolor='black', linewidth=1.5)
    axes[0].set_ylabel('RMSFE', fontsize=12, fontweight='bold')
    axes[0].set_title('Root Mean Squared Forecast Error\n', fontsize=11, fontweight='bold')
    axes[0].axhline(y=min(rmsfe), color='green', linestyle='--', linewidth=2, alpha=0.6)
    axes[0].set_ylim(0, max(rmsfe) * 1.15)
    for bar, val in zip(bars1, rmsfe):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
    axes[0].grid(alpha=0.3, axis='y')
    
    # MAFE
    bars2 = axes[1].bar(models, mafe, color=colors, edgecolor='black', linewidth=1.5)
    axes[1].set_ylabel('MAFE', fontsize=12, fontweight='bold')
    axes[1].set_title('Mean Absolute Forecast Error\n', fontsize=11, fontweight='bold')
    axes[1].axhline(y=min(mafe), color='green', linestyle='--', linewidth=2, alpha=0.6)
    axes[1].set_ylim(0, max(mafe) * 1.15)
    for bar, val in zip(bars2, mafe):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.004,
                    f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
    axes[1].grid(alpha=0.3, axis='y')
    
    # Directional Accuracy
    bars3 = axes[2].bar(models, dir_acc, color=colors, edgecolor='black', linewidth=1.5)
    axes[2].set_ylabel('Directional Accuracy (%)', fontsize=12, fontweight='bold')
    axes[2].set_title('Directional Accuracy', fontsize=11, fontweight='bold')
    axes[2].axhline(y=50, color='red', linestyle='--', linewidth=2, alpha=0.6, label='Random')
    axes[2].set_ylim(0, 100)
    for bar, val in zip(bars3, dir_acc):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                    f'{val}%', ha='center', va='bottom', fontweight='bold')
    axes[2].legend(loc='upper left')
    axes[2].grid(alpha=0.3, axis='y')
    
    plt.suptitle('Benchmark vs. Alternative Model Performance', fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    fig.savefig(figures_dir / "model_comparison_bars.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  ✓ model_comparison_bars.png")


def run_models(y: pd.Series, y_train: pd.Series, train_size: int):
    # Baseline models
    results_mean = expanding_window_cv(y=y, model_class=MeanModel, model_kwargs={}, initial_train_size=train_size)
    results_rw = expanding_window_cv(y=y, model_class=RandomWalkModel, model_kwargs={}, initial_train_size=train_size)
    results_rwd = expanding_window_cv(y=y, model_class=RandomWalkDriftModel, model_kwargs={}, initial_train_size=train_size)
    results_srw = expanding_window_cv(y=y, model_class=SeasonalRandomWalkModel, model_kwargs={"seasonal_period": 4}, initial_train_size=train_size)

    # ARIMA order selection
    best_order, best_aic, _ = select_arima_order(y_train, max_p=4, max_q=4, d=0, criterion="aic")
    results_arima = expanding_window_cv(
        y=y,
        model_class=ARIMAModel,
        model_kwargs={"order": best_order, "trend": "c"},
        initial_train_size=train_size,
    )

    # SARIMA order selection
    best_order_s, best_seasonal, best_aic_s, _ = select_sarima_order(
        y_train,
        max_p=2,
        max_q=2,
        max_P=1,
        max_Q=1,
        d=0,
        D=0,
        s=4,
        criterion="aic",
    )
    results_sarima = expanding_window_cv(
        y=y,
        model_class=SARIMAModel,
        model_kwargs={"order": best_order_s, "seasonal_order": best_seasonal, "trend": "c"},
        initial_train_size=train_size,
    )

    all_results = [results_mean, results_rw, results_rwd, results_srw, results_arima, results_sarima]
    comparison_df = compare_models(all_results)

    meta = {
        "best_order": best_order,
        "best_order_s": best_order_s,
        "best_seasonal": best_seasonal,
        "best_aic": best_aic,
        "best_aic_s": best_aic_s,
    }
    return all_results, comparison_df, meta


def plot_comparison(comparison_df: pd.DataFrame, figures_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    comparison_df["RMSFE"].plot(kind="barh", ax=axes[0], color="#2E86AB", edgecolor="black")
    axes[0].set_title("RMSFE", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("RMSFE")
    axes[0].axvline(x=comparison_df["RMSFE"].min(), color="green", linestyle="--", linewidth=2, alpha=0.7)

    comparison_df["MAFE"].plot(kind="barh", ax=axes[1], color="#A23B72", edgecolor="black")
    axes[1].set_title("MAFE", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("MAFE")
    axes[1].axvline(x=comparison_df["MAFE"].min(), color="green", linestyle="--", linewidth=2, alpha=0.7)

    comparison_df["Directional Accuracy"].plot(kind="barh", ax=axes[2], color="#06A77D", edgecolor="black")
    axes[2].set_title("Directional Accuracy", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Accuracy")
    axes[2].axvline(x=0.5, color="red", linestyle="--", linewidth=2, alpha=0.7, label="Random Guess")
    axes[2].axvline(x=comparison_df["Directional Accuracy"].max(), color="green", linestyle="--", linewidth=2, alpha=0.7)

    plt.tight_layout()
    fig.savefig(figures_dir / "benchmark_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_forecasts_vs_actuals(all_results, model_names, figures_dir: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    axes = axes.flatten()

    colors = ["#2E86AB", "#A23B72", "#F18F01", "#06A77D", "#C73E1D", "#3A0CA3"]

    for i, (results, name, color) in enumerate(zip(all_results, model_names, colors)):
        ax = axes[i]
        ax.plot(results["dates"], results["actuals"], "ko-", markersize=5, linewidth=1.5, label="Actual", alpha=0.7)
        ax.plot(results["dates"], results["forecasts"], "s--", color=color, markersize=5, linewidth=1.5, label="Forecast", alpha=0.8)
        ax.axhline(y=0, color="gray", linestyle="-", linewidth=1, alpha=0.5)
        ax.set_title(f"{name}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Log-Diff Claims")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3)

    plt.suptitle("1-Step Ahead Forecasts vs Actuals (Test Period)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(figures_dir / "forecasts_vs_actuals.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_diagnostics(best_results, best_model_name: str, figures_dir: Path) -> None:
    errors = best_results["errors"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(best_results["dates"], errors, "o-", color="#2E86AB", markersize=4)
    axes[0, 0].axhline(y=0, color="red", linestyle="--", linewidth=2)
    axes[0, 0].axhline(y=errors.mean(), color="green", linestyle="--", linewidth=1.5, label=f"Mean = {errors.mean():.4f}")
    axes[0, 0].set_title("Forecast Errors Over Time", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("Error")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].hist(errors, bins=15, color="#A23B72", edgecolor="black", alpha=0.7, density=True)
    x = np.linspace(errors.min(), errors.max(), 100)
    axes[0, 1].plot(x, stats.norm.pdf(x, errors.mean(), errors.std()), "r-", linewidth=2, label="Normal")
    axes[0, 1].set_title("Error Distribution", fontsize=12, fontweight="bold")
    axes[0, 1].set_xlabel("Error")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    plot_acf(errors, lags=min(15, len(errors) - 1), ax=axes[1, 0], alpha=0.05)
    axes[1, 0].set_title("ACF of Forecast Errors", fontsize=12, fontweight="bold")
    axes[1, 0].grid(alpha=0.3)

    stats.probplot(errors, dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title("Q-Q Plot (Normality Check)", fontsize=12, fontweight="bold")
    axes[1, 1].grid(alpha=0.3)

    plt.suptitle(f"Diagnostic Plots: {best_model_name}", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(figures_dir / "best_model_diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    lb_test = acorr_ljungbox(errors, lags=[4, 8, 12], return_df=True)
    print("Ljung-Box p-values (lags 4,8,12):")
    print(lb_test[["lb_pvalue"]])


def main():
    figures_dir = ensure_figures_dir()

    df_original = load_processed_data("data/processed/claims_with_conflicts.csv")
    df_transformed, _ = apply_transformations(df_original)

    y = df_transformed["claims"].copy()
    y_original = df_original["claims"].copy()

    n = len(y)
    train_size = int(n * 0.80)
    y_train = y.iloc[:train_size]
    y_test = y.iloc[train_size:]

    print(f"Sample: {n} observations; train={train_size}, test={n - train_size}")

    plot_train_test_split(y_original, y, y_train, y_test, figures_dir)
    plot_variables_overview(df_original, y_train, figures_dir)

    all_results, comparison_df, meta = run_models(y, y_train, train_size)
    print("Model orders:")
    print(f"  ARIMA order: {meta['best_order']} (AIC={meta['best_aic']:.2f})")
    print(f"  SARIMA order: {meta['best_order_s']} seasonal {meta['best_seasonal']} (AIC={meta['best_aic_s']:.2f})")

    plot_comparison(comparison_df, figures_dir)

    model_names = [
        "Mean",
        "Random Walk",
        "RW with Drift",
        "Seasonal RW",
        f"ARIMA{meta['best_order']}",
        f"SARIMA{meta['best_order_s']}{meta['best_seasonal'][:3]}",
    ]
    plot_forecasts_vs_actuals(all_results, model_names, figures_dir)

    best_model_name = comparison_df["RMSFE"].idxmin()
    best_results_map = {
        "Mean": all_results[0],
        "Random Walk": all_results[1],
        "RW with Drift": all_results[2],
        "Seasonal RW": all_results[3],
        f"ARIMA{meta['best_order']}": all_results[4],
        all_results[5]["model_name"]: all_results[5],
    }
    best_results = best_results_map.get(best_model_name, all_results[0])
    plot_diagnostics(best_results, best_model_name, figures_dir)
    
    # Plot model comparison bars (SARIMA vs SARIMAX)
    plot_model_comparison_bars(figures_dir)

    print("Saved figures to:", figures_dir.resolve())


if __name__ == "__main__":
    main()
