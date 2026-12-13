"""Pilot baseline and Ridge walk-forward check (Experiment A non-holdout 2019-2025)."""

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from sirps.common.paths import PROCESSED_DIR, INSPECTION_DIR
from sirps.data.calendar import TradingCalendar
from sirps.modeling.splits import generate_experiment_a_folds

NON_ESG_FEATURES = [
    "ret_5d", "ret_21d", "ret_63d", "ret_126d", "mom_12_1",
    "price_to_ma50", "price_to_ma200", "vol_63d", "beta_126d",
    "rsi_14", "vol_ratio_21_126", "max_drawdown_126d", "log_traded_value",
    "rev_growth_yoy", "net_margin", "roe", "roa", "debt_to_equity",
    "interest_coverage", "eps_growth_yoy", "ocf_to_assets", "earnings_yield",
    "book_to_price", "log_market_cap", "days_since_fin_filing",
    "nifty_ret_21d", "nifty_ret_63d", "nifty_vol_21d", "india_vix",
    "india_vix_chg_21d", "nifty_drawdown_252d", "confirmed_regime_code",
    "sector_energy_ret_21d", "sector_energy_ret_63d",
]


def _fit_transform_train_test(X_tr: pd.DataFrame, X_te: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Fit winsorization (1%/99%), median imputation + missing flags, and scaling strictly on training window."""
    tr = X_tr.copy()
    te = X_te.copy()

    # Keep columns that have at least some finite values in training
    valid_cols = [c for c in tr.columns if tr[c].notna().sum() >= 5]
    tr = tr[valid_cols]
    te = te[valid_cols]

    # Add missing indicators for columns with any missing values in train or test
    miss_cols = [c for c in valid_cols if tr[c].isna().any() or te[c].isna().any()]
    tr_miss = pd.DataFrame({f"{c}__miss": tr[c].isna().astype(float) for c in miss_cols}, index=tr.index)
    te_miss = pd.DataFrame({f"{c}__miss": te[c].isna().astype(float) for c in miss_cols}, index=te.index)

    # Winsorize + median impute + standardize using training stats only
    for c in valid_cols:
        lo, hi = tr[c].quantile([0.01, 0.99])
        tr[c] = tr[c].clip(lo, hi)
        te[c] = te[c].clip(lo, hi)
        med = tr[c].median()
        tr[c] = tr[c].fillna(med)
        te[c] = te[c].fillna(med)
        mu = tr[c].mean()
        sd = tr[c].std(ddof=0)
        if sd > 1e-12:
            tr[c] = (tr[c] - mu) / sd
            te[c] = (te[c] - mu) / sd
        else:
            tr[c] = 0.0
            te[c] = 0.0

    X_tr_mat = np.hstack([tr.values, tr_miss.values]) if miss_cols else tr.values
    X_te_mat = np.hstack([te.values, te_miss.values]) if miss_cols else te.values
    return X_tr_mat, X_te_mat


def run_pilot_baselines() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Zero, Expanding-Mean, Simple-Factor Ridge, and Full Non-ESG Ridge on 2019-2025 pilot folds."""
    df = pd.read_parquet(PROCESSED_DIR / "model_dataset.parquet")
    cal = TradingCalendar.load()
    folds = generate_experiment_a_folds(df, cal, embargo_days=5, include_holdout_2026=False)

    pred_rows = []
    fold_rows = []
    simple_cols = ["mom_12_1", "book_to_price", "log_market_cap"]
    alphas = np.logspace(-2, 4, 25)

    for f in folds:
        tr = df.loc[f["train_idx"]]
        te = df.loc[f["test_idx"]]

        # Winsorize training target strictly using training-window stats; evaluate on raw y_excess
        y_lo, y_hi = tr["y_excess"].quantile([0.01, 0.99])
        y_tr_wins = tr["y_excess"].clip(y_lo, y_hi).values
        y_te_raw = te["y_excess"].values

        # 1. Zero baseline
        yhat_zero = np.zeros(len(te))
        # 2. Expanding mean baseline (purged)
        yhat_mean = np.full(len(te), float(tr["y_excess"].mean()))

        # 3. Simple-factor Ridge (momentum, book-to-price, size)
        Xs_tr, Xs_te = _fit_transform_train_test(tr[simple_cols], te[simple_cols])
        sf_ridge = RidgeCV(alphas=alphas).fit(Xs_tr, y_tr_wins)
        yhat_sf = sf_ridge.predict(Xs_te)

        # 4. Full Non-ESG Ridge
        feat_cols = [c for c in NON_ESG_FEATURES if c in df.columns]
        Xf_tr, Xf_te = _fit_transform_train_test(tr[feat_cols], te[feat_cols])
        full_ridge = RidgeCV(alphas=alphas).fit(Xf_tr, y_tr_wins)
        yhat_ridge = full_ridge.predict(Xf_te)

        for model_name, yhat in [
            ("Zero", yhat_zero),
            ("ExpandingMean", yhat_mean),
            ("SimpleFactorRidge", yhat_sf),
            ("NonESGRidge", yhat_ridge),
        ]:
            err = y_te_raw - yhat
            msfe = float(np.mean(err ** 2))
            mae = float(np.mean(np.abs(err)))
            dir_acc = float(np.mean((y_te_raw > 0) == (yhat > 0))) if model_name != "Zero" else float(np.mean(y_te_raw > 0))
            fold_rows.append({
                "fold": f["fold_name"],
                "train_n": len(tr),
                "test_n": len(te),
                "train_max_target_end": str(tr["target_end_date"].max()),
                "test_start": f["test_start"],
                "model": model_name,
                "rmse": round(float(np.sqrt(msfe)), 5),
                "mae": round(mae, 5),
                "msfe": round(msfe, 6),
                "dir_acc": round(dir_acc, 4),
            })
            for idx_row, yh in zip(te.index, yhat):
                pred_rows.append({
                    "fold": f["fold_name"],
                    "company_id": df.at[idx_row, "company_id"],
                    "date": df.at[idx_row, "date"],
                    "regime": df.at[idx_row, "regime"],
                    "model": model_name,
                    "y_excess": float(df.at[idx_row, "y_excess"]),
                    "y_hat_excess": float(yh),
                })

    preds_df = pd.DataFrame(pred_rows)
    folds_df = pd.DataFrame(fold_rows)
    preds_df.to_csv(INSPECTION_DIR / "pilot_walkforward_predictions.csv", index=False)
    folds_df.to_csv(INSPECTION_DIR / "pilot_walkforward_metrics.csv", index=False)
    return preds_df, folds_df
