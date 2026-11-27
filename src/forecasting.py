"""
Modul forecasting TB Warna Prima.

Implementasi mengikuti NOTEBOOK_TOKO_BANGUNAN (2).ipynb:
- Target: Pendapatan Bersih harian, diagregasi menjadi prediksi bulanan.
- Kandidat SES alpha: 0.1 sampai 0.9.
- Kandidat Rolling Mean: 7, 14, 21, 28, 35, 42 observasi.
- Validasi kronologis: April-Juli 2026.
- Holdout testing: Agustus 2026.
- Pemilihan model: MAE bulanan validasi terkecil.
- Forecast bulan target: level harian konstan x asumsi hari operasional.
Tidak ada random split, imputasi nilai net, atau perubahan data sumber.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


BULAN_VALIDASI_DEFAULT = ("2026-04", "2026-05", "2026-06", "2026-07")
BULAN_TESTING_DEFAULT = "2026-08"
KANDIDAT_ALPHA_DEFAULT = tuple(round(x, 1) for x in np.arange(0.1, 1.0, 0.1))
KANDIDAT_WINDOW_DEFAULT = (7, 14, 21, 28, 35, 42)


def _prepare_financial(financial: pd.DataFrame) -> pd.DataFrame:
    """Validasi dan urutkan data keuangan tanpa mengisi nilai kosong."""
    required = {"date", "net"}
    missing = required.difference(financial.columns)
    if missing:
        raise ValueError(f"Kolom keuangan tidak tersedia: {sorted(missing)}")

    data = financial.loc[:, ["date", "net"]].copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["net"] = pd.to_numeric(data["net"], errors="coerce")
    data = data.dropna(subset=["date", "net"])
    data = data.sort_values("date").reset_index(drop=True)

    if data.empty:
        raise ValueError("Tidak ada observasi Pendapatan Bersih yang valid.")

    return data


def _training_before(data: pd.DataFrame, target_month: str | pd.Period) -> np.ndarray:
    target = pd.Period(target_month, freq="M")
    mask = data["date"].dt.to_period("M") < target
    values = data.loc[mask, "net"].to_numpy(dtype=float)
    if len(values) == 0:
        raise ValueError(f"Tidak ada data training sebelum {target}.")
    return values


def _actual_month(data: pd.DataFrame, target_month: str | pd.Period) -> pd.DataFrame:
    target = pd.Period(target_month, freq="M")
    mask = data["date"].dt.to_period("M") == target
    return data.loc[mask, ["date", "net"]].copy()


def ses_level(training: np.ndarray | list[float], alpha: float) -> float:
    """Hitung level SES dengan inisialisasi observasi pertama, persis notebook."""
    values = np.asarray(training, dtype=float)
    if values.size == 0:
        raise ValueError("Data training SES kosong.")
    if not 0 < float(alpha) <= 1:
        raise ValueError("Alpha SES harus lebih besar dari 0 dan maksimal 1.")

    level = float(values[0])
    for actual in values[1:]:
        level = float(alpha) * float(actual) + (1.0 - float(alpha)) * level
    return float(level)


def _daily_prediction(
    model: str,
    training: np.ndarray,
    parameter: float | int | None = None,
) -> float:
    """Prediksi satu nilai harian konstan untuk horizon satu bulan."""
    values = np.asarray(training, dtype=float)
    if values.size == 0:
        raise ValueError("Data training kosong.")

    if model == "Naive":
        return float(values[-1])
    if model == "SES":
        if parameter is None:
            raise ValueError("Parameter alpha diperlukan untuk SES.")
        return ses_level(values, float(parameter))
    if model == "Rolling Mean":
        if parameter is None:
            raise ValueError("Parameter window diperlukan untuk Rolling Mean.")
        window = int(parameter)
        if window < 1 or len(values) < window:
            raise ValueError(
                f"Data training ({len(values)}) kurang dari window ({window})."
            )
        return float(np.mean(values[-window:]))

    raise ValueError(f"Model tidak dikenal: {model}")


def _metrics_monthly(group: pd.DataFrame) -> dict[str, float]:
    errors = group["prediction"] - group["actual"]
    absolute = np.abs(errors)
    actual_abs_sum = np.abs(group["actual"]).sum()
    return {
        "MAE_Bulanan": float(absolute.mean()),
        "MAPE_Bulanan_pct": float(
            (absolute / np.abs(group["actual"])).mean() * 100
        ),
        "WAPE_Bulanan_pct": float(
            absolute.sum() / actual_abs_sum * 100
        ) if actual_abs_sum else np.nan,
        "Rata_Rata_Bias": float(errors.mean()),
        "Galat_Terburuk": float(absolute.max()),
    }


def tune_ses(
    financial: pd.DataFrame,
    validation_months: tuple[str, ...] = BULAN_VALIDASI_DEFAULT,
    candidates: tuple[float, ...] = KANDIDAT_ALPHA_DEFAULT,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Tuning alpha SES dengan MAE bulanan pada validasi bergulir."""
    data = _prepare_financial(financial)
    detail = []

    for alpha in candidates:
        for month in validation_months:
            training = _training_before(data, month)
            actual = _actual_month(data, month)
            if actual.empty:
                raise ValueError(f"Aktual bulan validasi {month} tidak tersedia.")

            daily = ses_level(training, alpha)
            actual_total = float(actual["net"].sum())
            prediction_total = daily * len(actual)
            error = prediction_total - actual_total

            detail.append({
                "alpha": float(alpha),
                "bulan": str(pd.Period(month, freq="M")),
                "training_observations": len(training),
                "hari_operasional_target": len(actual),
                "aktual_total": actual_total,
                "prediksi_harian": daily,
                "prediksi_total": prediction_total,
                "absolute_error": abs(error),
                "ape_pct": abs(error) / abs(actual_total) * 100,
                "bias": error,
            })

    detail_df = pd.DataFrame(detail)
    summary = []
    for alpha, group in detail_df.groupby("alpha"):
        summary.append({
            "Alpha": float(alpha),
            **_metrics_monthly(
                group.rename(columns={
                    "prediksi_total": "prediction",
                    "aktual_total": "actual",
                })
            ),
        })

    summary_df = (
        pd.DataFrame(summary)
        .sort_values(["MAE_Bulanan", "MAPE_Bulanan_pct"])
        .reset_index(drop=True)
    )
    best_alpha = float(summary_df.iloc[0]["Alpha"])
    return detail_df, summary_df, best_alpha


def tune_rolling_mean(
    financial: pd.DataFrame,
    validation_months: tuple[str, ...] = BULAN_VALIDASI_DEFAULT,
    candidates: tuple[int, ...] = KANDIDAT_WINDOW_DEFAULT,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Tuning window Rolling Mean dengan MAE bulanan pada validasi bergulir."""
    data = _prepare_financial(financial)
    detail = []

    for window in candidates:
        for month in validation_months:
            training = _training_before(data, month)
            actual = _actual_month(data, month)
            if actual.empty:
                raise ValueError(f"Aktual bulan validasi {month} tidak tersedia.")

            daily = _daily_prediction("Rolling Mean", training, window)
            actual_total = float(actual["net"].sum())
            prediction_total = daily * len(actual)
            error = prediction_total - actual_total

            detail.append({
                "window": int(window),
                "bulan": str(pd.Period(month, freq="M")),
                "training_observations": len(training),
                "hari_operasional_target": len(actual),
                "aktual_total": actual_total,
                "prediksi_harian": daily,
                "prediksi_total": prediction_total,
                "absolute_error": abs(error),
                "ape_pct": abs(error) / abs(actual_total) * 100,
                "bias": error,
            })

    detail_df = pd.DataFrame(detail)
    summary = []
    for window, group in detail_df.groupby("window"):
        summary.append({
            "Window": int(window),
            **_metrics_monthly(
                group.rename(columns={
                    "prediksi_total": "prediction",
                    "aktual_total": "actual",
                })
            ),
        })

    summary_df = (
        pd.DataFrame(summary)
        .sort_values(["MAE_Bulanan", "MAPE_Bulanan_pct"])
        .reset_index(drop=True)
    )
    best_window = int(summary_df.iloc[0]["Window"])
    return detail_df, summary_df, best_window


def _backtest_model(
    data: pd.DataFrame,
    model: str,
    parameter: float | int | None,
    months: tuple[str, ...],
) -> pd.DataFrame:
    rows = []
    for month in months:
        training = _training_before(data, month)
        actual = _actual_month(data, month)
        if actual.empty:
            raise ValueError(f"Data aktual untuk bulan {month} tidak tersedia.")

        daily = _daily_prediction(model, training, parameter)
        actual_total = float(actual["net"].sum())
        prediction_total = daily * len(actual)
        bias = prediction_total - actual_total

        rows.append({
            "Model": model,
            "Parameter": parameter,
            "Bulan": str(pd.Period(month, freq="M")),
            "Hari_Operasional": len(actual),
            "Training_Observations": len(training),
            "Total_Aktual": actual_total,
            "Prediksi_Harian": daily,
            "Total_Prediksi": prediction_total,
            "Galat_Bulanan": abs(bias),
            "Galat_Bulanan_pct": abs(bias) / abs(actual_total) * 100,
            "Bias_Bulanan": bias,
        })
    return pd.DataFrame(rows)


def _summarize_backtest(details: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in details.groupby("Model"):
        errors = group["Total_Prediksi"] - group["Total_Aktual"]
        absolute = np.abs(errors)
        actual_abs = np.abs(group["Total_Aktual"]).sum()
        rows.append({
            "Model": model,
            "MAE_Bulanan": float(absolute.mean()),
            "MAPE_Bulanan_pct": float(
                (absolute / np.abs(group["Total_Aktual"])).mean() * 100
            ),
            "WAPE_Bulanan_pct": float(absolute.sum() / actual_abs * 100),
            "Rata_Rata_Bias": float(errors.mean()),
            "Galat_Terburuk": float(absolute.max()),
        })
    return (
        pd.DataFrame(rows)
        .sort_values(["MAE_Bulanan", "MAPE_Bulanan_pct"])
        .reset_index(drop=True)
    )


def run_experiment(
    financial: pd.DataFrame,
    target_month: str = "2026-09",
    operating_days: int = 30,
    validation_months: tuple[str, ...] = BULAN_VALIDASI_DEFAULT,
    testing_month: str = BULAN_TESTING_DEFAULT,
) -> dict:
    """
    Jalankan tuning, validasi, holdout testing, dan forecast bulan target.

    Parameter dipilih dari validasi April-Juli. Testing Agustus tidak digunakan
    untuk memilih model. Forecast bulan target memakai semua data yang tersedia
    sebelum bulan target dan asumsi jumlah hari operasional dari pengguna.
    """
    if int(operating_days) <= 0:
        raise ValueError("Jumlah hari operasional harus lebih besar dari nol.")

    data = _prepare_financial(financial)

    ses_detail, ses_tuning, best_alpha = tune_ses(
        data, validation_months=validation_months
    )
    rolling_detail, rolling_tuning, best_window = tune_rolling_mean(
        data, validation_months=validation_months
    )

    parameters = {
        "SES": best_alpha,
        "Rolling Mean": best_window,
        "Naive": None,
    }

    validation_details = pd.concat([
        _backtest_model(data, "SES", best_alpha, validation_months),
        _backtest_model(data, "Rolling Mean", best_window, validation_months),
        _backtest_model(data, "Naive", None, validation_months),
    ], ignore_index=True)

    validation_summary = _summarize_backtest(validation_details)
    selected_model = str(validation_summary.iloc[0]["Model"])

    # Holdout testing Agustus dilakukan untuk ketiga model yang parameternya
    # sudah dikunci dari validasi. Testing tidak digunakan untuk memilih ulang.
    testing_details = pd.concat([
        _backtest_model(data, "SES", best_alpha, (testing_month,)),
        _backtest_model(data, "Rolling Mean", best_window, (testing_month,)),
        _backtest_model(data, "Naive", None, (testing_month,)),
    ], ignore_index=True)

    # Metrik harian testing dihitung untuk masing-masing model, sesuai notebook.
    test_training = _training_before(data, testing_month)
    test_actual = _actual_month(data, testing_month)
    daily_metric_rows = []
    for model in ("SES", "Rolling Mean", "Naive"):
        test_daily_prediction = _daily_prediction(
            model, test_training, parameters[model]
        )
        daily_errors = (
            test_actual["net"].to_numpy(dtype=float) - test_daily_prediction
        )
        daily_actual_abs = np.abs(
            test_actual["net"].to_numpy(dtype=float)
        ).sum()
        daily_metric_rows.append({
            "Model": model,
            "MAE_Harian": float(np.mean(np.abs(daily_errors))),
            "RMSE_Harian": float(np.sqrt(np.mean(daily_errors ** 2))),
            "WAPE_Harian_pct": float(
                np.sum(np.abs(daily_errors)) / daily_actual_abs * 100
            ) if daily_actual_abs else np.nan,
        })
    daily_metrics = pd.DataFrame(daily_metric_rows)
    testing_summary = testing_details.merge(daily_metrics, on="Model", how="left")
    testing_summary = testing_summary.sort_values(
        ["Galat_Bulanan", "Galat_Bulanan_pct"]
    ).reset_index(drop=True)
    testing_summary["Peringkat_Testing"] = np.arange(
        1, len(testing_summary) + 1
    )

    # Forecast target memakai semua observasi sebelum target month.
    target = pd.Period(target_month, freq="M")
    latest_observation_month = data["date"].max().to_period("M")
    if target <= latest_observation_month:
        raise ValueError(
            f"Bulan target {target} harus setelah bulan data terakhir "
            f"({latest_observation_month})."
        )

    final_training = _training_before(data, target)
    forecast_rows = []
    for model in ("SES", "Rolling Mean", "Naive"):
        parameter = parameters[model]
        daily = _daily_prediction(model, final_training, parameter)
        forecast_rows.append({
            "Model": model,
            "Parameter": parameter,
            "Jumlah_Hari_Operasional": int(operating_days),
            "Prediksi_Harian": daily,
            "Total_Prediksi_Bulanan": daily * int(operating_days),
        })
    forecast = pd.DataFrame(forecast_rows)
    main_forecast = forecast.loc[forecast["Model"] == selected_model].iloc[0]

    # Skenario hari operasional seperti notebook.
    scenario_rows = []
    for days in (26, 28, 30, 31):
        for _, row in forecast.iterrows():
            scenario_rows.append({
                "Hari_Operasional": days,
                "Model": row["Model"],
                "Prediksi_Harian": row["Prediksi_Harian"],
                "Total_Forecast": row["Prediksi_Harian"] * days,
            })

    return {
        "ses_tuning_detail": ses_detail,
        "ses_tuning_summary": ses_tuning,
        "rolling_tuning_detail": rolling_detail,
        "rolling_tuning_summary": rolling_tuning,
        "validation_detail": validation_details,
        "validation_summary": validation_summary,
        "testing_detail": testing_details,
        "testing_summary": testing_summary,
        "forecast": forecast,
        "main_model": selected_model,
        "main_forecast": main_forecast.to_dict(),
        "target_month": str(target),
        "operating_days": int(operating_days),
        "scenario_days": pd.DataFrame(scenario_rows),
        "training_observations": len(final_training),
        "last_training_date": data["date"].max(),
    }


def forecast_with_fixed_ses(
    financial: pd.DataFrame,
    target_month: str,
    operating_days: int,
    alpha: float = 0.1,
) -> dict:
    """
    Forecast SES alpha 0.1 untuk mode sederhana jika parameter sudah dikunci
    sesuai hasil eksperimen. Tetap menggunakan seluruh data sebelum target.
    """
    if int(operating_days) <= 0:
        raise ValueError("Jumlah hari operasional harus lebih besar dari nol.")

    data = _prepare_financial(financial)
    target = pd.Period(target_month, freq="M")
    latest_month = data["date"].max().to_period("M")
    if target <= latest_month:
        raise ValueError(
            f"Bulan target {target} harus setelah data terakhir ({latest_month})."
        )

    training = _training_before(data, target)
    daily = ses_level(training, alpha)
    return {
        "model": "SES",
        "alpha": float(alpha),
        "target_month": str(target),
        "training_observations": len(training),
        "last_training_date": data["date"].max(),
        "operating_days": int(operating_days),
        "predicted_daily": daily,
        "predicted_monthly": daily * int(operating_days),
    }
