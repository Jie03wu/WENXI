"""Single-series forecasts with chronological model selection and a final test."""

from __future__ import annotations

import numpy as np
import pandas as pd


FORECAST_METHODS = ("最近一期基线", "简单指数平滑", "线性趋势")


def prepare_series(
    df: pd.DataFrame, time_column: str | None, target: str | None, horizon: int | None
) -> tuple[pd.Series, str]:
    if time_column not in df or target not in df or time_column == target:
        raise ValueError("请分别选择日期列和要预测的数值列。")
    if type(horizon) is not int or not 1 <= horizon <= 30:
        raise ValueError("请选择未来 1 至 30 期。")
    dates = df[time_column]
    if pd.api.types.is_numeric_dtype(dates):
        raise ValueError("日期列请使用实际日期，例如 2025-01 或 2025-01-01。")
    dates = pd.to_datetime(dates, format="mixed", errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError(
            f"「{time_column}」有 {dates.isna().sum()} 条日期缺失或无法识别。"
        )
    if dates.duplicated().any():
        raise ValueError("日期有重复。请先准备每个时间点只有一条记录的表格。")
    values = df[target]
    if pd.api.types.is_bool_dtype(values) or not pd.api.types.is_numeric_dtype(values):
        raise ValueError("要预测的历史指标必须是数值。")
    if not np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError(f"「{target}」有空值或无穷值，请核对历史数据。")
    minimum = 3 + 3 * horizon
    if len(values) < minimum:
        raise ValueError(
            f"预测未来 {horizon} 期至少需要 {minimum} 条历史记录来训练、回测和测试。"
            f"当前有 {len(values)} 条，可缩短预测长度或补充历史。"
        )
    series = pd.Series(
        values.to_numpy(dtype=float), index=pd.DatetimeIndex(dates).tz_convert(None)
    ).sort_index()
    frequency = pd.infer_freq(series.index)
    if frequency is None:
        raise ValueError("历史日期间隔不一致或有缺期。请核对时间列后重新上传。")
    return series, pd.tseries.frequencies.to_offset(frequency).freqstr


def frequency_label(frequency: str) -> str:
    offset = pd.tseries.frequencies.to_offset(frequency)
    code = offset.rule_code.split("-", 1)[0]
    units = {
        "D": "天",
        "W": "周",
        "MS": "月",
        "ME": "月",
        "QS": "季度",
        "QE": "季度",
        "YS": "年",
        "YE": "年",
        "h": "小时",
    }
    if code not in units:
        return f"每期（频率 {frequency}）"
    return f"每{offset.n if offset.n != 1 else ''}{units[code]}"


def _predict(method: str, history: np.ndarray, horizon: int) -> np.ndarray:
    if method == FORECAST_METHODS[0]:
        return np.full(horizon, history[-1])
    if method == FORECAST_METHODS[1]:
        level = history[0]
        for value in history[1:]:
            level = 0.5 * value + 0.5 * level
        return np.full(horizon, level)
    slope, intercept = np.polyfit(np.arange(len(history)), history, deg=1)
    return slope * np.arange(len(history), len(history) + horizon) + intercept


def run_forecast(series: pd.Series, frequency: str, horizon: int) -> dict:
    values = series.to_numpy()
    test_start = len(values) - horizon
    origins = [start for start in range(test_start - horizon, 2, -horizon)][:3]
    comparison = []
    for method in FORECAST_METHODS:
        errors = np.concatenate(
            [
                _predict(method, values[:start], horizon)
                - values[start : start + horizon]
                for start in origins
            ]
        )
        comparison.append({"model": method, "cv_mae": float(np.abs(errors).mean())})
    comparison.sort(key=lambda row: row["cv_mae"])
    chosen = comparison[0]["model"]
    actual = values[test_start:]
    predicted = _predict(chosen, values[:test_start], horizon)
    baseline = _predict(FORECAST_METHODS[0], values[:test_start], horizon)
    forecast = _predict(chosen, values, horizon)
    if not np.isfinite(
        np.r_[predicted, forecast, [row["cv_mae"] for row in comparison]]
    ).all():
        raise ValueError("当前数值范围过大，无法稳定计算，请检查指标单位。")
    future = pd.date_range(series.index[-1], periods=horizon + 1, freq=frequency)[1:]
    return {
        "summary": {
            "candidate_comparison": comparison,
            "selected_model": chosen,
            "selection_metric": "cv_mae",
            "cv_folds": len(origins),
            "train_rows": test_start,
            "holdout_rows": horizon,
            "holdout": {"mae": float(np.abs(predicted - actual).mean())},
            "baseline_holdout_mae": float(np.abs(baseline - actual).mean()),
            "frequency": frequency,
            "frequency_label": frequency_label(frequency),
            "horizon": horizon,
        },
        "history": pd.DataFrame({"时间": series.index, "实际值": values}),
        "predictions": pd.DataFrame(
            {
                "时间": series.index[test_start:],
                "实际值": actual,
                "预测值": predicted,
                "基线": baseline,
            }
        ),
        "forecast": pd.DataFrame({"时间": future, "预测值": forecast}),
        "model": None,
    }
