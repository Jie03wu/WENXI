"""Optional Skill-backed task advice. The modeling program validates every proposal."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from importlib.resources import files

import pandas as pd

from simple_agent.analysis_plan import (
    TASK_LABELS,
    build_forecast_plan,
    inspect_task,
    recommend_features,
)
from simple_agent.model_api import chat_completion


GOAL_LIMIT = 280


@dataclass(frozen=True)
class Advice:
    status: str
    message: str
    task: str | None = None
    target: str | None = None
    time_column: str | None = None
    horizon: int | None = None


def advisor_enabled() -> bool:
    return bool(os.getenv("SILICONFLOW_API_KEY", "").strip())


def _table_summary(df: pd.DataFrame) -> dict:
    contexts = {task: inspect_task(df, task) for task in TASK_LABELS}
    columns = {
        name: {
            "type": str(df[name].dtype),
            "non_missing": int(df[name].count()),
            "distinct": int(df[name].nunique()),
        }
        for name in df
    }
    return {
        "rows": len(df),
        "columns": columns,
        "possible_target_columns": {
            task: context.target_candidates
            for task, context in contexts.items()
            if task != "clustering"
        },
        "possible_time_columns": contexts["forecasting"].time_columns,
        "recommended_cluster_columns": recommend_features(
            df, "clustering", None, None
        ).recommended,
    }


def _validate_advice(payload: dict, df: pd.DataFrame, summary: dict) -> Advice:
    if not isinstance(payload, dict):
        raise ValueError("AI 建议格式无效。")
    status, message = payload.get("status"), payload.get("message")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("AI 建议没有提供说明。")
    message = message.strip()[:160]
    if status in ("clarify", "unavailable"):
        return Advice(status, message)
    task, target = payload.get("task"), payload.get("target")
    if status != "recommend" or not isinstance(task, str) or task not in TASK_LABELS:
        raise ValueError("AI 建议的任务超出支持范围。")
    if task == "clustering":
        columns = summary["recommended_cluster_columns"]
        if len(columns) < 2 or len(df) < 5:
            return Advice("unavailable", "相似分组至少需要两列可用数值信息及五条记录。")
        return Advice(
            status,
            f"建议聚类：这项任务不预测某一列，而是按 {len(columns)} 列数值信息把记录分成相似组。",
            task,
        )
    if target not in summary["possible_target_columns"][task]:
        return Advice("unavailable", "建议的结果列不符合该任务。请核对字段后手动选择。")
    if task == "forecasting":
        time_column, horizon = payload.get("time_column"), payload.get("horizon")
        if (
            time_column not in summary["possible_time_columns"]
            or type(horizon) is not int
        ):
            return Advice("clarify", "请确认时间列，以及要预测未来多少期。")
        plan = build_forecast_plan(df, target, time_column, horizon)
        if plan.blockers:
            return Advice("unavailable", plan.blockers[0])
        basis = (
            f"建议时间序列预测：按「{time_column}」的{plan.frequency_label}间隔，"
            f"用「{target}」的历史数值预测未来 {horizon} 期。"
        )
        return Advice(status, basis, task, target, time_column, horizon)
    count = summary["columns"][target]["non_missing"]
    if count < 30:
        return Advice("unavailable", "当前任务至少需要 30 条有历史结果的记录。")
    if task == "classification" and df[target].value_counts().min() < 4:
        return Advice(
            "unavailable", "其中一类历史结果少于 4 条，当前无法完成训练和验证。"
        )
    if not recommend_features(df, task, target, None).available:
        return Advice("unavailable", "找到历史结果列，但表中缺少可用于建模的输入列。")
    if task == "classification":
        message = (
            f"建议分类：用「{target}」判断记录属于两种类别中的哪一种；两类数据都足够训练。"
            "若它实际是连续数值，请改选回归。"
        )
    else:
        message = (
            f"建议回归：把「{target}」作为要预测的数值结果（有 {count} 条记录）。"
            "如果它表示类别或编号，而不是连续测量值，请改选分类。"
        )
    return Advice(status, message, task, target)


def request_advice(df: pd.DataFrame, goal: str, clarification: str = "") -> Advice:
    key = os.getenv("SILICONFLOW_API_KEY", "").strip()
    if not key:
        raise RuntimeError("请先在服务端配置 SILICONFLOW_API_KEY。")
    summary = _table_summary(df)
    skill = (
        files("simple_agent")
        .joinpath("skills/task_advisor/SKILL.md")
        .read_text(encoding="utf-8")
    )
    messages = [
        {"role": "system", "content": skill},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "goal": goal[:GOAL_LIMIT],
                    "clarification": clarification[:GOAL_LIMIT],
                    "table": summary,
                },
                ensure_ascii=False,
            ),
        },
    ]
    try:
        content = json.loads(chat_completion(messages, max_tokens=550, json_mode=True))
        return _validate_advice(content, df, summary)
    except (ValueError, TypeError):
        raise RuntimeError("AI 建议未通过校验，可以重试或继续手动配置。") from None
