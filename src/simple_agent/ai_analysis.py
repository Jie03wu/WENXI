"""AI interpretation of verified experiment summaries."""

from __future__ import annotations

import json
from importlib.resources import files

from simple_agent.model_api import chat_completion


def factual_summary(summary: dict) -> str:
    """A computed summary that remains available without an API key."""
    if summary["task"] == "clustering":
        score = summary["candidate_comparison"][0]["silhouette"]
        return (
            f"本次把 {summary['rows']} 条记录分成 {summary['selected_groups']} 组。"
            f"分组的轮廓分数为 {score:.3f}，反映组内是否相近、组间是否分开。"
            "可以结合每组特点判断这个分法是否有用。"
        )
    if summary["task"] == "forecasting":
        return (
            f"用 {summary['cv_folds']} 段历史回测选出了{summary['selected_model']}。"
            f"最后 {summary['holdout_rows']} 期的平均绝对误差为 {summary['holdout']['mae']:.3g}，"
            f"最近一期基线为 {summary['baseline_holdout_mae']:.3g}。"
            f"用全部历史重新拟合后，生成了未来 {summary['horizon']} 期的预测。"
        )
    holdout = summary["holdout"]
    winner = summary["candidate_comparison"][0]
    if summary["task"] == "classification":
        return (
            f"训练部分按各类平均识别率选择了{summary['selected_model']}。"
            f"在 {summary['holdout_rows']} 条测试记录上，"
            f"整体识别率为 {holdout['accuracy']:.1%}，"
            f"各类平均识别率为 {holdout['balanced_accuracy']:.1%}。"
        )
    return (
        f"训练集内 {summary['cv_folds']} 折交叉验证按 MAE 选择了"
        f"{summary['selected_model']}（CV MAE {winner['cv_mae']:.3f}）。"
        f"在 {summary['holdout_rows']} 行测试数据上，"
        f"MAE {holdout['mae']:.3f}、RMSE {holdout['rmse']:.3f}、"
        f"R² {holdout['r2']:.3f}。这些数字只描述当前数据和划分。"
    )


def explain_run(summary: dict) -> str:
    """Explain one experiment using only its structured, verified summary."""
    skill = (
        files("simple_agent")
        .joinpath("skills/result_interpreter/SKILL.md")
        .read_text(encoding="utf-8")
    )
    messages = [
        {"role": "system", "content": skill},
        {
            "role": "user",
            "content": json.dumps(summary, ensure_ascii=False, allow_nan=False),
        },
    ]
    return chat_completion(messages, max_tokens=700)
