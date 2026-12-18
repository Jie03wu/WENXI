"""WENXI's Streamlit presentation layer for the shared modeling engine."""

from __future__ import annotations

import json
from dataclasses import asdict
from html import escape
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from simple_agent.ai_analysis import explain_run, factual_summary
from simple_agent.analysis_plan import (
    SPLIT_LABELS,
    TASK_LABELS,
    AnalysisPlan,
    TaskContext,
    build_analysis_plan,
    build_forecast_plan,
    inspect_task,
    recommend_features,
)
from simple_agent.data_import import is_leading_zero_text
from simple_agent.task_advisor import GOAL_LIMIT, Advice, advisor_enabled, request_advice
from simple_agent.tabular import (
    TASK_METHODS,
    experiment_key,
    run_experiment,
)

from simple_agent.import_ui import (
    accept_import,
    read_context as _read_context,
    source_preview,
    upload_control as _upload_control,
)
from simple_agent.model_api import model_name
from simple_agent.data_import import ReadSettings, build_import

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STEP_LABELS = (
    ("data", "01  准备数据"),
    ("config", "02  说明问题"),
    ("compare", "03  自动分析"),
    ("diagnose", "04  看结论"),
    ("analysis", "05  详情与导出"),
)


def _clear_experiment() -> None:
    for key in ("experiment", "experiment_key", "analysis", "result_steps"):
        st.session_state.pop(key, None)


def _finish_analysis() -> None:
    """End the current in-memory workflow so the next start is a fresh upload."""
    for key in (
        "active_upload",
        "import_context",
        "editing_import",
        "data_ready",
        "confirmed_dataset_id",
        "config_draft",
        "task_advice",
        "advisor_config_pending",
        "replacing_upload",
        "initial_upload",
        "replacement_upload",
        "last_work_view",
        "data_section",
    ):
        st.session_state.pop(key, None)
    for key in list(st.session_state):
        if key.startswith(
            (
                "import-",
                "preview-",
                "sheet-",
                "task-",
                "target-",
                "split-",
                "independent-",
                "features-",
                "missing-policy-",
                "forecast-",
                "advisor-",
                "profile-",
                "category-profile-",
                "describe-",
                "quality-",
                "pair-",
            )
        ):
            st.session_state.pop(key, None)
    _clear_experiment()
    _go("home")


def _available_steps() -> set[str]:
    """Reading data and explicitly continuing are separate workflow events."""
    steps = {"data"}
    context = st.session_state.get("import_context")
    if (
        context is None
        or context["quality"]["status"] == "blocked"
        or st.session_state.get("confirmed_dataset_id") != context["file_id"]
        or st.session_state.get("editing_import")
        or st.session_state.get("replacing_upload")
    ):
        return steps
    steps.add("config")
    if st.session_state.get("experiment") is not None:
        steps.update(st.session_state.get("result_steps", ()))
    return steps


def _go(view: str) -> None:
    if view != "home" and view not in _available_steps():
        view = "data"
    st.session_state["view"] = view
    if view != "home":
        st.session_state["last_work_view"] = view
    st.rerun()


def _continue_data(context: dict) -> None:
    current = st.session_state.get("import_context")
    if (
        current is None
        or current["file_id"] != context["file_id"]
        or current["quality"]["status"] == "blocked"
        or st.session_state.get("editing_import")
        or st.session_state.get("replacing_upload")
    ):
        return
    st.session_state["confirmed_dataset_id"] = current["file_id"]
    _go("config")


def _continue_result(view: str) -> None:
    previous = {"diagnose": "compare", "analysis": "diagnose"}[view]
    if previous not in _available_steps():
        _go("data")
    steps = set(st.session_state.get("result_steps", ()))
    steps.add(view)
    st.session_state["result_steps"] = tuple(sorted(steps))
    _go(view)


def _brand(view: str) -> None:
    brand, action = st.columns([5, 1], vertical_alignment="center")
    with brand:
        st.html(
            '<div class="wx-brand"><div class="wx-brand-mark">问</div>'
            '<div><div class="wx-brand-name">WENXI</div>'
            '<div class="wx-brand-sub">问析 · 数据分析工作台</div></div>'
            '<div class="wx-brand-note">ONE TABLE · ONE COMPLETE WORKFLOW</div></div>'
        )
    with action:
        if view != "home" and st.button("返回首页", use_container_width=True):
            _go("home")


def _page_heading(kicker: str, title: str, description: str) -> None:
    st.html(
        f'<div class="wx-eyebrow">{kicker}</div>'
        f'<div class="wx-page-title">{title}</div>'
        f'<div class="wx-page-subtitle">{description}</div>'
    )


def _stepper(view: str) -> None:
    available = _available_steps()
    with st.container(key="workflow-navigation"):
        st.html(
            '<div class="wx-section-note">按步骤继续，也可以返回已经打开的步骤。</div>'
        )
        columns = st.columns(5, gap="small")
        for column, (step, label) in zip(columns, STEP_LABELS, strict=True):
            enabled = step in available
            with column:
                if st.button(
                    label,
                    key=f"step-{step}",
                    type="primary" if view == step else "secondary",
                    disabled=not enabled,
                    use_container_width=True,
                ):
                    _go(step)
                if step == view:
                    status = "当前步骤"
                elif step == "data" and "config" in available:
                    status = "已确认"
                else:
                    status = "可返回" if enabled else "未解锁"
                st.caption(status)


def _home(*, public_demo: bool = False) -> None:
    left, right = st.columns([1.1, 0.9], gap="large", vertical_alignment="center")
    with left:
        st.html(
            '<div class="wx-hero-copy">'
            '<div class="wx-eyebrow">WENXI / 问析</div>'
            '<div class="wx-display">让一张表，<br>得到一份<em>看得懂</em>的结论。</div>'
            '<div class="wx-hero-lead">上传 CSV 或 Excel，告诉问析你想知道什么；'
            "平台会自动比较多种合适的方法，说明结果、可信度和需要注意的数据问题。</div>"
            '<div class="wx-hero-foot">支持回归、分类、相似分组和时间序列预测；算法由问析自动选择和比较。</div>'
            "</div>"
        )
        label = (
            "继续当前分析  →"
            if st.session_state.get("active_upload")
            else "立即开始使用  →"
        )
        if st.button(label, type="primary", key="start-work", use_container_width=True):
            destination = st.session_state.get("last_work_view", "data")
            if destination in {
                "compare",
                "diagnose",
                "analysis",
            } and not st.session_state.get("experiment"):
                destination = "data"
            _go(destination)
        st.caption(
            "在线体验提供月销量、房价、客户流失和零售客群四份示例，无需准备文件。"
            if public_demo
            else "可以先看看数据，暂时不需要选择目标列或算法。"
        )
    with right:
        st.html(
            '<div class="wx-visual" aria-label="从表格到结论的流程示意">'
            '<div class="wx-visual-label">DATA → COMPARE → ANSWER</div>'
            '<div class="wx-sheet"><div class="wx-sheet-head">'
            '<span class="wx-dot"></span><span class="wx-dot"></span>'
            '<span class="wx-dot"></span><span class="wx-sheet-title">YOUR TABLE</span>'
            '</div><div class="wx-sheet-row"><span class="wx-sheet-cell purple"></span>'
            '<span class="wx-sheet-cell"></span><span class="wx-sheet-cell short"></span></div>'
            '<div class="wx-sheet-row"><span class="wx-sheet-cell"></span>'
            '<span class="wx-sheet-cell short"></span><span class="wx-sheet-cell purple"></span></div>'
            '<div class="wx-sheet-row"><span class="wx-sheet-cell short"></span>'
            '<span class="wx-sheet-cell"></span><span class="wx-sheet-cell"></span></div>'
            '</div><div class="wx-result"><div class="wx-result-kicker">WENXI / REPORT</div>'
            '<div class="wx-result-title">有依据的结果解读</div>'
            '<div class="wx-result-line"></div><div class="wx-result-line"></div>'
            "</div></div>"
        )
    st.html(
        '<div class="wx-section-note wx-feature-grid">一次完整分析，从这里开始</div>'
    )
    cards = (
        (
            "01 / CHECK",
            "准备数据",
            "确认表格能否支持分析，重要的数据问题会被标出来。",
        ),
        (
            "02 / COMPARE",
            "自动比较",
            "根据你的问题试跑多种方法，并用真实数据比较效果。",
        ),
        (
            "03 / EXPLAIN",
            "得到结论",
            "先看主要发现和限制，再查看依据并下载结果。",
        ),
    )
    for column, (index, title, description) in zip(st.columns(3), cards, strict=True):
        with column:
            st.html(
                '<div class="wx-feature">'
                f'<div class="wx-feature-index">{index}</div>'
                f'<div class="wx-feature-title">{title}</div>'
                f'<div class="wx-feature-text">{description}</div></div>'
            )


def _open_data_evidence(file_id: str, choice: str, field: str | None = None) -> None:
    """Navigate before widgets are rendered, preserving the current experiment."""
    st.session_state["data_section"] = "描述性统计与分析"
    st.session_state[f"describe-choice-{file_id}"] = choice
    if field is not None:
        prefix = "profile" if choice == "数值分布" else "category-profile"
        st.session_state[f"{prefix}-{file_id}"] = field


def _open_raw_preview(file_id: str) -> None:
    st.session_state["data_section"] = "数据预览"
    st.session_state[f"preview-layer-{file_id}"] = "文件读取内容"
    st.session_state[f"preview-source-{file_id}"] = True


def _open_import_settings() -> None:
    st.session_state["editing_import"] = True


def _finding_source_records(context: dict, issue: dict) -> None:
    """Show real affected records alongside their source positions."""
    if issue["kind"] not in {
        "missing",
        "nonfinite",
        "tails",
        "missing_marker",
        "mixed_numeric",
        "leading_zero",
    }:
        return
    raw = issue["kind"] in {"missing_marker", "mixed_numeric", "leading_zero"}
    data = context["read_df"] if raw else context["df"]
    fields = [field for field in issue["fields"] if field in data]
    if not fields:
        return
    mask = pd.Series(False, index=data.index)
    for field in fields:
        series = data[field]
        if issue["kind"] == "missing":
            mask |= series.isna()
        elif issue["kind"] == "nonfinite":
            mask |= series.notna() & ~np.isfinite(series)
        elif issue["kind"] == "tails":
            finite = series.replace([np.inf, -np.inf], np.nan)
            first, third = finite.quantile([0.25, 0.75])
            width = third - first
            mask |= (finite < first - 1.5 * width) | (finite > third + 1.5 * width)
        elif issue["kind"] == "missing_marker":
            mask |= series.map(
                lambda value: (
                    isinstance(value, str)
                    and value.strip().lower()
                    in {"na", "null", "nan", "none", "n/a", "#n/a"}
                )
            )
        elif issue["kind"] == "leading_zero":
            mask |= series.map(is_leading_zero_text)
        else:
            mask |= series.notna() & ~series.map(
                lambda value: isinstance(value, str) and not value.strip()
            )
    with st.expander(f"查看相关记录与源位置 · {int(mask.sum())} 行，最多展示 20 行"):
        st.html(
            '<div class="wx-evidence-table">'
            + source_preview(context, raw=raw, indices=data.index[mask]).to_html(
                index=False, escape=True
            )
            + "</div>"
        )


def _finding_copy(context: dict, issue: dict) -> tuple[str, str, str]:
    """Present computed findings plainly while keeping their original evidence."""
    quality = context["quality"]
    copy = {
        "missing": (
            "有些内容没有填写",
            f"{len(issue['fields'])} 列共有 {quality['missing_cells']} 个空值。",
            "可以先看看缺在哪些记录；使用这列时如何处理，会在下一步说明。",
        ),
        "duplicates": (
            "有内容完全相同的记录",
            f"有 {quality['duplicate_rows']} 行与前面的某行完全相同。",
            "可能是重复录入，也可能是真实观测。系统没有删除，请按需核对。",
        ),
        "tails": (
            "少量数值离大多数记录较远",
            f"按当前统计规则，{len(issue['fields'])} 列有值得查看的两端取值。",
            "这不代表数据错误。可以先看分布，再结合数据来源判断。",
        ),
        "cardinality": (
            "有些列的不同取值较多",
            f"{len(issue['fields'])} 列各有超过 100 个不同取值。",
            "可能是编号、日期或文字记录。先看看内容，下一步再决定是否使用。",
        ),
        "nonfinite": (
            "有些数值无法直接用于当前模型",
            issue["message"].replace("无穷值", "inf 等非有限数值"),
            "可以继续查看数据；后续使用这些列时，需要修正源表或取消选择。",
        ),
        "constant": (
            issue["title"],
            issue["message"],
            "这些内容可以保留。是否能帮助预测，要结合下一步的任务判断。",
        ),
        "missing_marker": (
            "部分文字可能表示未填写",
            issue["message"],
            "当前保留原文。如果确实表示缺失，可调整读取方式后确认。",
        ),
        "mixed_numeric": (
            "同一列混有数字和其他内容",
            issue["message"],
            "可能是合法文字，也可能是录入差异。先查看记录，系统不强制转成数字。",
        ),
    }
    return copy.get(issue["kind"], (issue["title"], issue["message"], issue["advice"]))


def _quality_finding(context: dict, issue: dict, index: int) -> None:
    df, file_id = context["df"], context["file_id"]
    tone, label, symbol = {
        "blocker": ("rose", "需要先解决", "!"),
        "warning": ("peach", "建议看一下", "◌"),
        "info": ("lilac", "其他观察", "·"),
    }[issue["level"]]
    title, message, advice = _finding_copy(context, issue)
    with st.container(border=True, key=f"quality-finding-{index}"):
        st.html(
            f'<div class="wx-finding-heading"><span class="wx-finding-icon wx-tone-{tone}">{symbol}</span>'
            f"<div><small>{label}</small><strong>{escape(title)}</strong></div></div>"
            f'<div class="wx-finding-fact">{escape(message)}</div>'
            f'<div class="wx-finding-advice">{escape(advice)}</div>'
        )
        with st.expander("查看检查依据与详细说明"):
            st.caption(issue["message"])
            st.caption(issue["advice"])
        if issue["details"] and (
            issue["kind"] != "constant" or len(issue["details"]) > 1
        ):
            with st.expander(f"查看涉及的 {len(issue['details'])} 个字段及数量"):
                st.html(
                    '<div class="wx-evidence-table">'
                    + pd.DataFrame(issue["details"]).to_html(index=False, escape=True)
                    + "</div>"
                )
        if issue["kind"] == "duplicates":
            with st.expander("查看重复记录（含首次出现的记录）"):
                repeated = df.loc[df.duplicated(keep=False)]
                st.caption(
                    f"共 {len(repeated)} 行属于重复组；下面最多显示前 20 行。本页未删除这些记录。"
                )
                st.html(
                    '<div class="wx-evidence-table">'
                    + source_preview(context, indices=repeated.index).to_html(
                        index=False, escape=True
                    )
                    + "</div>"
                )
        if issue["kind"] in {
            "missing_marker",
            "mixed_numeric",
            "delimiter_hint",
            "leading_zero",
        }:
            st.button(
                "查看读取后记录  ↗",
                key=f"quality-raw-{index}",
                on_click=_open_raw_preview,
                args=(file_id,),
            )
            if issue["kind"] in {"missing_marker", "delimiter_hint"}:
                st.button(
                    "调整读取规则  ↗",
                    key=f"quality-settings-{index}",
                    on_click=_open_import_settings,
                )
        _finding_source_records(context, issue)
        fields = issue["fields"]
        if issue["kind"] == "missing":
            st.button(
                "查看缺失分布  ↗",
                key=f"quality-open-{index}",
                on_click=_open_data_evidence,
                args=(file_id, "缺失分布"),
            )
        elif issue["kind"] in {"tails", "constant", "cardinality"}:
            numeric = {row["列名"] for row in context["quality"]["numeric_summary"]}
            categories = {
                row["列名"] for row in context["quality"]["categorical_summary"]
            }
            available = [
                field for field in fields if field in numeric or field in categories
            ]
            if available:
                field = available[0]
                if len(available) > 1:
                    field = st.selectbox(
                        "查看哪个字段？",
                        available,
                        key=f"quality-field-{index}-{file_id}",
                    )
                choice = "数值分布" if field in numeric else "取值频数"
                st.button(
                    "查看该字段分布  ↗",
                    key=f"quality-open-{index}",
                    on_click=_open_data_evidence,
                    args=(file_id, choice, field),
                )
        elif issue["kind"] == "nonfinite":
            st.button(
                "查看字段统计  ↗",
                key=f"quality-open-{index}",
                on_click=_open_data_evidence,
                args=(file_id, "统计明细"),
            )


def _data_health(context: dict) -> None:
    quality = context["quality"]
    blocked = quality["status"] == "blocked"
    title = "表格已读取，但没有可分析的记录" if blocked else "表格已读取"
    note = (
        "可以查看列名和文件内容；请补充记录或检查读取方式后再继续。"
        if blocked
        else "先看看基本情况和需要关注的内容，也可以切换到统计图表或数据预览。"
    )
    st.html(
        f'<div class="wx-import-status {"wx-import-blocked" if blocked else ""}">'
        '<span class="wx-import-symbol">▦</span><div>'
        f"<strong>{title}</strong><p>{note}</p></div></div>"
        '<div class="wx-mini-heading">这张表的基本情况</div>'
    )
    total_cells = quality["rows"] * quality["columns"]
    missing_rate = quality["missing_cells"] / total_cells if total_cells else 0
    duplicate_rate = (
        quality["duplicate_rows"] / quality["rows"] if quality["rows"] else 0
    )
    stats = (
        ("数据行数", f"{quality['rows']:,}", "一行通常是一条记录", "▦", "lilac"),
        ("数据列数", f"{quality['columns']:,}", "一列是一项信息", "▥", "mint"),
        (
            "缺失内容",
            f"{quality['missing_cells']:,}",
            "格 · 按当前读取规则计数",
            "◌",
            "peach",
        ),
        (
            "重复记录",
            f"{quality['duplicate_rows']:,}",
            "行 · 与前面的记录完全相同",
            "⧉",
            "blue",
        ),
    )
    with st.container(key="data-summary"):
        for column, (label, value, unit, symbol, tone) in zip(
            st.columns(4, gap="small"), stats, strict=True
        ):
            with column:
                st.html(
                    f'<div class="wx-data-stat wx-tone-{tone}"><div class="wx-data-stat-icon">{symbol}</div>'
                    f'<div class="wx-data-stat-label">{label}</div><div class="wx-data-stat-value">{value}</div>'
                    f'<div class="wx-data-stat-unit">{unit}</div></div>'
                )
    st.caption(
        "统计基于当前分析数据。查看下面的提示，可以核对缺失内容和重复记录的位置。"
    )
    with st.expander(f"字段概览 · {len(quality.get('field_profiles', []))} 个源字段"):
        st.caption("字段就是列。读取类型表示系统如何读取这列，不代表它的业务用途。")
        profiles = pd.DataFrame(quality.get("field_profiles", []))
        st.dataframe(
            profiles.reindex(
                columns=["字段", "读取类型", "样例（读取后）", "空值数", "类型提示"]
            ).rename(
                columns={
                    "字段": "列名",
                    "样例（读取后）": "内容示例",
                    "空值数": "缺失数量",
                }
            ),
            hide_index=True,
            width="stretch",
        )
    issues = quality["issues"]
    st.html('<div class="wx-mini-heading">需要关注的内容</div>')
    if not issues:
        st.html(
            '<div class="wx-clear-note">本次检查未发现缺失内容或完全重复记录。仍可通过数据预览核对实际内容。</div>'
        )
    else:
        st.caption(
            "提示不代表数据一定有错。先看具体内容，使用哪些列和如何处理在下一步说明。"
        )
        priority = {"blocker": 0, "warning": 1, "info": 2}
        ordered = list(
            enumerate(sorted(issues, key=lambda item: priority[item["level"]]))
        )
        for index, issue in ordered:
            if issue["level"] == "info":
                continue
            _quality_finding(context, issue, index)
        observations = [
            (index, issue) for index, issue in ordered if issue["level"] == "info"
        ]
        if not any(issue["level"] != "info" for issue in issues):
            st.caption("没有需要优先处理的读取问题，下面还有一些可选查看的观察。")
        if observations:
            with st.expander(f"其他观察 · {len(observations)} 项，按需查看"):
                for index, issue in observations:
                    _quality_finding(context, issue, index)

    cleanup = context["cleanup"]
    with st.expander("读取规则、整理变化与源位置"):
        st.caption(
            f"缺失内容占全部单元格 {missing_rate:.1%}；重复记录占全部行 {duplicate_rate:.1%}。"
            "重复数量不含每组首次出现的记录。"
        )
        st.markdown("**完整字段信息**")
        st.dataframe(profiles, hide_index=True, width="stretch")
        before, after = cleanup["before"], cleanup["after"]
        st.write(
            f"读取后：{before['rows']} 条记录、{before['columns']} 列、{before['missing_cells']} 个空白单元格。"
        )
        st.write(
            f"整理后：{after['rows']} 条记录、{after['columns']} 列、{after['missing_cells']} 个空值单元格。"
        )
        st.caption(
            "读取后空白数包含空单元格／空字符串；纯空格和已确认的缺失标记另有记录。移除全空行列也会改变空值总数。"
        )
        st.write(
            f"纯空格文本转为空值 {cleanup['normalized_blank_cells']} 处；按确认标记转空值 {len(cleanup['marker_cells'])} 处；忽略全空行 {cleanup['removed_empty_rows']} 行、全空列 {len(cleanup['removed_empty_columns'])} 列。"
        )
        for label, records in (
            ("纯空格整理位置", cleanup["blank_cells"]),
            ("缺失标记位置", cleanup["marker_cells"]),
            ("忽略的全空行", cleanup["removed_row_positions"]),
            (
                "读取时跳过的 CSV 物理空行（不计入整理行数）",
                context["read_report"]["skipped_blank_lines"],
            ),
        ):
            if records:
                st.markdown(f"**{label} · {len(records)} 项，展示前 20 项**")
                st.dataframe(
                    pd.DataFrame(records)
                    .drop(columns=["record_id", "field_id"], errors="ignore")
                    .rename(
                        columns={
                            "source_position": "源位置",
                            "source_row": "源起始行",
                            "source_row_end": "源结束行",
                            "source_column": "源列",
                            "field": "字段",
                            "sheet": "工作表",
                            "status": "处理状态",
                        }
                    )
                    .head(20),
                    hide_index=True,
                    width="stretch",
                )
        if cleanup["removed_empty_columns"]:
            st.text("忽略的全空列：" + "、".join(cleanup["removed_empty_columns"]))
        if context["header_changes"]:
            st.markdown("**已确认的表头名称映射**")
            st.dataframe(
                pd.DataFrame(context["header_changes"]),
                hide_index=True,
                width="stretch",
            )
        st.caption(
            "原文件保留于当前会话；读取结果保留原表示，统计和第二步使用整理后的数据。没有删除重复记录、尾部值或高基数字段，也未学习填补值或标准化参数。"
        )


def _descriptive_statistics(context: dict) -> None:
    """One descriptive question and its evidence at a time."""
    quality, df = context["quality"], context["df"]
    if quality["status"] == "blocked":
        st.info(
            "整理后没有足够的记录或字段可绘图。仍可在数据预览查看读取后的表头及空白整理说明。"
        )
        return
    numeric = [row["列名"] for row in quality["numeric_summary"]]
    category = [
        column
        for column in df
        if not pd.api.types.is_datetime64_any_dtype(df[column])
        and df[column].notna().any()
        and (
            not pd.api.types.is_numeric_dtype(df[column])
            or df[column].nunique(dropna=True) <= 20
        )
    ]
    st.caption("选择想了解的问题，再查看相应的统计量和图表。这些查看不会修改数据。")
    menu, result = st.columns([1.3, 3], gap="medium")
    with menu, st.container(key="describe-menu"):
        st.html(
            '<div class="wx-menu-heading"><span>✳</span><div>'
            "<strong>想了解什么？</strong><small>选一个视角，右侧看结果</small>"
            "</div></div>"
        )
        choices = (
            ("缺失分布", "✦", "哪些列没有填写完整", True, ""),
            (
                "数值分布",
                "◒",
                "数值大多在哪里，相差大不大",
                bool(numeric),
                "没有有效的数值字段",
            ),
            (
                "取值频数",
                "▥",
                "哪些内容出现得最多",
                bool(category),
                "没有适合频数展示的字段",
            ),
            (
                "变量关系",
                "↗",
                "两列是否有一起变化的迹象",
                len(numeric) >= 2,
                "有效数值字段不足两列",
            ),
            ("统计明细", "▤", "每列的具体统计量", True, ""),
        )
        choice_key = f"describe-choice-{context['file_id']}"
        if choice_key not in st.session_state:
            st.session_state[choice_key] = "缺失分布"
        for title, symbol, description, available, reason in choices:
            if st.button(
                f"{symbol}  {title}",
                key=f"describe-{title}-{context['file_id']}",
                type="primary"
                if st.session_state[choice_key] == title
                else "secondary",
                disabled=not available,
                use_container_width=True,
            ):
                st.session_state[choice_key] = title
                st.rerun()
            st.html(
                '<div class="wx-menu-desc'
                f'{" wx-menu-desc-muted" if not available else ""}">'
                f"{description if available else reason}</div>"
            )
        choice = st.session_state[choice_key]
        st.html('<div class="wx-menu-foot">✧ 统计量基于导入后的整张表</div>')
    with result:
        if choice == "缺失分布":
            st.subheader("缺失分布")
            st.caption(
                "查看空值集中在哪些字段；字段类型与具体取值请在数据概况或预览中查看。"
            )
            missing = (
                pd.DataFrame(
                    [
                        {"字段": row["列名"], "缺失率": row["缺失率"]}
                        for row in quality["column_summary"]
                        if row["缺失率"] > 0
                    ]
                ).sort_values("缺失率", ascending=False)
                if quality["missing_cells"]
                else pd.DataFrame()
            )
            with st.container(border=True):
                st.markdown("**字段缺失率**")
                if missing.empty:
                    st.success("当前整理后的所有字段均无空值。")
                else:
                    chart = (
                        alt.Chart(missing.head(10))
                        .mark_bar(color="#E8B56C", cornerRadiusEnd=4)
                        .encode(
                            x=alt.X(
                                "缺失率:Q",
                                title="缺失比例",
                                axis=alt.Axis(format=".0%"),
                            ),
                            y=alt.Y("字段:N", title=None, sort="-x"),
                            tooltip=["字段:N", alt.Tooltip("缺失率:Q", format=".1%")],
                        )
                    )
                    _show_profile_chart(
                        chart, min(360, 80 + 27 * min(len(missing), 10))
                    )
                    st.caption(
                        "最多展示缺失率最高的 10 列；分母为当前整理后的记录数。没有自动填补。"
                    )
        elif choice == "数值分布":
            st.subheader("数值分布")
            st.caption("看一个数值字段的中心、波动与尾部。")
            if not numeric:
                st.info("没有可绘制的数值字段。")
            else:
                field = st.selectbox(
                    "选择数值字段", numeric, key=f"profile-{context['file_id']}"
                )
                row = next(r for r in quality["numeric_summary"] if r["列名"] == field)
                values = df[field].replace([np.inf, -np.inf], np.nan).dropna()
                spread = f"{row['标准差']:.3g}" if pd.notna(row["标准差"]) else "不适用"
                st.caption(
                    f"有限非空值 {len(values)} 条；空值 {int(df[field].isna().sum())} 条；无穷值 {quality['nonfinite_by_column'].get(field, 0)} 条。图表仅使用有限非空值。"
                )
                if len(values) == 1:
                    st.info("只有一个有限取值，标准差不适用；图形仅用于查看该取值。")
                st.html(
                    '<div class="wx-stat-strip">'
                    f"<div><span>有效记录</span><strong>{len(values):,}</strong></div>"
                    f"<div><span>均值</span><strong>{row['均值']:.3g}</strong></div>"
                    f"<div><span>中位数</span><strong>{row['中位数']:.3g}</strong></div>"
                    f"<div><span>标准差</span><strong>{spread}</strong></div>"
                    f"<div><span>范围</span><strong>{row['最小值']:.3g}–{row['最大值']:.3g}</strong></div>"
                    "</div>"
                )
                plot = pd.DataFrame(
                    {"数值": values.to_numpy(dtype=float), "字段": field}
                )
                with st.container(border=True):
                    st.markdown("**直方图 · 取值集中在哪里？**")
                    hist = (
                        alt.Chart(plot)
                        .mark_bar(color="#765AD9")
                        .encode(
                            x=alt.X("数值:Q", bin=alt.Bin(maxbins=18), title=field),
                            y=alt.Y("count():Q", title="记录数"),
                            tooltip=[alt.Tooltip("count():Q", title="记录数")],
                        )
                    )
                    median = (
                        alt.Chart(pd.DataFrame({"中位数": [row["中位数"]]}))
                        .mark_rule(color="#D48C61", strokeWidth=2)
                        .encode(x="中位数:Q", tooltip=["中位数:Q"])
                    )
                    _show_profile_chart(hist + median, 255)
                    st.caption("柱子表示各取值区间的记录数；橙线是中位数。")
                with st.container(border=True):
                    st.markdown("**箱线图 · 四分位与尾部**")
                    box = (
                        alt.Chart(plot)
                        .mark_boxplot(color="#76B8A4", size=38)
                        .encode(
                            x=alt.X("数值:Q", title=field, scale=alt.Scale(zero=False)),
                            y=alt.Y("字段:N", title=None),
                        )
                    )
                    _show_profile_chart(box, 145)
                    st.caption(
                        f"25% 分位 {row['25%']:.3g} · 75% 分位 {row['75%']:.3g} · "
                        f"IQR 规则标记 {row['IQR 可疑值数']} 个尾部值；不会自动删除。"
                    )
        elif choice == "取值频数":
            st.subheader("取值频数")
            st.caption(
                "查看常见取值及其比例；数值编码、布尔和文本都不自动代表业务类别。"
            )
            if not category:
                st.info("没有适合频数展示的字段。")
            else:
                field = st.selectbox(
                    "选择频数字段",
                    category,
                    key=f"category-profile-{context['file_id']}",
                )
                counts = df[field].value_counts(dropna=False)
                actual_labels = {
                    str(value) for value in counts.index if pd.notna(value)
                }
                missing_label = "〈缺失单元格〉"
                while missing_label in actual_labels:
                    missing_label += "·系统标记"
                counts.index = [
                    str(value) if pd.notna(value) else missing_label
                    for value in counts.index
                ]
                top = counts.head(10)
                freq = pd.DataFrame(
                    {
                        "取值": top.index.astype(str),
                        "记录数": top.to_numpy(),
                        "占比": top.to_numpy() / len(df),
                    }
                )
                st.metric("不同取值", int(df[field].nunique(dropna=True)))
                with st.container(border=True):
                    chart = (
                        alt.Chart(freq)
                        .mark_bar(color="#76B8A4", cornerRadiusEnd=4)
                        .encode(
                            x=alt.X(
                                "占比:Q",
                                title="占全部记录的比例",
                                axis=alt.Axis(format=".0%"),
                            ),
                            y=alt.Y("取值:N", title=None, sort="-x"),
                            tooltip=[
                                "取值:N",
                                "记录数:Q",
                                alt.Tooltip("占比:Q", format=".1%"),
                            ],
                        )
                    )
                    _show_profile_chart(chart, min(360, 80 + 27 * len(freq)))
                    st.caption(
                        f"最多显示前 10 个取值，合计占全部记录 {float(top.sum() / len(df)):.1%}。空值单独计数，共 {int(df[field].isna().sum())} 条，不与真实文本混合。"
                    )
                st.dataframe(
                    freq.assign(占比=freq["占比"] * 100),
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "占比": st.column_config.NumberColumn("占比", format="%.1f%%")
                    },
                )
        elif choice == "变量关系":
            st.subheader("变量关系")
            st.caption("看两个数值字段是否有可见的共同变化模式；不据此推断因果。")
            if len(numeric) < 2:
                st.info("至少需要两个有有效取值的数值字段。")
            else:
                x, y = st.columns(2)
                with x:
                    first = st.selectbox(
                        "横轴字段", numeric, key=f"pair-x-{context['file_id']}"
                    )
                with y:
                    second = st.selectbox(
                        "纵轴字段", numeric, index=1, key=f"pair-y-{context['file_id']}"
                    )
                if first == second:
                    st.info("请选择两个不同字段。")
                else:
                    pair = (
                        df[[first, second]].replace([np.inf, -np.inf], np.nan).dropna()
                    )
                    if pair.empty:
                        st.info("这两个字段没有同时有效的记录。")
                    else:
                        st.caption(f"同时有值的记录：{len(pair):,} 行。")
                        if len(pair) > 2000:
                            pair = pair.sample(2000, random_state=42)
                            st.caption("图中固定抽样 2,000 行。")
                        chart = (
                            alt.Chart(
                                pair.rename(columns={first: "横轴", second: "纵轴"})
                            )
                            .mark_circle(size=65, color="#765AD9", opacity=0.55)
                            .encode(
                                x=alt.X(
                                    "横轴:Q", title=first, scale=alt.Scale(zero=False)
                                ),
                                y=alt.Y(
                                    "纵轴:Q", title=second, scale=alt.Scale(zero=False)
                                ),
                                tooltip=["横轴:Q", "纵轴:Q"],
                            )
                        )
                        with st.container(border=True):
                            _show_profile_chart(chart, 340)
        else:
            st.subheader("统计明细")
            st.caption("逐列查看字段类型、非空数、缺失率以及数值或类别摘要。")
            for title, rows in (
                ("数值字段", quality["numeric_summary"]),
                ("非数值字段", quality["categorical_summary"]),
            ):
                if rows:
                    with st.expander(title, expanded=True):
                        st.dataframe(
                            pd.DataFrame(rows), hide_index=True, width="stretch"
                        )
            st.caption("IQR 标记是探索线索，不是数据错误判定。")


def _show_profile_chart(chart: alt.TopLevelMixin, height: int) -> None:
    styled = (
        chart.properties(height=height)
        .configure_view(stroke=None)
        .configure_axis(labelColor="#69766F", titleColor="#536159", gridColor="#EEF0EB")
    )
    st.altair_chart(styled, width="stretch", theme=None)


def _data_preview(context: dict) -> None:
    st.subheader("数据预览")
    st.caption("核对列名、中文和具体取值，看看有没有乱码或错列。")
    layers = ["当前分析数据", "文件读取内容"]
    layer_key = f"preview-layer-{context['file_id']}"
    if st.session_state.get(layer_key) not in (None, *layers):
        st.session_state.pop(layer_key, None)
    layer = st.radio(
        "查看哪些内容？",
        layers,
        horizontal=True,
        key=layer_key,
    )
    raw = layer == "文件读取内容"
    data = context["read_df"] if raw else context["df"]
    st.caption(
        "系统刚读到的内容，便于与源文件核对；不模拟 Excel 显示格式。"
        if raw
        else "用于统计和后续分析的表格；具体整理变化可在概况页查看。"
    )
    show_source = st.checkbox(
        "显示源文件位置", key=f"preview-source-{context['file_id']}"
    )
    st.caption(f"显示前 {min(len(data), 20)} 行 · 共 {len(data):,} 行")
    st.dataframe(
        source_preview(context, raw=raw, include_source=show_source),
        hide_index=True,
        width="stretch",
    )
    if data.empty:
        st.info("这一层没有记录，仍可查看列名和读取／整理说明。")
    st.caption(
        "原上传文件在当前会话保留且未覆盖。这里只展示部分记录；质量统计基于整理后的整张表。"
    )


def _demo_examples() -> None:
    st.subheader("先用一份示例试试")
    st.caption("点击载入示例，下一步会预选对应任务。你可以调整设置后再开始分析。")
    examples = (
        ("forecasting", "预测月销量", "时序_月销量.xlsx"),
        ("regression", "估算房价", "回归_房价.xlsx"),
        ("classification", "判断客户流失", "二分类_客户流失.xlsx"),
        ("clustering", "划分零售客群", "聚类_零售客群.xlsx"),
    )
    for col, (task, label, filename) in zip(st.columns(4), examples, strict=True):
        if col.button(label, key=f"demo-{task}", width="stretch"):
            path = PROJECT_ROOT / "tests" / "fixtures" / filename
            sample = build_import(path.read_bytes(), filename, ReadSettings())
            accept_import(sample)
            st.session_state["config_draft"] = {"file_id": sample["file_id"], "task": task}
            st.rerun()


def _data_page(*, public_demo: bool = False) -> None:
    _stepper("data")
    st.html(
        '<div class="wx-data-heading"><div class="wx-data-kicker">第一步 · 导入与查看</div>'
        '<div class="wx-data-title">先看懂这张表<span>。</span></div>'
        '<div class="wx-data-subtitle">上传后自动读取。你可以查看基本情况、统计图表和具体记录，暂时不需要选择任务或算法。</div></div>'
    )
    if public_demo:
        if not st.session_state.get("active_upload"):
            _demo_examples()
        st.caption("在线体验版在服务器上处理上传的表格。请仅使用示例或脱敏数据，勿上传个人隐私及商业机密。")
    if not _upload_control():
        return
    context = _read_context()
    if context is None:
        return
    section = st.session_state.get("data_section", "数据概况与质量")
    with st.expander("更多查看：描述性统计和数据预览", expanded=section != "数据概况与质量"):
        section = st.segmented_control(
            "数据查看导航",
            ["数据概况与质量", "描述性统计与分析", "数据预览"],
            default=(None if "data_section" in st.session_state else "数据概况与质量"),
            required=True,
            key="data_section",
            label_visibility="collapsed",
            width="stretch",
        )
        descriptions = {
            "数据概况与质量": "读到了多少内容，有哪些地方值得检查？",
            "描述性统计与分析": "按需了解数值分布、常见取值和字段关系，不必逐项查看。",
            "数据预览": "具体列名和内容有没有读对？",
        }
        st.html(f'<div class="wx-nav-description">{descriptions[section]}</div>')
    if section == "数据概况与质量":
        _data_health(context)
    elif section == "描述性统计与分析":
        _descriptive_statistics(context)
    else:
        _data_preview(context)
    st.html(
        '<div class="wx-data-handoff"><strong>确认读取正确后，就可以继续。</strong>'
        "<p>下一步再选择分析任务和使用哪些列。不必看完所有图表，也不必在这里解决所有提示。</p></div>"
    )
    pending = bool(
        st.session_state.get("editing_import")
        or st.session_state.get("replacing_upload")
    )
    if pending:
        st.info("请先应用或取消当前的读取调整，再继续。")
    elif context["quality"]["status"] == "blocked":
        st.info("当前没有可分析的记录，可以先查看文件内容或调整读取方式。")
    if st.button(
        "下一步 · 选择任务  →",
        type="primary",
        disabled=pending or context["quality"]["status"] == "blocked",
    ):
        _continue_data(context)


def _other_page_context() -> dict | None:
    if not st.session_state.get("active_upload"):
        _go("data")
    context = _read_context()
    if (
        context is None
        or context["quality"]["status"] == "blocked"
        or "config" not in _available_steps()
    ):
        _go("data")
    return context


def _split_settings(df: pd.DataFrame, task_context: TaskContext, saved: dict, key: str):
    previous = saved.get(
        "split_mode", None if task_context.needs_split_choice else "random"
    )
    options = list(SPLIT_LABELS)
    mode = st.selectbox(
        "怎样划分训练和验证记录？",
        options,
        index=options.index(previous) if previous in options else None,
        format_func=SPLIT_LABELS.get,
        placeholder="请选择记录之间的关系",
        key=f"split-{key}",
    )
    if mode is None or mode == "random":
        return mode, None
    hints = task_context.group_columns if mode == "group" else task_context.time_columns
    choices = [column for column in df.columns if column != saved.get("target")]
    prior = saved.get("split_column") if saved.get("split_mode") == mode else None
    preferred = (
        prior
        if prior in choices
        else next((column for column in hints if column in choices), None)
    )
    column = st.selectbox(
        "识别同一对象的列" if mode == "group" else "日期或时间列",
        choices,
        index=choices.index(preferred) if preferred in choices else None,
        key=f"split-column-{key}-{mode}",
    )
    return mode, column


def _plan_summary(plan: AnalysisPlan, target: str | None, task: str) -> None:
    if plan.config is None:
        for message in plan.blockers:
            st.info(message)
        return
    cfg = plan.config
    st.subheader("本次分析")
    if task == "forecasting":
        st.write(f"按「{cfg.split_column}」预测「{target}」未来 {cfg.horizon} 期，并用过去的记录检验效果。")
        st.caption(f"识别到的历史间隔为{plan.frequency_label}。")
        return
    fields = "、".join(cfg.features[:4])
    if len(cfg.features) > 4:
        fields += f"等 {len(cfg.features)} 列"
    if task == "clustering":
        st.write(f"按 {fields} 找相似记录，比较不同的分组方案。")
    else:
        st.write(f"用 {fields} 预测「{target}」，按{SPLIT_LABELS[cfg.split_mode]}评估。")
    notes = []
    if plan.input_missing:
        notes.append(f"自动处理 {sum(plan.input_missing.values())} 个输入空值")
    if plan.omitted_missing:
        notes.append(f"跳过 {len(plan.omitted_missing)} 列含空值的信息")
    if plan.excluded_target_rows:
        notes.append(f"{plan.excluded_target_rows} 行没有历史结果，本次不参与训练或评估")
    if notes:
        st.caption("。".join(notes) + "。")


def _task_fit_snapshot(
    context: dict,
    config,
    plan: AnalysisPlan,
    advice: Advice | None,
) -> dict:
    """Keep the task choice and its evidence with the verified run result."""
    labels = {
        "regression": "回归 · 预测数值",
        "classification": "分类 · 判断类别",
        "clustering": "聚类 · 找相似分组",
        "forecasting": "时间序列预测",
    }
    if config.task == "regression":
        reason = (
            f"「{config.target}」被识别为有历史记录的数值结果，"
            "适合用输入字段预测一个数值。"
        )
    elif config.task == "classification":
        reason = (
            f"「{config.target}」包含两类历史结果，"
            "适合判断新记录属于哪一类。"
        )
    elif config.task == "clustering":
        reason = (
            f"当前用 {len(config.features)} 个可比较字段衡量记录相似度，"
            "不指定需要预测的目标列。"
        )
    else:
        reason = (
            f"「{config.split_column}」可以按时间排序，"
            f"适合根据「{config.target}」的历史值预测未来 {config.horizon} 期。"
        )
    snapshot = {
        "label": labels[config.task],
        "task": config.task,
        "reason": reason,
        "target": config.target,
        "features": list(config.features),
        "split_mode": config.split_mode,
        "split_column": config.split_column,
        "rows": int(len(context["df"])),
        "usable_rows": int(plan.config is not None and len(context["df"]) - plan.excluded_target_rows),
    }
    if advice is not None and advice.status == "recommend":
        snapshot["ai_advice"] = advice.message
    return snapshot


def _data_quality_snapshot(context: dict) -> dict:
    """Pass only compact, user-facing quality facts to the result interpreter."""
    quality = context.get("quality", {})
    issues = quality.get("issues", [])
    return {
        "status": quality.get("status", "ready"),
        "rows": int(quality.get("rows", len(context["df"]))),
        "columns": int(quality.get("columns", len(context["df"].columns))),
        "missing_cells": int(quality.get("missing_cells", 0)),
        "duplicate_rows": int(quality.get("duplicate_rows", 0)),
        "observations": [
            {
                "level": issue.get("level"),
                "title": issue.get("title"),
                "message": issue.get("message"),
                "advice": issue.get("advice"),
            }
            for issue in issues[:6]
            if issue.get("level") in {"blocker", "warning", "info"}
        ],
    }


def _advisor_panel(df: pd.DataFrame, file_id: str) -> Advice | None:
    with st.expander("AI 帮我判断这张表适合什么任务（可选）", expanded=False):
        if not advisor_enabled():
            st.caption("配置 AI Key 后可用；你也可以直接手动选择任务。")
            return None
        st.caption(
            "可以留空目标，让 AI 先根据字段和数据条件判断适合的任务；"
            "也可以补充目标获得针对性建议。只发送表结构摘要，不发送原始记录。"
        )
        goal = st.text_area(
            "你的分析目标（可留空）", placeholder="例如：预测未来 3 个月的销量",
            max_chars=GOAL_LIMIT, key=f"advisor-goal-{file_id}",
        ).strip()
        saved = st.session_state.get("task_advice", {})
        previous = saved.get("advice") if (saved.get("file_id"), saved.get("goal")) == (file_id, goal) else None
        answer = ""
        if previous and previous.status == "clarify":
            st.text(previous.message)
            answer = st.text_input("补充说明", max_chars=GOAL_LIMIT, key=f"advisor-answer-{file_id}-{previous.message}").strip()
        if st.button(
            "分析这张表适合哪些任务" if not previous or previous.status != "clarify" else "提交补充并更新建议",
            disabled=(previous is not None and previous.status == "clarify" and not answer),
            key=f"advisor-request-{file_id}",
        ):
            try:
                with st.spinner("正在根据目标和数据检查结果给出建议……"):
                    clarification = f"问题：{previous.message}\n回答：{answer}" if answer else ""
                    advice = request_advice(df, goal, clarification)
            except RuntimeError as error:
                st.warning(str(error))
                return None
            st.session_state["task_advice"] = {"file_id": file_id, "goal": goal, "advice": advice}
            if advice.status == "recommend":
                st.success(advice.message)
                return advice
            st.rerun()
        if previous and previous.status != "clarify":
            st.success(previous.message)
    return None


def _forecast_inputs(df: pd.DataFrame, file_id: str, saved: dict) -> tuple[dict, AnalysisPlan]:
    evidence = inspect_task(df, "forecasting")
    dates, metrics = evidence.time_columns, evidence.target_candidates
    prior_date = saved.get("split_column", dates[0] if len(dates) == 1 else None)
    prior_metric = saved.get("target", evidence.suggested_target or (metrics[0] if len(metrics) == 1 else None))
    date_input, metric_input, horizon_input = st.columns([1, 1, 0.7])
    time_column = date_input.selectbox(
        "时间列", dates, index=dates.index(prior_date) if prior_date in dates else None,
        key=f"forecast-time-{file_id}", placeholder="请选择日期，例如月份",
    )
    target = metric_input.selectbox(
        "要预测的数值列", metrics, index=metrics.index(prior_metric) if prior_metric in metrics else None,
        key=f"forecast-target-{file_id}", placeholder="请选择指标，例如销量",
    )
    horizon = horizon_input.number_input(
        "预测未来多少期", min_value=1, max_value=30, value=saved.get("horizon", 3),
        key=f"forecast-horizon-{file_id}", help="如果历史数据每月一条，3 期就是未来 3 个月。",
    )
    if not dates:
        st.caption("表里需要一列能识别的日期，例如 2025-01 或 2025-01-01。")
    if not metrics:
        st.caption("表里需要一列已知的数值，例如过去各月销量。")
    plan = build_forecast_plan(df, target, time_column, horizon)
    return {"target": target, "split_column": time_column, "horizon": horizon}, plan


def _config_page(context: dict, *, public_demo: bool = False) -> None:
    _stepper("config")
    df, file_id = context["df"], context["file_id"]
    _page_heading(
        "第二步",
        "选择建模任务",
        "先选你想得到的结果类型；问析自动准备数据并比较内置方法。",
    )
    st.caption(f"{context['name']} · {len(df):,} 行")
    advice = None if public_demo else _advisor_panel(df, file_id)
    draft = st.session_state.get("config_draft", {})
    if draft.get("file_id") != file_id:
        draft = {}
    tasks = list(TASK_LABELS)
    previous_task = draft.get("task")
    if previous_task == "回归":  # Preserve a configured regression from older sessions.
        previous_task = "regression"
        draft = {**draft, "task": previous_task, "settings": {previous_task: draft}}
    if advice:
        st.session_state[f"task-{file_id}"] = advice.task
        st.session_state["advisor_config_pending"] = file_id
        if advice.task == "forecasting":
            st.session_state[f"forecast-time-{file_id}"] = advice.time_column
            st.session_state[f"forecast-target-{file_id}"] = advice.target
            st.session_state[f"forecast-horizon-{file_id}"] = advice.horizon
        elif advice.target is not None:
            st.session_state[f"target-{file_id}-{advice.task}"] = advice.target
        st.caption("已将建议填入本次配置，可按需调整。")
    task = st.radio(
        "分析任务",
        tasks,
        index=(tasks.index(previous_task) if previous_task in tasks else None) if not advice else None,
        format_func=TASK_LABELS.get,
        horizontal=True,
        key=f"task-{file_id}",
    )
    st.caption(
        "回归：预测一个数值；分类：预测所属类别；聚类：按相似程度分组，不预测某列；"
        "时间序列：根据有规律的历史记录预测未来数值。"
    )
    settings = draft.get("settings", {})
    if task is None:
        if st.button("← 返回查看数据"):
            _go("data")
        return

    saved = settings.get(task, {})
    evidence = inspect_task(df, task)
    target = None
    plan = None
    if task == "forecasting":
        settings[task], plan = _forecast_inputs(df, file_id, saved)
        _plan_summary(plan, settings[task]["target"], task)
    elif task != "clustering":
        targets = evidence.target_candidates
        if not targets:
            st.info(
                "当前分类需要一列已有的两类历史结果，例如“是”和“否”。"
                if task == "classification"
                else "当前回归需要数值目标列，用来记录已知的历史结果。"
            )
        else:
            prior = saved.get("target", evidence.suggested_target)
            target = st.selectbox(
                "要预测表中的哪项结果？",
                targets,
                index=(targets.index(prior) if prior in targets else None) if not advice else None,
                placeholder="请选择记录历史结果的列",
                key=f"target-{file_id}-{task}",
            )
    if task == "clustering" or target is not None:
        key = f"{file_id}-{task}-{target}"
        split_mode, split_column = None, None
        ask_split = task != "clustering" and evidence.needs_split_choice
        prior_split = {**saved, "target": target}
        if ask_split:
            st.caption(
                "表中有重复记录、对象编号或时间信息。请选择与实际使用方式一致的验证方法。"
            )
            split_mode, split_column = _split_settings(df, evidence, prior_split, key)
        with st.expander("查看或调整设置"):
            if task != "clustering" and not ask_split:
                split_mode, split_column = _split_settings(
                    df, evidence, prior_split, key
                )
            choices = recommend_features(df, task, target, split_column)
            same_inputs = (
                saved.get("target") == target
                and saved.get("split_column") == split_column
            )
            defaults = (
                saved.get("features", choices.recommended)
                if same_inputs
                else choices.recommended
            )
            features = tuple(
                st.multiselect(
                    "使用哪些信息",
                    choices.available,
                    default=[
                        column for column in defaults if column in choices.available
                    ],
                    key=f"features-{key}-{split_column}",
                )
            )
            if choices.exclusions:
                st.caption(
                    "默认未使用："
                    + "；".join(
                        f"{column}（{reason}）"
                        for column, reason in list(choices.exclusions.items())[:8]
                    )
                    + ("；另有其他列" if len(choices.exclusions) > 8 else "")
                    + "。"
                )
            if task != "clustering":
                st.caption("只保留在预测发生前就能得到的信息。")
            policies = {"fill": "自动填补", "omit": "跳过含空值的输入列"}
            policy = st.selectbox(
                "输入有空值时",
                list(policies),
                index=1 if saved.get("missing_policy") == "omit" else 0,
                format_func=policies.get,
                key=f"missing-policy-{key}",
            )
            st.caption("候选方法：" + "、".join(TASK_METHODS[task]))
        settings[task] = {
            "target": target,
            "features": features,
            "split_mode": split_mode,
            "split_column": split_column,
            "missing_policy": policy,
        }
        plan = build_analysis_plan(
            df,
            task=task,
            target=target,
            features=features,
            split_mode=split_mode,
            split_column=split_column,
            missing_policy=policy,
        )
        _plan_summary(plan, target, task)
        if plan.config and task != "clustering":
            reviewed = [
                column
                for column in plan.config.features
                if column in choices.exclusions
            ]
            if reviewed:
                st.warning(
                    "请确认预测时已经能获得这些可能与历史结果相关的列："
                    + "、".join(reviewed)
                    + "。"
                )
    elif task != "forecasting":
        settings[task] = {**saved, "target": target}

    st.session_state["config_draft"] = {
        "file_id": file_id,
        "task": task,
        "settings": settings,
    }
    config = plan.config if plan else None
    key = experiment_key(file_id.encode("utf-8"), config) if config else None
    if (
        st.session_state.get("experiment") is not None
        and st.session_state.get("experiment_key") != key
    ):
        if st.session_state.get("advisor_config_pending") == file_id:
            st.caption("当前配置尚未运行，仍可查看上一次实验。")
        else:
            _clear_experiment()
            st.rerun()
    back, run = st.columns([1, 2])
    with back:
        if st.button("← 返回查看数据", use_container_width=True):
            _go("data")
    with run:
        if st.button(
            "开始分析  →",
            type="primary",
            disabled=config is None,
            use_container_width=True,
        ):
            try:
                with st.spinner("正在执行本次分析方案……"):
                    result = run_experiment(df, config, context["row_map"])
                stored_advice = st.session_state.get("task_advice", {})
                saved_advice = stored_advice.get("advice")
                task_advice = advice or (
                    saved_advice
                    if stored_advice.get("file_id") == file_id
                    else None
                )
                result["summary"].update(
                    run_id=key[:12],
                    source_file=context["name"],
                    sheet=context["sheet"],
                    dataset_id=file_id,
                    import_rules=context["resolved_settings"],
                    import_counts={
                        "before": context["cleanup"]["before"],
                        "after": context["cleanup"]["after"],
                    },
                    configuration=asdict(config),
                    preprocessing={
                        "missing_policy": config.missing_policy,
                        "input_missing": plan.input_missing,
                        "omitted_missing_columns": list(plan.omitted_missing),
                    },
                    task_fit=_task_fit_snapshot(context, config, plan, task_advice),
                    data_quality=_data_quality_snapshot(context),
                )
                st.session_state["experiment"] = result
                st.session_state["experiment_key"] = key
                st.session_state["result_steps"] = ("compare",)
                st.session_state.pop("advisor_config_pending", None)
                st.session_state.pop("analysis", None)
                _go("compare")
            except (ValueError, TypeError) as exc:
                st.error(f"本次分析未完成：{exc}")


def _compare_page(result: dict) -> None:
    _stepper("compare")
    summary = result["summary"]
    task = summary["task"]
    labels = {
        "groups": "分组数",
        "silhouette": "轮廓分数",
        "model": "模型",
        "cv_accuracy": "验证识别率",
        "cv_balanced_accuracy": "验证各类平均识别率",
        "cv_mae": "交叉验证 MAE",
        "cv_rmse": "交叉验证 RMSE",
        "cv_r2": "交叉验证 R²",
    }
    if task == "clustering":
        _page_heading(
            "第三步 · 自动分析", "问析正在比较不同方法", "程序会自动试跑多个适合当前数据的方法，先按指标选出表现较好的方案。"
        )
    elif task == "forecasting":
        _page_heading("第三步 · 自动分析", "问析正在比较时序方法", "用较早的记录回测，再用最后一段历史检验选中的方法。")
        labels["cv_mae"] = "历史回测 MAE"
    else:
        _page_heading(
            "第三步 · 自动分析", "问析正在比较预测方法", "先在训练部分比较，再用未参与选模的测试数据检验结果。"
        )
    st.dataframe(
        pd.DataFrame(summary["candidate_comparison"]).rename(columns=labels),
        hide_index=True,
        width="stretch",
    )
    if task == "clustering":
        st.subheader(f"{summary['selected_model']} · {summary['selected_groups']} 组")
        st.caption(
            f"参与分组 {summary['rows']} 行；每种方案使用最多 {summary['score_sample_rows']} 行计算轮廓分数。"
        )
        for warning in summary.get("warnings", []):
            st.caption(warning)
    elif task == "forecasting":
        st.subheader(f"本次选中 · {summary['selected_model']}")
        model, baseline = st.columns(2)
        model.metric("测试集平均误差", f"{summary['holdout']['mae']:.3g}")
        baseline.metric("最近一期基线误差", f"{summary['baseline_holdout_mae']:.3g}")
        st.caption(f"使用 {summary['cv_folds']} 段历史回测选模，最后 {summary['holdout_rows']} 期仅用于最终测试。误差单位与历史指标相同。")
    else:
        st.subheader(f"本次选中：{summary['selected_model']}")
        metrics = (
            [
                ("识别率", "accuracy", ".1%"),
                ("各类平均识别率", "balanced_accuracy", ".1%"),
            ]
            if task == "classification"
            else [("MAE", "mae", ".3f"), ("RMSE", "rmse", ".3f"), ("R²", "r2", ".3f")]
        )
        for column, (label, metric, precision) in zip(
            st.columns(len(metrics)), metrics, strict=True
        ):
            column.metric(
                f"测试集 {label}", format(summary["holdout"][metric], precision)
            )
        st.caption(
            f"训练 {summary['train_rows']} 行，测试 {summary['holdout_rows']} 行。测试集未参与模型选择。"
        )
        if task == "classification":
            st.caption("按各类平均识别率选模，让样本较少的类别也计入比较。")
        else:
            st.caption("按验证 MAE 选模。MAE 和 RMSE 的单位与预测值相同。")
    left, right = st.columns([1, 2])
    with left:
        if st.button("← 调整实验配置", use_container_width=True):
            _go("config")
    with right:
        if st.button("下一步 · 查看效果  →", type="primary", use_container_width=True):
            _continue_result("diagnose")


def _diagnose_page(result: dict) -> None:
    _stepper("diagnose")
    summary = result["summary"]
    predictions = result["predictions"]
    if summary["task"] == "clustering":
        _page_heading("第四步", "各组有什么特点？", "对照每组的记录数和典型取值。")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "组别": group["cluster"],
                        "记录数": group["rows"],
                        **{
                            f"{field} · 中位数": value
                            for field, value in group["medians"].items()
                        },
                    }
                    for group in summary["group_profiles"]
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        with st.expander("查看逐条分组与来源"):
            st.dataframe(predictions, hide_index=True, width="stretch")
    elif summary["task"] == "forecasting":
        _page_heading("第四步", "查看未来预测", "对照历史走势和未来预测，历史测试可在下方展开。")
        forecast = result["forecast"]
        chart = pd.concat(
            [result["history"].rename(columns={"实际值": "历史实际"}), forecast.rename(columns={"预测值": "未来预测"})],
            ignore_index=True,
        )
        st.line_chart(chart, x="时间", y=["历史实际", "未来预测"], width="stretch")
        st.subheader(f"未来 {summary['horizon']} 期 · {summary['frequency_label']}")
        st.dataframe(forecast, hide_index=True, width="stretch")
        with st.expander("查看测试期的实际值和预测值"):
            st.dataframe(predictions, hide_index=True, width="stretch")
    elif summary["task"] == "classification":
        _page_heading("第四步", "看看哪些记录判错了", "对照表中的历史结果与模型预测。")
        diagnostics = summary["diagnostics"]
        classes = diagnostics["classes"]
        matrix = pd.DataFrame(
            diagnostics["confusion_matrix"],
            index=[f"实际 {label}" for label in classes],
            columns=[f"预测 {label}" for label in classes],
        )
        st.dataframe(matrix, width="stretch")
        with st.expander("查看测试集逐行预测"):
            st.dataframe(predictions, hide_index=True, width="stretch")
    else:
        _regression_diagnostics(predictions)
    left, right = st.columns([1, 2])
    with left:
        if st.button("← 返回比较", use_container_width=True):
            _go("compare")
    with right:
        if st.button(
            "下一步 · 分析与导出  →", type="primary", use_container_width=True
        ):
            _continue_result("analysis")


def _regression_diagnostics(predictions: pd.DataFrame) -> None:
    _page_heading(
        "STEP 04 / DIAGNOSE", "看懂预测误差。", "对照实测与预测，检查残差分布和偏差。"
    )
    chart_cols = st.columns(2)
    with chart_cols[0]:
        with st.container(border=True):
            st.subheader("实测值与预测值")
            st.scatter_chart(predictions, x="actual", y="predicted", width="stretch")
    with chart_cols[1]:
        with st.container(border=True):
            st.subheader("预测值与残差")
            st.scatter_chart(predictions, x="predicted", y="residual", width="stretch")
    counts, edges = np.histogram(
        predictions["residual"], bins=min(12, len(predictions))
    )
    histogram = pd.DataFrame(
        {
            "残差区间": [
                f"{edges[i]:.4g}～{edges[i + 1]:.4g}" for i in range(len(counts))
            ],
            "样本数": counts,
        }
    )
    with st.container(border=True):
        st.subheader("残差分布")
        st.bar_chart(histogram.set_index("残差区间"))
    with st.expander("查看测试集逐行预测"):
        st.dataframe(predictions, hide_index=True, width="stretch")


def _ai_result_panel(summary: dict) -> None:
    st.divider()
    st.subheader("AI 帮你读懂结果")
    st.caption(
        "AI 会同时参考任务适配依据、数据质量提示、模型比较和测试结果；"
        "只读取结构化摘要，不读取原始表格，也不会改变计算结果。"
    )
    if not advisor_enabled():
        st.info("配置 SILICONFLOW_API_KEY 后可生成完整 AI 分析；程序结论和结果导出仍可用。")
    else:
        st.caption(f"已读取 SiliconFlow AI 配置 · {model_name()}；点击按钮后才会发送本次结构化摘要。")
    if st.button(
        "生成完整 AI 分析",
        type="primary",
        disabled=not advisor_enabled(),
    ):
        try:
            with st.spinner("正在整理任务依据、结果和注意事项……"):
                st.session_state["analysis"] = explain_run(summary)
        except RuntimeError as exc:
            st.error(f"AI 调用暂不可用：{exc}")
    if st.session_state.get("analysis"):
        st.markdown(st.session_state["analysis"])


def _analysis_page(result: dict, *, public_demo: bool = False) -> None:
    _stepper("analysis")
    _page_heading(
        "第五步 · 结论与详情",
        "这次分析告诉了你什么？",
        "先看主要结论，再查看依据、限制和可下载的结果。",
    )
    summary, predictions = result["summary"], result["predictions"]
    fit = summary.get("task_fit", {})
    quality = summary.get("data_quality", {})

    st.subheader("先看结论")
    if fit:
        st.markdown(f"**本次任务：{fit.get('label', summary['task'])}**")
        st.write(fit.get("reason", "程序已根据当前配置完成分析。"))
        if fit.get("ai_advice"):
            st.caption("AI 任务建议：" + fit["ai_advice"])
    st.write(factual_summary(summary))
    if summary["task"] == "forecasting":
        st.caption(f"时间列「{summary['split_column']}」，预测指标「{summary['target']}」。")

    st.divider()
    st.subheader("需要留意")
    notices = list(summary.get("warnings", []))
    for observation in quality.get("observations", []):
        message = observation.get("message") or observation.get("title")
        if message and message not in notices:
            notices.append(message)
    if notices:
        for notice in notices[:5]:
            st.markdown(f"- {notice}")
    else:
        st.write("本次运行没有记录额外的风险提示。仍建议结合业务背景核对结果。")

    if not public_demo:
        _ai_result_panel(summary)

    with st.expander("查看本次分析的依据和处理"):
        if fit:
            st.write("任务依据：" + fit.get("reason", "—"))
            st.write("使用的列：" + "、".join(fit.get("features", [])))
        if summary["target"] is not None:
            st.write(f"历史结果：{summary['target']}")
        if summary.get("split_mode"):
            st.write("验证方式：" + SPLIT_LABELS[summary["split_mode"]])
        if quality:
            st.write(
                f"数据规模：{quality.get('rows', '—')} 行、{quality.get('columns', '—')} 列；"
                f"缺失内容 {quality.get('missing_cells', 0)} 格，"
                f"重复记录 {quality.get('duplicate_rows', 0)} 行。"
            )
        processing = summary.get("preprocessing")
        if processing:
            if processing["input_missing"]:
                st.write(
                    "输入空值："
                    + "、".join(
                        f"{column}（{count} 个）"
                        for column, count in processing["input_missing"].items()
                    )
                )
            if processing["omitted_missing_columns"]:
                st.write("跳过的列：" + "、".join(processing["omitted_missing_columns"]))
            st.caption(
                "分组前统一所选数值的尺度。"
                if summary["task"] == "clustering"
                else "按需将类别转换成模型可读的输入；需要学习的处理只在训练部分拟合。"
            )

    with st.expander("查看候选方法比较"):
        labels = {
            "model": "方法",
            "cv_mae": "交叉验证 MAE",
            "cv_rmse": "交叉验证 RMSE",
            "cv_r2": "交叉验证 R²",
            "cv_accuracy": "验证识别率",
            "cv_balanced_accuracy": "验证各类平均识别率",
            "groups": "分组数",
            "silhouette": "轮廓分数",
        }
        st.dataframe(
            pd.DataFrame(summary["candidate_comparison"]).rename(columns=labels),
            hide_index=True,
            width="stretch",
        )

    st.divider()
    st.subheader("导出本次实验")
    downloads = st.columns(2)
    clustered = summary["task"] == "clustering"
    forecasting = summary["task"] == "forecasting"
    if forecasting:
        predictions = result["forecast"]
        download_label, download_prefix = "下载未来预测 CSV", "forecast"
    elif clustered:
        download_label, download_prefix = "下载逐条分组 CSV", "groups"
    else:
        download_label, download_prefix = "下载测试集预测 CSV", "predictions"
    downloads[0].download_button(
        download_label,
        predictions.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{download_prefix}-{summary['run_id']}.csv",
        mime="text/csv",
        use_container_width=True,
    )
    downloads[1].download_button(
        "下载实验摘要 JSON",
        json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name=f"experiment-{summary['run_id']}.json",
        mime="application/json",
        use_container_width=True,
    )
    st.caption("完成前可按需下载结果；完成后，本次表格和实验将从当前浏览器会话清除。")
    back, finish = st.columns([1, 2])
    with back:
        if st.button("← 返回效果评估", use_container_width=True):
            _go("diagnose")
    with finish:
        if st.button(
            "完成分析并返回首页  →",
            key="finish-analysis-bottom",
            type="primary",
            use_container_width=True,
        ):
            _finish_analysis()


def main(*, public_demo: bool = False) -> None:
    if not public_demo:
        load_dotenv(PROJECT_ROOT / ".env")
    st.set_page_config(page_title="WENXI 问析 · 数据分析", layout="wide")
    st.html(f"<style>{(PROJECT_ROOT / 'assets' / 'wenxi.css').read_text()}</style>")
    view = st.session_state.get("view", "home")
    if view not in {"home", *(step for step, _ in STEP_LABELS)}:
        view = "home"
    if view != "home" and view not in _available_steps():
        _go("data")
    _brand(view)
    if view == "home":
        _home(public_demo=public_demo)
    elif view == "data":
        _data_page(public_demo=public_demo)
    elif view == "config":
        context = _other_page_context()
        if context is not None:
            _config_page(context, public_demo=public_demo)
    else:
        context = _other_page_context()
        if context is None:
            return
        result = st.session_state.get("experiment")
        if result is None:
            _go("config")
        if view == "compare":
            _compare_page(result)
        elif view == "diagnose":
            _diagnose_page(result)
        else:
            _analysis_page(result, public_demo=public_demo)
