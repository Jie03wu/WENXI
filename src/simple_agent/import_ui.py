"""Streamlit import controls: preview a candidate, then accept its data version."""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import asdict
from html import escape

import pandas as pd
import streamlit as st

from simple_agent.data_import import (
    IMPORT_VERSION,
    ImportReadError,
    ReadSettings,
    build_import,
    workbook_sheets,
)
from simple_agent.tabular import inspect_import


def source_preview(
    context: dict,
    *,
    raw: bool = False,
    limit: int = 20,
    indices=None,
    include_source: bool = True,
) -> pd.DataFrame:
    data = context["read_df"] if raw else context["df"]
    if indices is not None:
        data = data.loc[indices]
    data = data.head(limit).copy()
    if not include_source:
        return data
    # These are view-only columns, never appended to the modeling table.
    location_name = "来源位置"
    while location_name in data:
        location_name = "追溯·" + location_name
    data.insert(0, location_name, context["row_map"].loc[data.index, "source_position"])
    return data


def accept_import(snapshot: dict) -> bool:
    """Commit a verified candidate; failed/canceled candidates never call this."""
    if snapshot["needs_confirmation"]:
        raise ValueError("请先确认重复或空表头的名称映射。")
    previous = st.session_state.get("import_context")
    changed = previous is None or previous["file_id"] != snapshot["file_id"]
    snapshot["quality"] = inspect_import(snapshot)
    st.session_state["active_upload"] = {
        "name": snapshot["name"],
        "bytes": snapshot["bytes"],
        "sheet": snapshot["sheet"],
        "settings": snapshot["settings"],
    }
    st.session_state["import_context"] = snapshot
    st.session_state["data_ready"] = snapshot["quality"]["status"] != "blocked"
    if changed:
        for key in (
            "experiment",
            "experiment_key",
            "analysis",
            "result_steps",
            "confirmed_dataset_id",
            "task_advice",
            "advisor_config_pending",
        ):
            st.session_state.pop(key, None)
        st.session_state["config_draft"] = {}
        st.session_state["data_section"] = "数据概况与质量"
        st.session_state["view"] = "data"
        st.session_state["last_work_view"] = "data"
    st.session_state.pop("editing_import", None)
    st.session_state.pop("replacing_upload", None)
    return changed


def read_context() -> dict | None:
    active = st.session_state.get("active_upload")
    if active is None:
        return None
    context = st.session_state.get("import_context")
    if context is None or context.get("import_version") != IMPORT_VERSION:
        try:
            settings = active.get("settings") or {"sheet": active.get("sheet")}
            candidate = build_import(
                active["bytes"], active["name"], ReadSettings.from_dict(settings)
            )
            if candidate["needs_confirmation"]:
                st.session_state["editing_import"] = True
                st.warning("读取规则已更新，请先确认表头名称。")
                return None
            accept_import(candidate)
        except ImportReadError as exc:
            show_read_error(exc)
            st.session_state["data_ready"] = False
            return None
        context = st.session_state["import_context"]
    return context


def show_read_error(error: ImportReadError) -> None:
    st.error(f"读取未完成：{error}")
    if error.advice:
        st.caption(error.advice)
    if error.excerpt:
        with st.expander("查看问题附近的内容"):
            st.code(error.excerpt, language=None)


def _candidate(
    data: bytes, name: str, settings: ReadSettings
) -> tuple[dict | None, ImportReadError | None]:
    try:
        return build_import(data, name, settings), None
    except ImportReadError as exc:
        return None, exc


def _settings_panel(data: bytes, name: str, mode: str, defaults: ReadSettings) -> None:
    identity = hashlib.sha256(
        data + json.dumps(asdict(defaults), sort_keys=True).encode()
    ).hexdigest()[:16]
    prefix = f"import-{mode}-{identity}"
    with st.container(border=True, key="import-reading-panel"):
        st.markdown(
            "**选择工作表并确认读取**"
            if mode == "initial" and name.lower().endswith(".xlsx")
            else "**候选读取预览**"
        )
        st.caption("先确认表头和取值是否正确，再应用。调整期间当前数据和实验保持原样。")
        try:
            sheets = workbook_sheets(data, name)
        except ImportReadError as exc:
            show_read_error(exc)
            if mode != "initial" and st.button(
                "取消调整", key=f"{prefix}-cancel-invalid"
            ):
                st.session_state.pop("editing_import", None)
                st.session_state.pop("replacing_upload", None)
                st.rerun()
            return
        sheet = defaults.sheet
        encoding, delimiter = defaults.encoding, defaults.delimiter
        if sheets:
            sheet = st.selectbox(
                "Excel 工作表",
                sheets,
                index=sheets.index(sheet) if sheet in sheets else 0,
                key=f"{prefix}-sheet",
            )
            st.caption(
                "Excel 按单元格值读取，不模拟显示格式；公式单元格请先复制并粘贴为值。"
            )
        else:
            left, right = st.columns(2)
            encodings = ["auto", "utf-8-sig", "gb18030", "utf-16"]
            with left:
                encoding = st.selectbox(
                    "CSV 编码",
                    encodings,
                    index=encodings.index(defaults.encoding),
                    format_func=lambda value: {
                        "auto": "自动（UTF-8 优先，失败后 GB18030）",
                        "utf-8-sig": "UTF-8 / UTF-8 BOM",
                        "gb18030": "GB18030（兼容常见中文编码）",
                        "utf-16": "UTF-16",
                    }[value],
                    key=f"{prefix}-encoding",
                )
            with right:
                delimiters = [",", ";", "\t", "|"]
                delimiter = st.selectbox(
                    "字段分隔符",
                    delimiters,
                    index=delimiters.index(defaults.delimiter),
                    format_func=lambda value: {
                        ",": "逗号 ,",
                        ";": "分号 ;",
                        "\t": "制表符 Tab",
                        "|": "竖线 |",
                    }[value],
                    key=f"{prefix}-delimiter",
                )
        options = (
            st.expander("调整列名和内容读取（按需）")
            if sheets and mode == "initial"
            else nullcontext()
        )
        with options:
            header_mode = st.radio(
                "表头读取方式",
                ["第一行是表头", "指定表头所在行", "没有表头"],
                index=0
                if defaults.header_row == 1
                else (1 if defaults.header_row else 2),
                horizontal=True,
                key=f"{prefix}-header-mode",
            )
            header_row = 1
            if header_mode == "没有表头":
                header_row = 0
            elif header_mode == "指定表头所在行":
                header_row = int(
                    st.number_input(
                        "表头起始行（源文件行号，从 1 开始）",
                        min_value=1,
                        max_value=10000,
                        value=max(defaults.header_row, 1),
                        step=1,
                        key=f"{prefix}-header-row",
                    )
                )
            use_markers = st.checkbox(
                "我确认 NA、NULL、NaN 表示缺失值（忽略大小写及前后空格）",
                value=bool(defaults.missing_markers),
                key=f"{prefix}-markers",
            )
        markers = ("NA", "NULL", "NaN") if use_markers else ()
        values = dict(
            sheet=sheet,
            encoding=encoding,
            delimiter=delimiter,
            header_row=header_row,
            text_columns=defaults.text_columns,
            missing_markers=markers,
        )
        candidate, error = _candidate(data, name, ReadSettings(**values))
        if candidate is not None:
            fields = {field["field_id"]: field for field in candidate["fields"]}
            with options:
                text_columns = st.multiselect(
                    "按文本读取的字段（可选，保留编号等表示）",
                    list(fields),
                    default=[key for key in defaults.text_columns if key in fields]
                    if sheet == defaults.sheet and header_row == defaults.header_row
                    else [],
                    format_func=lambda key: (
                        f"{fields[key]['source_column']} · {fields[key]['name']}"
                    ),
                    placeholder="默认自动识别；需要保留原文时选择字段",
                    key=f"{prefix}-text-{'-'.join(fields)}-{sheet}-{header_row}-{repr(delimiter)}",
                )
            values["text_columns"] = tuple(text_columns)
            confirmed = False
            if candidate["header_changes"]:
                st.warning(
                    "源表头存在重复或空名称。请确认下面的名称映射；字段仍按源列位置区分。"
                )
                st.dataframe(
                    pd.DataFrame(candidate["header_changes"]),
                    hide_index=True,
                    width="stretch",
                )
                signature = hashlib.sha256(
                    json.dumps(candidate["header_changes"], ensure_ascii=False).encode()
                ).hexdigest()[:8]
                confirmed = st.checkbox(
                    "确认使用以上字段名称", key=f"{prefix}-confirm-names-{signature}"
                )
            values["confirm_header_names"] = confirmed
            candidate, error = _candidate(data, name, ReadSettings(**values))
        if error is not None:
            show_read_error(error)
        elif candidate is not None:
            st.caption(
                f"读取后 {len(candidate['read_df']):,} 条记录、{len(candidate['read_df'].columns)} 列；整理后 {len(candidate['df']):,} 条记录、{len(candidate['df'].columns)} 列。以下预览读取后前 5 行。"
            )
            st.dataframe(
                source_preview(candidate, raw=True, limit=5),
                hide_index=True,
                width="stretch",
            )
            if candidate["df"].empty:
                st.warning(
                    "整理后没有可用记录。可以查看表头和整理记录，但不能进入第二步。"
                )
        label = {
            "initial": "确认读取",
            "replace": "确认替换",
            "settings": "应用读取设置",
        }[mode]
        if st.button(
            label,
            key=f"{prefix}-apply",
            type="primary",
            disabled=candidate is None or candidate["needs_confirmation"],
        ):
            accept_import(candidate)
            st.rerun()
        if mode != "initial" and st.button("取消调整", key=f"{prefix}-cancel"):
            st.session_state.pop("editing_import", None)
            st.session_state.pop("replacing_upload", None)
            st.rerun()


def upload_control() -> bool:
    active = st.session_state.get("active_upload")
    if active is None:
        with st.container(border=True):
            st.subheader("选择一份现有表格")
            st.caption(
                "CSV 或 .xlsx，不超过 20 MB。单列和纯文本也可以查看；这里不要求选择目标或算法。"
            )
            uploaded = st.file_uploader(
                "上传表格",
                type=["csv", "xlsx"],
                accept_multiple_files=False,
                key="initial_upload",
            )
        if uploaded is None:
            return False
        if uploaded.name.lower().endswith(".xlsx"):
            try:
                sheets = workbook_sheets(uploaded.getvalue(), uploaded.name)
            except ImportReadError as exc:
                show_read_error(exc)
                return False
            if len(sheets) > 1:
                _settings_panel(
                    uploaded.getvalue(), uploaded.name, "initial", ReadSettings()
                )
                return False
        candidate, error = _candidate(
            uploaded.getvalue(), uploaded.name, ReadSettings()
        )
        if (
            error is None
            and candidate is not None
            and not candidate["needs_confirmation"]
        ):
            accept_import(candidate)
            st.rerun()
        _settings_panel(uploaded.getvalue(), uploaded.name, "initial", ReadSettings())
        return False
    context = read_context()
    with st.container(border=True, key="import-current-file"):
        name, settings_action, replace_action = st.columns(
            [3, 1.3, 1], vertical_alignment="center"
        )
        with name:
            source = f"工作表：{active['sheet']}" if active.get("sheet") else "CSV"
            st.html(
                '<div class="wx-file-label">当前文件</div>'
                f'<div class="wx-file-name">{escape(active["name"])}</div>'
                f'<div class="wx-file-meta">{len(active["bytes"]) / 1024:.1f} KB · {escape(source)}</div>'
            )
        with settings_action:
            if st.button("调整读取方式", use_container_width=True):
                st.session_state["editing_import"] = True
                st.session_state.pop("replacing_upload", None)
                st.rerun()
        with replace_action:
            if st.button("更换表格", use_container_width=True):
                st.session_state["replacing_upload"] = True
                st.session_state.pop("editing_import", None)
                st.rerun()
        if context is not None:
            resolved = context["resolved_settings"]
            header = (
                f"源表第 {resolved['header_row']} 行为表头"
                if resolved["header_row"]
                else "无表头，按源列生成名称"
            )
            delimiter_label = {",": "逗号", ";": "分号", "\t": "Tab", "|": "竖线"}.get(
                resolved["delimiter"], "—"
            )
            extra = (
                ""
                if active.get("sheet")
                else f"编码 {resolved['encoding']} · 分隔符 {delimiter_label} · "
            )
            with st.expander("查看读取详情"):
                st.caption(extra + header + f" · 数据版本 {context['file_id'][:10]}")
                st.caption(
                    "空白按空值读取；NA／NULL 等文本"
                    + (
                        "已按确认规则识别为空值。"
                        if resolved["missing_markers"]
                        else "保留原文。"
                    )
                )
    if st.session_state.get("editing_import"):
        _settings_panel(
            active["bytes"],
            active["name"],
            "settings",
            ReadSettings.from_dict(active.get("settings")),
        )
    if st.session_state.get("replacing_upload"):
        st.info(
            "当前数据和实验保留到确认替换。新文件的读取预览和检查失败不会清除它们。"
        )
        candidate = st.file_uploader(
            "选择要替换成的新表格",
            type=["csv", "xlsx"],
            accept_multiple_files=False,
            key="replacement_upload",
        )
        if candidate is not None:
            _settings_panel(
                candidate.getvalue(), candidate.name, "replace", ReadSettings()
            )
        elif st.button("取消更换"):
            st.session_state.pop("replacing_upload", None)
            st.rerun()
    if st.session_state.get("editing_import") or st.session_state.get(
        "replacing_upload"
    ):
        st.caption(
            "下方仍展示当前已确认的数据；候选设置只有点击应用后才用于统计和第二步。"
        )
    return context is not None
