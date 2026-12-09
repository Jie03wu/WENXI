"""Faithful single-table reading, blank cleanup, and source provenance.

This module does not select a target, learn transformations, or decide whether
an observation is scientifically valid. All changes have source coordinates.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_ROWS = 10_000
MAX_COLUMNS = 200
IMPORT_VERSION = "faithful-import-v1"


@dataclass(frozen=True)
class ReadSettings:
    sheet: str | None = None
    encoding: str = "auto"
    delimiter: str = ","
    header_row: int = 1  # Physical row; zero means no header.
    text_columns: tuple[str, ...] = ()  # Stable source IDs: c1, c2, ...
    missing_markers: tuple[str, ...] = ()
    confirm_header_names: bool = False

    @classmethod
    def from_dict(cls, value: dict | None) -> ReadSettings:
        data = dict(value or {})
        for key in ("text_columns", "missing_markers"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)


class ImportReadError(ValueError):
    def __init__(self, message: str, *, excerpt: str = "", advice: str = ""):
        super().__init__(message)
        self.excerpt = excerpt
        self.advice = advice


def validate_upload(file_bytes: bytes, filename: str) -> None:
    if not filename.lower().endswith((".csv", ".xlsx")):
        raise ImportReadError("当前支持 CSV 和 .xlsx 文件。")
    if not file_bytes:
        raise ImportReadError("文件为空，请选择含有表头或记录的文件。")
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ImportReadError("文件超过当前 Demo 的 20 MB 限制。")


def workbook_sheets(file_bytes: bytes, filename: str) -> list[str]:
    validate_upload(file_bytes, filename)
    if not filename.lower().endswith(".xlsx"):
        return []
    try:
        workbook = load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
        try:
            return workbook.sheetnames
        finally:
            workbook.close()
    except Exception as exc:
        raise ImportReadError(
            "无法读取 Excel 工作簿，文件可能损坏或并非有效的 .xlsx。"
        ) from exc


def _read_csv(data: bytes, settings: ReadSettings) -> tuple[list, dict]:
    encodings = (
        ("utf-8-sig", "gb18030")
        if settings.encoding == "auto"
        else (settings.encoding,)
    )
    for encoding in encodings:
        try:
            text = data.decode(encoding)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    else:
        raise ImportReadError(
            "CSV 解码失败，无法按当前编码读取。",
            advice="在“调整读取方式”中选择正确编码，例如 UTF-8、GB18030 或 UTF-16。",
        )
    if "\x00" in text:
        raise ImportReadError(
            "CSV 内容含有零字节，可能使用了不同编码或并非文本文件。",
            advice="若来源是 UTF-16，请手动选择 UTF-16 编码。",
        )
    if settings.delimiter not in {",", ";", "\t", "|"}:
        raise ImportReadError("请选择支持的分隔符。")
    csv.field_size_limit(MAX_UPLOAD_BYTES)
    lines = io.StringIO(text, newline="").readlines()
    records, blanks = [], []
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=settings.delimiter, strict=True
    )
    start = 1
    try:
        for values in reader:
            end = reader.line_num
            if not values or not "".join(lines[start - 1 : end]).strip():
                blanks.append({"source_row": start, "source_row_end": end})
            else:
                records.append((start, end, values))
            start = end + 1
            if len(records) > MAX_ROWS + max(settings.header_row, 1):
                raise ImportReadError(f"当前 Demo 最多读取 {MAX_ROWS:,} 条数据记录。")
    except csv.Error as exc:
        raise ImportReadError(
            f"CSV 第 {start}–{max(start, reader.line_num)} 行引号或转义结构不完整。",
            excerpt="".join(lines[start - 1 : reader.line_num])[:800],
            advice="检查引号是否闭合；含逗号或换行的字段需要正确引用。不会跳过问题记录。",
        ) from exc
    return records, {
        "encoding": encoding,
        "delimiter": settings.delimiter,
        "skipped_blank_lines": blanks,
    }


def _read_excel(data: bytes, settings: ReadSettings) -> tuple[list, dict]:
    try:
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=False)
        try:
            if settings.sheet not in workbook.sheetnames:
                raise ImportReadError("请选择有效的 Excel 工作表。")
            sheet = workbook[settings.sheet]
            if sheet.max_column > MAX_COLUMNS or sheet.max_row > MAX_ROWS + max(
                settings.header_row, 1
            ):
                raise ImportReadError(
                    f"工作表范围超过当前 {MAX_ROWS:,} 行、{MAX_COLUMNS} 列的读取限制，请去除多余范围后重试。"
                )
            records = []
            for row_number, row in enumerate(sheet.iter_rows(), 1):
                if any(cell.data_type == "f" for cell in row):
                    raise ImportReadError(
                        f"工作表第 {row_number} 行含公式，当前只接收已保存的单元格值。",
                        advice="请复制该工作表并粘贴为值后上传，避免将无缓存的公式误读为空白。",
                    )
                records.append((row_number, row_number, [cell.value for cell in row]))
        finally:
            workbook.close()
    except ImportReadError:
        raise
    except Exception as exc:
        raise ImportReadError("无法读取 Excel 工作表，请检查文件及工作表。") from exc
    return records, {"encoding": None, "delimiter": None, "skipped_blank_lines": []}


def _blank(value) -> bool:
    return (
        value is None
        or (isinstance(value, str) and not value.strip())
        or (not isinstance(value, str) and bool(pd.isna(value)))
    )


def is_leading_zero_text(value) -> bool:
    return isinstance(value, str) and bool(
        re.fullmatch(r"[+-]?0\d+(?:\.\d+)?", value.strip())
    )


def _infer_column(series: pd.Series, force_text: bool) -> pd.Series:
    present = series.dropna()
    if force_text:
        return series.map(lambda value: str(value) if pd.notna(value) else np.nan)
    if present.empty:
        return series
    if present.map(lambda value: isinstance(value, bool)).all():
        return series.astype(bool) if not series.isna().any() else series
    if present.map(lambda value: isinstance(value, (datetime, date))).all():
        return pd.to_datetime(series)
    # Preserve identifier-like representations and all unconfirmed NA markers.
    if present.map(
        lambda value: (
            isinstance(value, str)
            and (
                is_leading_zero_text(value)
                or value.strip().lower() in {"na", "null", "nan", "none", "n/a", "#n/a"}
            )
        )
    ).any():
        return series
    try:
        return pd.to_numeric(series, errors="raise")
    except (ValueError, TypeError):
        return series


def build_import(
    file_bytes: bytes, filename: str, settings: ReadSettings | None = None
) -> dict:
    """Build a candidate snapshot. The caller decides whether to accept it."""
    validate_upload(file_bytes, filename)
    settings = settings or ReadSettings()
    if settings.header_row < 0:
        raise ImportReadError("表头行号不能为负数。")
    is_excel = filename.lower().endswith(".xlsx")
    if is_excel and settings.sheet is None:
        settings = ReadSettings.from_dict(
            {**asdict(settings), "sheet": workbook_sheets(file_bytes, filename)[0]}
        )
    records, read_report = (_read_excel if is_excel else _read_csv)(
        file_bytes, settings
    )
    if not records:
        raise ImportReadError("文件中没有可读取的表头或记录。")
    if settings.header_row:
        header_record = next(
            (record for record in records if record[0] == settings.header_row), None
        )
        if header_record is None:
            raise ImportReadError(
                f"第 {settings.header_row} 行不是可用的表头起始行。",
                advice="选择实际表头所在行；CSV 多行字段中间的物理行不能作为表头。",
            )
        original_headers = header_record[2]
        data_records = [record for record in records if record[0] > header_record[1]]
    else:
        original_headers = [None] * len(records[0][2])
        data_records = records
    if not original_headers or len(original_headers) > MAX_COLUMNS:
        raise ImportReadError(f"字段数需在 1 到 {MAX_COLUMNS} 列之间。")
    if len(data_records) > MAX_ROWS:
        raise ImportReadError(f"当前 Demo 最多读取 {MAX_ROWS:,} 条记录。")
    names, fields, header_changes = [], [], []
    for offset, original in enumerate(original_headers):
        base = (
            str(original)
            if original is not None and str(original).strip()
            else f"字段{offset + 1}"
        )
        name = base
        while name in names:
            name += f"（第{offset + 1}列）"
        if settings.header_row and (
            original is None or not str(original).strip() or name != str(original)
        ):
            header_changes.append(
                {
                    "源列": get_column_letter(offset + 1),
                    "原表头": "" if original is None else str(original),
                    "拟用名称": name,
                }
            )
        names.append(name)
        fields.append(
            {
                "field_id": f"c{offset + 1}",
                "name": name,
                "original_name": original,
                "source_column": get_column_letter(offset + 1),
                "source_column_number": offset + 1,
            }
        )
    source_id = hashlib.sha256(file_bytes).hexdigest()
    rows, mapping = [], []
    for start, end, values in data_records:
        if len(values) != len(names):
            raise ImportReadError(
                f"第 {start}–{end} 行读到 {len(values)} 个字段，表头为 {len(names)} 列。",
                excerpt=repr(values)[:800],
                advice="请检查分隔符、表头位置和引号。不会把多余字段当索引，也不会跳过该记录。",
            )
        rows.append(values)
        mapping.append(
            {
                "record_id": f"{source_id}:{settings.sheet or 'CSV'}:{start}:{end}",
                "source_row": start,
                "source_row_end": end,
                "source_position": f"{settings.sheet + '!' if settings.sheet else 'CSV '}{start}"
                + (f"–{end}" if end != start else ""),
                "sheet": settings.sheet or "",
            }
        )
    read_table = pd.DataFrame(rows, columns=names, dtype=object)
    row_map = pd.DataFrame(
        mapping,
        columns=[
            "record_id",
            "source_row",
            "source_row_end",
            "source_position",
            "sheet",
        ],
    )
    clean = read_table.copy(deep=True)
    blank_cells, marker_cells = [], []
    for field in fields:
        column = field["name"]
        for index, value in read_table[column].items():
            whitespace = isinstance(value, str) and bool(value) and not value.strip()
            marker = isinstance(value, str) and value.strip().casefold() in {
                item.casefold() for item in settings.missing_markers
            }
            if whitespace or marker:
                change = {
                    "record_id": row_map.at[index, "record_id"],
                    "source_position": row_map.at[index, "source_position"],
                    "field_id": field["field_id"],
                    "field": column,
                    "source_column": field["source_column"],
                }
                (blank_cells if whitespace else marker_cells).append(change)
            if _blank(value) or marker:
                clean.at[index, column] = np.nan
    empty_rows = clean.isna().all(axis=1)
    empty_columns = (
        clean.columns[clean.isna().all(axis=0)].tolist() if len(clean) else []
    )
    clean = clean.loc[~empty_rows].drop(columns=empty_columns).copy()
    for field in fields:
        if field["name"] in clean:
            clean[field["name"]] = _infer_column(
                clean[field["name"]], field["field_id"] in settings.text_columns
            )
        field["kept"] = field["name"] in clean
    row_map["status"] = np.where(empty_rows, "忽略全空行", "保留")
    before_missing = sum(
        _blank(value) and not (isinstance(value, str) and bool(value))
        for row in rows
        for value in row
    )
    cleanup = {
        "normalized_blank_cells": len(blank_cells),
        "removed_empty_rows": int(empty_rows.sum()),
        "removed_empty_columns": empty_columns,
        "blank_cells": blank_cells,
        "marker_cells": marker_cells,
        "removed_row_positions": row_map.loc[empty_rows].to_dict("records"),
        "before": {
            "rows": len(read_table),
            "columns": len(names),
            "missing_cells": before_missing,
        },
        "after": {
            "rows": len(clean),
            "columns": len(clean.columns),
            "missing_cells": int(clean.isna().sum().sum()),
        },
    }
    resolved = {
        **asdict(settings),
        "encoding": read_report["encoding"],
        "delimiter": read_report["delimiter"],
    }
    version_settings = {
        key: value for key, value in resolved.items() if key != "confirm_header_names"
    }
    version_settings["text_columns"] = sorted(set(settings.text_columns))
    version_settings["missing_markers"] = sorted(
        {item.casefold() for item in settings.missing_markers}
    )
    dataset_id = hashlib.sha256(
        json.dumps(
            {
                "source": source_id,
                "settings": version_settings,
                "version": IMPORT_VERSION,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return {
        "name": filename,
        "bytes": file_bytes,
        "sheet": settings.sheet,
        "source_id": source_id,
        "file_id": dataset_id,
        "import_version": IMPORT_VERSION,
        "settings": asdict(settings),
        "resolved_settings": resolved,
        "read_df": read_table,
        "df": clean,
        "row_map": row_map,
        "fields": fields,
        "cleanup": cleanup,
        "read_report": read_report,
        "header_changes": header_changes,
        "needs_confirmation": bool(header_changes)
        and not settings.confirm_header_names,
    }
