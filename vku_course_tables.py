"""Identify explicit curriculum table columns in VKU DOCX extracts."""

import re


COURSE_CODE = re.compile(r"[A-Z][A-Z0-9-]*\d", re.I)


def course_table_columns(cells: list[str], preceding: list[str]) -> list[str] | None:
    if len(cells) < 7 or len(preceding) < 4:
        return None
    header = [" ".join(value.casefold().split()) for value in preceding]
    columns = [" ".join(value.casefold().split()) for value in cells]
    if (header[1] not in {"mã hp", "mã học phần"}
            or header[2] not in {"học phần", "tên học phần"}
            or header[3] != "số tín chỉ"
            or not {"tổng", "tổng số"}.intersection(columns)
            or "bắt buộc" not in columns):
        return None
    labels = ["Số TT", "Mã HP", "Học phần", *[" ".join(value.split()) for value in cells[3:]]]
    if "học kỳ" in header and "song hành" in columns:
        index = columns.index("song hành") + 1
        if index < len(labels) and not labels[index]:
            labels[index] = "Học kỳ"
    return labels
