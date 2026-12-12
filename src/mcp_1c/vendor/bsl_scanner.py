# Adapted from ROCTUP/1c-mcp-metacode (AGPL-3.0); see NOTICE in this directory.
from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import hashlib
import re


_EXT_DECORATOR_RE = re.compile(
    r'&(Перед|После|Вместо|ИзменениеИКонтроль)\("([^"]+)"\)',
    re.IGNORECASE,
)


def parse_extension_decorator(directives: List[str]) -> Optional[Tuple[str, str]]:
    """Возвращает (decorator_type, target_name) из первого найденного декоратора расширения или None."""
    for d in directives:
        m = _EXT_DECORATOR_RE.search(d)
        if m:
            return m.group(1), m.group(2)
    return None


def _casefold(s: str) -> str:
    # Case-insensitive processing with locale stability
    return (s or "").casefold()


def _is_letter(ch: str) -> bool:
    return ch.isalpha() or ch == "_"


# Invisible/space helpers and line break normalization support
INVISIBLES = {"\ufeff", "\u200b", "\u00a0"}  # BOM, ZWSP, NBSP


def _is_space_or_invisible(ch: str) -> bool:
    return ch in (" ", "\t") or ch in INVISIBLES


def _split_params(params_slice: str) -> List[str]:
    # Split by commas outside of quotes
    items: List[str] = []
    buf: List[str] = []
    in_string = False
    i = 0
    n = len(params_slice)
    while i < n:
        ch = params_slice[i]
        if ch == '"':
            if in_string:
                # 1C escaping: "" inside string
                if i + 1 < n and params_slice[i + 1] == '"':
                    buf.append('""')
                    i += 2
                    continue
                else:
                    in_string = False
                    buf.append(ch)
                    i += 1
                    continue
            else:
                in_string = True
                buf.append(ch)
                i += 1
                continue
        if not in_string and ch == ",":
            items.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    if buf:
        items.append("".join(buf).strip())
    # Drop empty parameters (robustness)
    return [p for p in items if p]


# Helpers for Phase 2 dynamic call parsing


def _parse_param_item(raw: str) -> Dict[str, Any]:
    # Detect default and simple markers (НеОбязательный, Знач)
    s = raw.strip()
    default_present = "=" in s
    name_part = s.split("=", 1)[0].strip() if default_present else s
    default_text = s.split("=", 1)[1].strip() if default_present else None

    low = _casefold(s)
    markers: List[str] = []
    # Simple textual presence checks (no evaluation)
    if "необязатель" in low:  # НеОбязательный
        markers.append("НеОбязательный")
    if "знач" == low[:4] or low.startswith("знач "):
        markers.append("Знач")
    elif low.startswith("val "):
        markers.append("Val")
    name_part = re.sub(r"^(?:Знач|Val)\s+", "", name_part, flags=re.IGNORECASE)
    return {
        "name": name_part,
        "default_present": default_present,
        "default_text": default_text,
        "markers_raw": markers,
        "raw": raw,
    }


def _extract_name_and_params(header_buf: str) -> Tuple[str, str]:
    # header like: "Процедура Имя(Парам1, ... ) Экспорт"
    # We only need name and content inside first-level parentheses.
    s = header_buf.strip()
    # Find first "(" after keyword
    try:
        open_idx = s.index("(")
        close_idx = s.rfind(")")
        close_idx = close_idx if close_idx > open_idx else -1
    except ValueError:
        open_idx, close_idx = -1, -1
    # Extract name segment between keyword and "("
    # keywords can be "Процедура"/"Функция"/"Procedure"/"Function"
    tokens = s[:open_idx].strip().split()
    name = tokens[-1] if tokens else ""
    params_slice = (
        s[open_idx + 1 : close_idx] if (open_idx != -1 and close_idx != -1) else ""
    )
    return name, params_slice


def _is_keyword_at(text: str, idx: int, kw: str) -> bool:
    # kw must be matched as a word (boundary by non-letter)
    n = len(text)
    m = len(kw)
    if idx + m > n:
        return False
    seg = text[idx : idx + m]
    if _casefold(seg) != _casefold(kw):
        return False
    prev_ok = (idx == 0) or (not _is_letter(text[idx - 1]))
    next_ok = (idx + m == n) or (
        not _is_letter(text[idx + m]) and not text[idx + m].isdigit()
    )
    return prev_ok and next_ok


def _scanner_posix_file_path(file_path: Path, code_root: Path) -> str:
    return file_path.relative_to(code_root).as_posix()


def _scan_bsl_text_impl(
    text: str,
    file_path: Path,
    code_root: Path,
    project_name: str,
    config_name: str,
    cls: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Internal implementation for scanning BSL text.
    Shared by both scan_bsl_file and scan_bsl_from_form_bin.
    """
    # Normalize line endings to a single '\n' to make line-start/line-end checks robust
    # Handles CRLF and CR-only files. This also stabilizes line counting.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    n = len(text)

    file_path_posix = _scanner_posix_file_path(file_path, code_root)

    # Local helpers for documentation extraction from adjacent comments
    def _lstrip_spaces_invis_line(s: str) -> str:
        if s is None:
            return ""
        i2 = 0
        L = len(s)
        while i2 < L and _is_space_or_invisible(s[i2]):
            i2 += 1
        return s[i2:]

    def _is_attribute_line(s: str) -> bool:
        return _lstrip_spaces_invis_line(s).startswith("&")

    def _extract_adjacent_comment_block(src: str, header_start: int) -> str:
        # НОВЫЙ, НАДЕЖНЫЙ АЛГОРИТМ, проверенный в test.py
        if header_start <= 0:
            return ""

        # Разбиваем весь текст на строки один раз. Это надежнее, чем rfind.
        lines = src.split("\n")

        # Находим номер строки, где начинается заголовок
        line_num = src.count("\n", 0, header_start)

        # Двигаемся вверх от строки с заголовком
        current_line_idx = line_num - 1

        # Пропускаем ВСЕ строки с атрибутами (&)
        while current_line_idx >= 0 and _is_attribute_line(lines[current_line_idx]):
            current_line_idx -= 1

        # Собираем строки комментариев
        collected = []
        while current_line_idx >= 0:
            line = lines[current_line_idx]
            stripped_line = _lstrip_spaces_invis_line(line)

            # Если строка пустая (не коммментарий), останавливаемся
            if not stripped_line:
                break
            # Если это не комментарий, останавливаемся
            if not stripped_line.startswith("//"):
                break

            collected.append(line)
            current_line_idx -= 1

        if not collected:
            return ""

        collected.reverse()  # Восстанавливаем порядок

        # Очищаем собранные комментарии от "//" и лишних пробелов
        cleaned = []
        for raw_line in collected:
            s = _lstrip_spaces_invis_line(raw_line)
            s = s[2:]  # Убираем "//"
            if s.startswith(" "):
                s = s[1:]
            cleaned.append(s.rstrip())

        return "\n".join(cleaned)

    def _split_doc_sections(comment_text: str) -> Tuple[str, str, str]:
        if not comment_text:
            return "", "", ""
        lines = comment_text.split("\n")
        idx_params = -1
        idx_return = -1
        for i, ln in enumerate(lines):
            s = ln.strip()
            if s == "Параметры:" and idx_params == -1:
                idx_params = i
            elif s == "Возвращаемое значение:" and idx_return == -1:
                idx_return = i
        if idx_params == -1 and idx_return == -1:
            return comment_text.strip(), "", ""
        first_marker = min(x for x in [idx_params, idx_return] if x != -1)
        desc = "\n".join(lines[:first_marker]).strip()
        params_text = ""
        if idx_params != -1:
            end = (
                idx_return
                if (idx_return != -1 and idx_return > idx_params)
                else len(lines)
            )
            params_text = "\n".join(lines[idx_params + 1 : end]).rstrip()
        return_text = ""
        if idx_return != -1:
            return_text = "\n".join(lines[idx_return + 1 :]).rstrip()
        return desc, params_text, return_text

    # State flags
    in_line_comment = False
    in_block_comment = False
    in_string = False

    # Area tracking
    area_stack: List[str] = []  # стек вложенных областей
    current_area_path: Optional[str] = None  # полный путь текущей области

    def newline_count_until(idx: int) -> int:
        # Compute line number cheaply for modest headers (few per file)
        return text.count("\n", 0, idx)

    routines: List[Dict[str, Any]] = []
    hdr_spans: List[Dict[str, Any]] = []
    pending_directives: List[str] = []
    i = 0
    while i < n:
        ch = text[i]

        # Track end of line-comment
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue

        # Track end of block-comment
        if in_block_comment:
            if ch == "*" and i + 1 < n and text[i + 1] == "/":
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue

        # Inside string
        if in_string:
            if ch == '"':
                # "" escapes a quote
                if i + 1 < n and text[i + 1] == '"':
                    i += 2
                    continue
                else:
                    in_string = False
                    i += 1
                    continue
            i += 1
            continue

        # DEFAULT state: handle comment starts
        if ch == "/" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "/":
                in_line_comment = True
                i += 2
                continue
            if nxt == "*":
                in_block_comment = True
                i += 2
                continue

        # Preprocessor directives: lines beginning with '#'
        # Detect if at line start (previous char is \n or i==0) and optional whitespace before '#'
        if _is_space_or_invisible(ch) and (i == 0 or text[i - 1] == "\n"):
            # skip leading blanks/invisible; peek ahead for '#'
            j = i
            while j < n and _is_space_or_invisible(text[j]):
                j += 1
            if j < n and text[j] == "#":
                # parse directive (support leading spaces)
                j2 = j + 1
                while j2 < n and text[j2] not in ("\n", " "):
                    j2 += 1
                directive = text[j + 1 : j2].strip()
                if directive == "Область" or directive == "Region":
                    # Extract area name
                    k = j2
                    while k < n and text[k] not in ("\n"):
                        k += 1
                    area_name = text[j2:k].strip()
                    area_stack.append(area_name)
                    current_area_path = ".".join(area_stack)
                    i = k
                    continue
                elif directive == "КонецОбласти" or directive == "EndRegion":
                    if area_stack:
                        area_stack.pop()
                    current_area_path = ".".join(area_stack) if area_stack else None
                    i = j2
                    while i < n and text[i] != "\n":
                        i += 1
                    continue
                else:
                    # skip to end of line
                    while j < n and text[j] != "\n":
                        j += 1
                    i = j
                    continue

        if ch == "#" and (i == 0 or text[i - 1] == "\n"):
            # Check for area directives
            j = i + 1
            while j < n and text[j] not in ("\n", " "):
                j += 1

            directive = text[i + 1 : j].strip()
            if directive == "Область" or directive == "Region":
                # Extract area name
                k = j
                while k < n and text[k] not in ("\n"):
                    k += 1
                area_name = text[j:k].strip()
                area_stack.append(area_name)
                current_area_path = ".".join(area_stack)
                i = k
                continue
            elif directive == "КонецОбласти" or directive == "EndRegion":
                if area_stack:
                    area_stack.pop()
                current_area_path = ".".join(area_stack) if area_stack else None
                i = j
                while i < n and text[i] != "\n":
                    i += 1
                continue
            else:
                # skip other directive lines
                while i < n and text[i] != "\n":
                    i += 1
                continue

        # Attributes: lines starting with '&' (allow leading spaces/tabs)
        if _is_space_or_invisible(ch) and (i == 0 or text[i - 1] == "\n"):
            # possible attribute with leading blanks/invisible
            j = i
            while j < n and _is_space_or_invisible(text[j]):
                j += 1
            if j < n and text[j] == "&":
                # collect the line as attribute
                k = j
                while k < n and text[k] != "\n":
                    k += 1
                raw_attr = text[j:k]
                # Trim trailing inline comments on attribute line
                cpos = raw_attr.find("//")
                if cpos != -1:
                    raw_attr = raw_attr[:cpos]
                bpos = raw_attr.find("/*")
                if bpos != -1:
                    raw_attr = raw_attr[:bpos]
                attr_line = raw_attr.strip()
                if attr_line:
                    pending_directives.append(attr_line)
                i = k
                continue

        if ch == "&" and (i == 0 or text[i - 1] == "\n"):
            # attribute at line start
            k = i
            while k < n and text[k] != "\n":
                k += 1
            raw_attr = text[i:k]
            # Trim trailing inline comments on attribute line
            cpos = raw_attr.find("//")
            if cpos != -1:
                raw_attr = raw_attr[:cpos]
            bpos = raw_attr.find("/*")
            if bpos != -1:
                raw_attr = raw_attr[:bpos]
            attr_line = raw_attr.strip()
            if attr_line:
                pending_directives.append(attr_line)
            i = k
            continue

        # Strings
        if ch == '"':
            in_string = True
            i += 1
            continue

        # Look for routine keywords outside of comments/strings (with safety probe skipping invisible leaders)
        kw_idx = i
        at_line_start = (i == 0) or (text[i - 1] == "\n")
        if at_line_start:
            # skip leading spaces/invisibles on the line
            while kw_idx < n and _is_space_or_invisible(text[kw_idx]):
                kw_idx += 1
        is_proc = False
        is_func = False
        if at_line_start:
            is_proc = _is_keyword_at(text, kw_idx, "Процедура") or _is_keyword_at(
                text, kw_idx, "Procedure"
            )
            is_func = _is_keyword_at(text, kw_idx, "Функция") or _is_keyword_at(
                text, kw_idx, "Function"
            )
        if is_proc or is_func:
            routine_type = "Procedure" if is_proc else "Function"
            start_idx = kw_idx
            # Accumulate header buf until ')' and optional 'Экспорт/Export' (outside strings/comments)
            header_buf: List[str] = []
            j = kw_idx
            # Advance to end-of-header
            paren_level = 0
            seen_open = False
            in_hdr_string = False
            in_hdr_line_comment = False
            in_hdr_block_comment = False
            header_export = False
            while j < n:
                c = text[j]
                if in_hdr_line_comment:
                    if c == "\n":
                        in_hdr_line_comment = False
                    header_buf.append(c)
                    j += 1
                    continue
                if in_hdr_block_comment:
                    if c == "*" and j + 1 < n and text[j + 1] == "/":
                        in_hdr_block_comment = False
                        header_buf.append("*/")
                        j += 2
                    else:
                        header_buf.append(c)
                        j += 1
                    continue
                if in_hdr_string:
                    if c == '"':
                        if j + 1 < n and text[j + 1] == '"':
                            header_buf.append('""')
                            j += 2
                            continue
                        else:
                            in_hdr_string = False
                            header_buf.append(c)
                            j += 1
                            continue
                    header_buf.append(c)
                    j += 1
                    continue

                # header default state
                if c == "/" and j + 1 < n:
                    nxt = text[j + 1]
                    if nxt == "/":
                        in_hdr_line_comment = True
                        header_buf.append("//")
                        j += 2
                        continue
                    if nxt == "*":
                        in_hdr_block_comment = True
                        header_buf.append("/*")
                        j += 2
                        continue

                if c == '"':
                    in_hdr_string = True
                    header_buf.append(c)
                    j += 1
                    continue

                if c == "(":
                    paren_level += 1
                    seen_open = True
                    header_buf.append(c)
                    j += 1
                    continue
                if c == ")":
                    if paren_level > 0:
                        paren_level -= 1
                    header_buf.append(c)
                    j += 1
                    # If we closed the first (only) level, look ahead for optional Export/Экспорт and then stop at eol
                    if seen_open and paren_level == 0:
                        # Consume spaces
                        k = j
                        while k < n and text[k] in (" ", "\t"):
                            header_buf.append(text[k])
                            k += 1
                        # optional Export token
                        if k < n:
                            if _is_keyword_at(text, k, "Экспорт"):
                                header_buf.append("Экспорт")
                                k += len("Экспорт")
                                header_export = True
                            elif _is_keyword_at(text, k, "Export"):
                                header_buf.append("Export")
                                k += len("Export")
                                header_export = True
                        # Consume until end of line (do not include body)
                        while k < n and text[k] != "\n":
                            # but stop if another header begins (unlikely on same line)
                            header_buf.append(text[k])
                            k += 1
                        j = k
                        break
                    continue

                header_buf.append(c)
                j += 1

            header_str = "".join(header_buf)
            name, params_slice = _extract_name_and_params(header_str)
            params_items = _split_params(params_slice)
            params_json = [_parse_param_item(p) for p in params_items]
            params_text = params_slice.strip()
            # export captured during header scan
            export = bool(header_export)
            # line number
            start_line = newline_count_until(start_idx) + 1

            # Extract adjacent documentation and split by fixed markers
            try:
                comment_block = _extract_adjacent_comment_block(text, start_idx)
            except Exception:
                comment_block = ""
            try:
                doc_description, doc_params_text, doc_return_text = _split_doc_sections(
                    comment_block
                )
            except Exception:
                doc_description, doc_params_text, doc_return_text = "", "", ""
            if routine_type == "Procedure":
                doc_return_text = ""

            # Build routine
            _dec = parse_extension_decorator(pending_directives)
            routine: Dict[str, Any] = {
                "routine_type": routine_type,
                "name": name,
                "export": bool(export),
                "params_text": params_text,
                "params_json": params_json,
                "directives": pending_directives.copy(),
                "decorator_type": _dec[0] if _dec else "",
                "decorator_target": _dec[1] if _dec else "",
                "signature": header_str,
                "file_path": file_path_posix,
                "line": start_line,
                "project_name": project_name,
                "config_name": config_name,
                "area_path": current_area_path,  # Добавляем путь области
                "doc_description": doc_description,
                "doc_params_text": doc_params_text,
                "doc_return_text": doc_return_text,
                # body will be filled later after all headers are collected
                "body": "",
                # body_hash is recomputed once body is set (sha256 hex of the body string)
                "body_hash": "",
            }
            routines.append(routine)
            try:
                hdr_spans.append(
                    {
                        "routine_type": routine_type,
                        "name": name,
                        "params_text": params_text,
                        "header_start": start_idx,
                        "header_end": j,
                        "line": start_line,
                    }
                )
            except Exception:
                pass
            # Directives consumed
            pending_directives = []
            # Continue from j (end-of-header)
            i = j
            continue

        # If a non-attribute, non-comment, non-directive content line intervenes before a header,
        # clear any pending_attrs (they belong only to nearest following header block).
        if i == 0 or text[i - 1] == "\n":
            # Skip blanks/invisibles to inspect the first significant char of the line
            k = i
            while k < n and _is_space_or_invisible(text[k]):
                k += 1
            if k < n and text[k] not in ("\n", "&", "#", "/"):
                # keep directives if the line actually starts with a header keyword
                if not (
                    _is_keyword_at(text, k, "Процедура")
                    or _is_keyword_at(text, k, "Procedure")
                    or _is_keyword_at(text, k, "Функция")
                    or _is_keyword_at(text, k, "Function")
                ):
                    pending_directives = []

        i += 1

    # Extract full body text for each routine (from header_start to КонецПроцедуры/КонецФункции)
    # Use state machine to skip comments and strings
    try:
        if hdr_spans and routines:
            sorted_spans = sorted(hdr_spans, key=lambda s: s.get("header_start", 0))
            for idx, sp in enumerate(sorted_spans):
                matching_routine = routines[idx]

                if matching_routine:
                    body_start = int(sp.get("header_start", 0) or 0)
                    routine_type = sp.get("routine_type", "Procedure")

                    # Find the matching end keyword: КонецПроцедуры/EndProcedure or КонецФункции/EndFunction
                    end_keywords = []
                    if routine_type == "Procedure":
                        end_keywords = ["КонецПроцедуры", "EndProcedure"]
                    else:
                        end_keywords = ["КонецФункции", "EndFunction"]

                    # Search for end keyword starting from header_end, respecting comment/string context
                    header_end_pos = int(sp.get("header_end", body_start))
                    body_end = len(text)  # default: end of file

                    # Limit search to next routine start if available
                    search_limit = (
                        int(sorted_spans[idx + 1].get("header_start", len(text)))
                        if (idx + 1) < len(sorted_spans)
                        else len(text)
                    )

                    # State machine to skip comments and strings
                    pos = header_end_pos
                    in_line_comment = False
                    in_block_comment = False
                    in_string = False

                    while pos < search_limit and body_end == len(text):
                        ch = text[pos]

                        # Track line comment state
                        if in_line_comment:
                            if ch == "\n":
                                in_line_comment = False
                            pos += 1
                            continue

                        # Track block comment state
                        if in_block_comment:
                            if (
                                ch == "*"
                                and pos + 1 < search_limit
                                and text[pos + 1] == "/"
                            ):
                                in_block_comment = False
                                pos += 2
                            else:
                                pos += 1
                            continue

                        # Track string state
                        if in_string:
                            if ch == '"':
                                if pos + 1 < search_limit and text[pos + 1] == '"':
                                    pos += 2
                                    continue
                                else:
                                    in_string = False
                                    pos += 1
                                    continue
                            pos += 1
                            continue

                        # DEFAULT state: detect comment/string starts
                        if ch == "/" and pos + 1 < search_limit:
                            nxt = text[pos + 1]
                            if nxt == "/":
                                in_line_comment = True
                                pos += 2
                                continue
                            if nxt == "*":
                                in_block_comment = True
                                pos += 2
                                continue

                        if ch == '"':
                            in_string = True
                            pos += 1
                            continue

                        # Check for end keywords (only in default state, outside comments/strings)
                        for end_kw in end_keywords:
                            if _is_keyword_at(text, pos, end_kw):
                                # Found the end keyword; include it in the body
                                body_end = pos + len(end_kw)
                                break

                        if body_end != len(text):
                            break

                        pos += 1

                    if body_start < body_end:
                        body_text = text[body_start:body_end].strip()
                        matching_routine["body"] = body_text
                        # sha256 hex digest is used by the BSL code search sidecar
                        # to detect stale fragments (Routine.body changed without reindex).
                        # Empty body -> empty hash so loaders can write '' unconditionally.
                        matching_routine["body_hash"] = (
                            hashlib.sha256(body_text.encode("utf-8")).hexdigest()
                            if body_text
                            else ""
                        )
    except Exception as e:
        raise ValueError("Failed to extract routine bodies") from e

    return {"routines": routines}
