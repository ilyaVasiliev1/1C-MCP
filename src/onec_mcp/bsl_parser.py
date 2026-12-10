from __future__ import annotations

import bisect
import re
from pathlib import Path

from .common import Facts, DATA_REFERENCE, decode, digest, qname, query_references
from .vendor.bsl_scanner import _scan_bsl_text_impl


# Mask comments/literals before interpreting code. Spans and line numbers remain unchanged.
NON_CODE = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:""|[^"])*"|\x27[^\x27\n]*\x27')
IDENT = r"[^\W\d]\w*"
CALL = re.compile(rf"(?<![\w.])({IDENT}(?:[ \t]*\.[ \t]*{IDENT})*)[ \t]*\(", re.UNICODE)
HEADER = re.compile(r"(?im)^[ \t]*(Процедура|Функция|Procedure|Function)\b")
KEYWORDS = {
    "если",
    "пока",
    "для",
    "иначеесли",
    "if",
    "while",
    "for",
    "elsif",
    "new",
    "новый",
}


def mask(text):
    return NON_CODE.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)


def conditional_contexts(clean):
    stack, result = [], {}
    for line, text in enumerate(clean.splitlines(), 1):
        match = re.match(
            r"\s*#(Если|If|ИначеЕсли|ElsIf|Иначе|Else|КонецЕсли|EndIf)\b(.*)",
            text,
            re.I,
        )
        if match:
            kind, tail = match[1].casefold(), match[2].strip().casefold()
            if kind in {"если", "if"}:
                stack.append([tail, "if"])
            elif kind in {"иначеесли", "elsif", "иначе", "else"} and stack:
                stack[-1][1] = kind + ":" + tail
            elif stack:
                stack.pop()
        result[line] = tuple(tuple(v) for v in stack)
    return result


def argument_counts(clean, text):
    """One pass over punctuation; quoted literals still count as arguments."""
    stack, result = [], {}
    literals = [
        m.start() for m in NON_CODE.finditer(text) if m[0].startswith(('"', "'"))
    ]
    for m in re.finditer(r"[(),]", clean):
        if m[0] == "(":
            stack.append([m.start(), 0])
        elif m[0] == "," and stack:
            stack[-1][1] += 1
        elif m[0] == ")" and stack:
            opening, commas = stack.pop()
            i = bisect.bisect_right(literals, opening)
            nonempty = clean[opening + 1 : m.start()].strip() or (
                i < len(literals) and literals[i] < m.start()
            )
            result[opening] = commas + 1 if nonempty else 0
    return result


def parse_bsl(data: bytes, f: Facts):
    text, encoding = decode(data)
    module_key = "bsl/" + f.path
    owner = qname(f.path)
    mid = f.record(
        "BSLModule",
        module_key,
        Path(f.path).stem,
        {
            "owner_name": owner,
            "encoding": encoding,
            "text": text,
            "normalized_text_sha256": digest(text.encode()),
            "line_count": len(text.splitlines()),
        },
        line_start=1,
        line_end=len(text.splitlines()),
    )
    f.reference(mid, owner, "MODULE_OF", line_start=1)
    parsed = _scan_bsl_text_impl(
        text, Path(f.path), Path("."), "config-graph", f.namespace, {}
    )
    routines = parsed["routines"]
    clean = mask(text)
    contexts = conditional_contexts(clean)
    counts = argument_counts(clean, text)
    starts = [0] + [m.end() for m in re.finditer("\n", text)]
    line_of = lambda offset: bisect.bisect_right(starts, offset)
    spans = []
    if len(list(HEADER.finditer(clean))) != len(routines):
        f.diagnostics.append(
            {"code": "routine_header_count_mismatch", "severity": "warning"}
        )
    for r in routines:
        line = r["line"]
        start = text.find(r["body"], starts[line - 1]) if r["body"] else -1
        if start < 0:
            raise ValueError("Routine body not found at its source location")
        end = start + len(r["body"])
        end_line = line_of(end - 1)
        expected = (
            r"\b(?:КонецПроцедуры|EndProcedure)\s*$"
            if r["routine_type"] == "Procedure"
            else r"\b(?:КонецФункции|EndFunction)\s*$"
        )
        complete = bool(re.search(expected, mask(r["body"]), re.I))
        payload = {
            "owner_name": owner,
            "module_id": mid,
            "routine_type": r["routine_type"],
            "parameters": r["params_json"],
            "export": r["export"],
            "directives": r["directives"],
            "decorator_type": r["decorator_type"],
            "decorator_target": r["decorator_target"],
            "signature": r["signature"],
            "text": r["body"],
            "body_sha256": r["body_hash"],
            "documentation": {
                "description": r["doc_description"],
                "parameters": r["doc_params_text"],
                "returns": r["doc_return_text"],
            },
            "complete": complete,
        }
        context = contexts.get(line, ())
        payload["conditional_context"] = context
        local_clean = clean[start:end]
        locals_ = {p["name"].casefold() for p in r["params_json"]}
        locals_.update(
            m[1].casefold() for m in re.finditer(r"(?m)^\s*(\w+)\s*=(?!=)", local_clean)
        )
        locals_.update(
            m[1].casefold()
            for m in re.finditer(
                r"(?i)\b(?:Для\s+Каждого|For\s+Each|Перем|Var)\s+(\w+)", local_clean
            )
        )
        payload["local_names"] = sorted(locals_)
        context_key = digest(repr(context).encode())[:16]
        rid = f.record(
            "BSLRoutine",
            f"{module_key}/routine/{r['name'].casefold()}/{context_key}",
            r["name"],
            payload,
            line_start=line,
            line_end=end_line,
        )
        f.link(mid, rid, line_start=line, line_end=end_line)
        if not complete:
            f.diagnostics.append(
                {"code": "routine_without_end", "severity": "warning", "line": line}
            )
        if r["decorator_target"]:
            f.reference(
                rid,
                r["decorator_target"],
                "EXTENSION_INTERCEPT",
                line_start=line,
                decorator=r["decorator_type"],
            )
        spans.append((start, end, rid))

    offsets = [s[0] for s in spans]

    def containing(offset):
        i = bisect.bisect_right(offsets, offset) - 1
        return spans[i][2] if i >= 0 and offset < spans[i][1] else mid

    # Keep exact module-level text as explicit segments in addition to the full module.
    cursor = 0
    for start, end, _ in spans + [(len(text), len(text), "")]:
        fragment_clean = re.sub(r"(?m)^\s*[#&].*$", "", clean[cursor:start])
        if start > cursor and fragment_clean.strip():
            sid = f.record(
                "BSLModuleText",
                f"{module_key}/outside/{cursor}",
                "Код вне процедур",
                {"text": text[cursor:start]},
                line_start=line_of(cursor),
                line_end=line_of(start - 1),
            )
            f.link(mid, sid, line_start=line_of(cursor))
        cursor = max(cursor, end)
    for m in CALL.finditer(clean):
        target = re.sub(r"\s+", "", m[1])
        line_start = clean.rfind("\n", 0, m.start()) + 1
        prefix = clean[line_start : m.start()]
        if target.casefold() in KEYWORDS or re.search(
            r"(?i)\b(?:процедура|функция|procedure|function|новый|new)\s*$", prefix
        ):
            continue
        f.reference(
            containing(m.start()),
            target,
            "CALL_CANDIDATE",
            "lexical",
            line_start=line_of(m.start()),
            args_count=counts.get(m.end() - 1),
        )
    for m in DATA_REFERENCE.finditer(clean):
        f.reference(
            containing(m.start()),
            f"{m[1]}.{m[2]}",
            "DATA_ACCESS_CANDIDATE",
            "lexical",
            line_start=line_of(m.start()),
            member=m[3] or "",
        )
    for m in NON_CODE.finditer(text):
        if not m[0].startswith('"'):
            continue
        literal = m[0][1:-1].replace('""', '"')
        literal = re.sub(r"(?m)^[ \t]*\|", "", literal)
        if not re.match(r"\s*(?:ВЫБРАТЬ|SELECT)\b", literal, re.I):
            continue
        qid = f.record(
            "QueryLiteral",
            f"{module_key}/query/{m.start()}",
            "Текст запроса в BSL",
            {"text": literal, "assembly_status": "literal_only_not_evaluated"},
            line_start=line_of(m.start()),
            line_end=line_of(m.end() - 1),
        )
        f.link(containing(m.start()), qid, line_start=line_of(m.start()))
        query_references(f, qid, literal, line_start=line_of(m.start()))
    f.diagnostics.append(
        {
            "code": "static_analysis_limits",
            "severity": "info",
            "detail": "Calls/data references are lexical candidates; dynamic expressions and query assembly are not executed.",
        }
    )
    return f.result()
