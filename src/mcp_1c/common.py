from __future__ import annotations

import hashlib
import json
import re
import os
import tempfile
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET
from contextlib import contextmanager


MD_NS = "http://v8.1c.ru/8.3/MDClasses"
SKD_NS = "http://v8.1c.ru/8.1/data-composition-system/schema"
FORM_NS = "http://v8.1c.ru/8.3/xcf/logform"
XSI = "{http://www.w3.org/2001/XMLSchema-instance}type"

# Hierarchical export vocabulary; not a list of business entities specific to UNF.
FOLDERS = {
    "Catalogs": "Catalog",
    "Documents": "Document",
    "Reports": "Report",
    "DataProcessors": "DataProcessor",
    "InformationRegisters": "InformationRegister",
    "AccumulationRegisters": "AccumulationRegister",
    "AccountingRegisters": "AccountingRegister",
    "CalculationRegisters": "CalculationRegister",
    "CommonModules": "CommonModule",
    "CommonForms": "CommonForm",
    "CommonCommands": "CommonCommand",
    "CommonTemplates": "CommonTemplate",
    "Enums": "Enum",
    "Constants": "Constant",
    "Subsystems": "Subsystem",
    "SessionParameters": "SessionParameter",
    "Roles": "Role",
    "ExchangePlans": "ExchangePlan",
    "XDTOPackages": "XDTOPackage",
    "WebServices": "WebService",
    "HTTPServices": "HTTPService",
    "WSReferences": "WSReference",
    "WebSocketClients": "WebSocketClient",
    "EventSubscriptions": "EventSubscription",
    "ScheduledJobs": "ScheduledJob",
    "SettingsStorages": "SettingsStorage",
    "FunctionalOptions": "FunctionalOption",
    "FunctionalOptionsParameters": "FunctionalOptionsParameter",
    "DefinedTypes": "DefinedType",
    "CommonAttributes": "CommonAttribute",
    "FilterCriteria": "FilterCriterion",
    "DocumentJournals": "DocumentJournal",
    "DocumentNumerators": "DocumentNumerator",
    "ChartsOfCharacteristicTypes": "ChartOfCharacteristicTypes",
    "ChartsOfCalculationTypes": "ChartOfCalculationTypes",
    "ChartsOfAccounts": "ChartOfAccounts",
    "Sequences": "Sequence",
    "BusinessProcesses": "BusinessProcess",
    "Tasks": "Task",
    "IntegrationServices": "IntegrationService",
    "ExternalDataSources": "ExternalDataSource",
    "CommonPictures": "CommonPicture",
    "Styles": "Style",
    "StyleItems": "StyleItem",
    "Languages": "Language",
    "CommandGroups": "CommandGroup",
    "Interfaces": "Interface",
    "Bots": "Bot",
}
NESTED = {
    "Forms": "Form",
    "Templates": "Template",
    "Commands": "Command",
    "Subsystems": "Subsystem",
}
NON_DATA_KINDS = {
    "CommonPicture",
    "Style",
    "StyleItem",
    "Language",
    "CommandGroup",
    "Interface",
}


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def child(e: ET.Element, name: str):
    return next((c for c in e if local(c.tag) == name), None)


def value(e: ET.Element, name: str, default="") -> str:
    c = child(e, name)
    return (c.text or "").strip() if c is not None else default


def xml_paths(root: ET.Element):
    paths = {root: f"/{local(root.tag)}[1]"}
    stack = [root]
    while stack:
        parent = stack.pop()
        counts = {}
        for c in parent:
            key = local(c.tag)
            counts[key] = counts.get(key, 0) + 1
            paths[c] = f"{paths[parent]}/{key}[{counts[key]}]"
            stack.append(c)
    return paths


def qname(path: str) -> str:
    p = list(PurePosixPath(path).parts)
    if not p or p[0] not in FOLDERS or len(p) < 2:
        return "Configuration"
    result = [FOLDERS[p[0]], PurePosixPath(p[1]).stem]
    i = 2
    while i + 1 < len(p) and p[i] in NESTED:
        result.extend([NESTED[p[i]], PurePosixPath(p[i + 1]).stem])
        i += 2
    return ".".join(result)


def identifier(namespace: str, key: str) -> str:
    return f"{namespace}:{key}"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def decode(data: bytes) -> tuple[str, str]:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16").replace("\r\n", "\n").replace("\r", "\n"), "utf-16"
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return data.decode(enc).replace("\r\n", "\n").replace("\r", "\n"), enc
        except UnicodeDecodeError:
            continue
    raise ValueError("Unsupported text encoding; no lossy decoding")


class Facts:
    def __init__(self, path: str, sha256: str, namespace: str):
        self.path, self.sha256, self.namespace = path, sha256, namespace
        self.records, self.links, self.references, self.diagnostics = [], [], [], []

    def evidence(self, **location):
        return {"path": self.path, "sha256": self.sha256, **location}

    def record(self, kind: str, key: str, name: str, properties=None, **location):
        rid = identifier(self.namespace, key)
        self.records.append(
            {
                "id": rid,
                "kind": kind,
                "name": name,
                "properties": properties or {},
                "evidence": self.evidence(**location),
            }
        )
        return rid

    def link(self, source: str, target: str, kind="CONTAINS", **location):
        self.links.append(
            {
                "source": source,
                "target": target,
                "kind": kind,
                "confidence": "declared",
                "evidence": self.evidence(**location),
            }
        )

    def reference(
        self, source: str, target: str, kind: str, confidence="declared", **location
    ):
        # External references are deliberately not graph edges until resolution.
        self.references.append(
            {
                "source": source,
                "target_name": target,
                "kind": kind,
                "confidence": confidence,
                "resolution": "pending",
                "evidence": self.evidence(**location),
            }
        )

    def result(self):
        ids = [r["id"] for r in self.records]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate local record identifiers")
        known = set(ids)
        if any(
            e["source"] not in known or e["target"] not in known for e in self.links
        ):
            raise ValueError("Dangling local containment link")
        if any(r["source"] not in known for r in self.references):
            raise ValueError("Reference without local source")
        return {
            "records": self.records,
            "links": self.links,
            "references": self.references,
            "diagnostics": self.diagnostics,
        }


def json_text(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


DATA_NAMES = (
    "РегистрНакопления|РегистрСведений|РегистрБухгалтерии|РегистрРасчета|"
    "Справочник|Документ|ПланСчетов|ПланВидовХарактеристик|Перечисление|"
    "РегистрыНакопления|РегистрыСведений|РегистрыБухгалтерии|РегистрыРасчета|"
    "Справочники|Документы|ПланыСчетов|ПланыВидовХарактеристик|Перечисления|Константы|"
    "ПланВидовРасчета|ПланыВидовРасчета|БизнесПроцесс|БизнесПроцессы|Задача|Задачи|ПланОбмена|ПланыОбмена|"
    "AccumulationRegister|InformationRegister|AccountingRegister|CalculationRegister|Catalog|Document|Enum|"
    "AccumulationRegisters|InformationRegisters|AccountingRegisters|CalculationRegisters|Catalogs|Documents|Enums|Constants"
)
DATA_REFERENCE = re.compile(
    rf"\b({DATA_NAMES})\s*\.\s*([\w]+)(?:\s*\.\s*([\w]+))?", re.I
)


def query_references(facts: Facts, source: str, text: str, **location):
    # Lexical candidates: not a complete query-language AST or verified execution path.
    clean = re.sub(r'//[^\n]*|"(?:""|[^"])*"', lambda m: " " * len(m[0]), text)
    aliases = {}
    for m in DATA_REFERENCE.finditer(clean):
        prefix = clean[: m.start()].rstrip()
        if not re.search(r"\b(?:ИЗ|СОЕДИНЕНИЕ|FROM|JOIN)$", prefix, re.I):
            facts.reference(
                source,
                f"{m[1]}.{m[2]}",
                "QUERY_METADATA_REFERENCE",
                "lexical",
                **location,
                offset=m.start(),
            )
            continue
        pos = m.end()
        while pos < len(clean) and clean[pos].isspace():
            pos += 1
        if pos < len(clean) and clean[pos] == "(":
            depth = 1
            pos += 1
            while pos < len(clean) and depth:
                depth += (clean[pos] == "(") - (clean[pos] == ")")
                pos += 1
        alias_match = re.match(r"\s*(?:КАК|AS)\s+(\w+)", clean[pos:], re.I)
        alias = alias_match[1] if alias_match else m[2]
        target = f"{m[1]}.{m[2]}"
        aliases.setdefault(alias.casefold(), []).append((target, m[3] or ""))
        facts.reference(
            source,
            target,
            "DATA_SOURCE_CANDIDATE",
            "lexical",
            **location,
            offset=m.start(),
            virtual_table=m[3] or "",
            alias=alias,
        )
    for m in re.finditer(r"\b(\w+)\s*\.\s*(\w+)\b", clean):
        candidates = aliases.get(m[1].casefold(), [])
        if len(candidates) == 1:
            target, virtual = candidates[0]
            facts.reference(
                source,
                target + "." + m[2],
                "QUERY_FIELD_CANDIDATE",
                "lexical",
                **location,
                offset=m.start(),
                virtual_table=virtual,
                field=m[2],
            )


def write_json_atomic(path, value):
    """Publish a complete report, keeping the previous report on write failure."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def file_lock(path, exclusive=True, label="Operation"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(
                    stream.fileno(),
                    msvcrt.LK_NBLCK if exclusive else msvcrt.LK_NBRLCK,
                    1,
                )
            else:
                import fcntl

                fcntl.flock(
                    stream,
                    (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB,
                )
        except OSError as exc:
            raise RuntimeError(label + " is busy; retry later") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)
