from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET

from . import __version__ as VERSION
from .bsl_parser import parse_bsl
from .common import (
    Facts,
    FORM_NS,
    MD_NS,
    NON_DATA_KINDS,
    SKD_NS,
    child,
    digest,
    json_text,
    local,
    value,
)
from .xml_parser import parse_xml


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def implementation_hash():
    root = Path(__file__).parent
    names = [
        "__init__.py",
        "common.py",
        "bsl_parser.py",
        "xml_parser.py",
        "configuration_processing.py",
        "vendor/bsl_scanner.py",
    ]
    parts = [(name, file_hash(root / name)) for name in names]
    return digest(json_text(parts).encode())


def configuration_identity(path):
    data = path.read_bytes()
    probe = data.replace(b"\x00", b"").upper()
    if b"<!DOCTYPE" in probe or b"<!ENTITY" in probe:
        raise ValueError("DTD/entity declarations are unsupported")
    root = ET.fromstring(data)
    config = next((e for e in root if local(e.tag) == "Configuration"), None)
    if config is None:
        raise ValueError("Configuration.xml has no Configuration element")
    props = child(config, "Properties")
    identity = {"sha256": digest(data), "uuid": config.get("uuid")}
    if props is not None:
        identity.update(
            {
                key: value(props, key)
                for key in ("Name", "Version", "Vendor", "CompatibilityMode")
            }
        )
    return identity


def classify(path, root=None):
    suffix, name = Path(path).suffix.lower(), Path(path).name.lower()
    if suffix == ".bsl":
        return "bsl", "supported", None
    if suffix == ".xml" and root is not None:
        tag, namespace = local(root.tag), root.tag.partition("}")[0].lstrip("{")
        if tag == "MetaDataObject" and namespace == MD_NS:
            kind = local(root[0].tag) if len(root) else ""
            if kind in NON_DATA_KINDS:
                return "metadata_presentation", "excluded", "presentation_object"
            return "metadata", "supported", None
        if tag == "DataCompositionSchema" and namespace == SKD_NS:
            return "skd", "supported", None
        if tag == "Form" and namespace == FORM_NS:
            return "form", "supported", None
        if tag == "ConfigDumpInfo":
            return "dumpinfo", "supported", None
        if name == "predefined.xml" and tag == "PredefinedData":
            return "predefined", "supported", None
        if name == "rights.xml":
            return "rights", "excluded", "permissions_deferred"
        if tag in {
            "Help",
            "ExtPicture",
            "AppearanceTemplate",
            "ClientApplicationInterface",
            "CommandInterface",
            "HomePageWorkArea",
            "Style",
        }:
            return (
                "presentation_xml" if tag != "Help" else "help_descriptor",
                "excluded",
                "presentation_or_help_wrapper",
            )
        if tag in {"ExchangePlanContent", "JobSchedule", "GraphicalSchema"}:
            return "auxiliary", "supported", None
        return "xml_other", "unsupported", "unsupported_xml_root"
    if suffix in {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".ico"}:
        return "image", "excluded", "presentation_asset"
    if suffix in {".html", ".htm"}:
        return "help", "supported", None
    if suffix in {".bin", ".zip", ".cf", ".cfe", ".mxl"}:
        return "binary", "unsupported", "binary_extraction_not_implemented"
    return "other", "unsupported", "unsupported_format"


def read_xml(data):
    probe = data.replace(b"\x00", b"").upper()
    if b"<!DOCTYPE" in probe or b"<!ENTITY" in probe:
        raise ValueError("DTD/entity declarations are unsupported")
    return ET.fromstring(data)


def parse_facts(data, facts, category, root=None):
    """One parser dispatch for initial preparation and incremental updates."""
    if category == "bsl":
        return parse_bsl(data, facts)
    if category == "help":
        from .xml_parser import parse_help

        return parse_help(data, facts)
    return parse_xml(root if root is not None else read_xml(data), facts, category)


def process_file(job):
    source, relative, output, namespace, parse, *reuse = job
    path = Path(source) / relative
    row = {
        "path": relative,
        "namespace": namespace,
        "size": 0,
        "sha256": None,
        "category": "xml" if path.suffix.lower() == ".xml" else "unknown",
        "status": "error",
        "artifact": None,
    }
    started = time.perf_counter()
    stage = "read"
    try:
        before = path.lstat()
        row["size"] = before.st_size
        row["mtime_ns"] = before.st_mtime_ns
        if path.is_symlink():
            row.update(status="excluded", reason="symlink_not_followed")
            return row
        root = None
        if path.suffix.lower() in {".xml", ".bsl", ".html", ".htm"}:
            data = path.read_bytes()
            row["sha256"] = digest(data)
        else:
            data = None
            row["sha256"] = file_hash(path)
        if reuse:
            previous, old = reuse[0]
            if (
                old
                and old.get("sha256") == row["sha256"]
                and old.get("status") != "error"
            ):
                current_stat = {k: row[k] for k in ("size", "mtime_ns", "sha256")}
                row = dict(old)
                row.update(current_stat)
                if row.get("artifact"):
                    destination = Path(output) / row["artifact"]
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    os.link(Path(previous) / row["artifact"], destination)
                row["reused"] = True
                after = path.lstat()
                if (before.st_size, before.st_mtime_ns, before.st_ino) != (
                    after.st_size,
                    after.st_mtime_ns,
                    after.st_ino,
                ):
                    raise ValueError("Source changed during reuse")
                return row
        if path.suffix.lower() == ".xml":
            stage = "xml_read"
            # Exports require no DTD; reject entity declarations rather than expand them.
            root = read_xml(data)
            row["xml_root"] = root.tag
        row["category"], status, row["reason"] = classify(relative, root)
        row["status"] = "classified" if status == "supported" and not parse else status
        if status == "supported" and parse:
            stage = "parse"
            facts = Facts(relative, row["sha256"], namespace)
            parse_started = time.perf_counter()
            result = parse_facts(data, facts, row["category"], root)
            row["parse_ms"] = round((time.perf_counter() - parse_started) * 1000, 3)
            row["record_kinds"] = dict(Counter(r["kind"] for r in result["records"]))
            row["record_count"] = len(result["records"])
            row["link_count"] = len(result["links"])
            row["reference_count"] = len(result["references"])
            row["diagnostic_counts"] = dict(
                Counter(d["code"] for d in result["diagnostics"])
            )
            artifact = f"files/{row['category']}/{digest((namespace + '/' + relative).encode())}.json.gz"
            stage = "write_artifact"
            destination = Path(output) / artifact
            destination.parent.mkdir(parents=True, exist_ok=True)
            result.update(
                format_version=1,
                parser_version=VERSION,
                source={k: row[k] for k in ("path", "namespace", "sha256", "size")},
            )
            with gzip.open(
                destination, "wt", encoding="utf-8", compresslevel=1
            ) as stream:
                stream.write(json_text(result))
                stream.write("\n")
            row.update(status="parsed", artifact=artifact)
        stage = "verify_source_stat"
        after = path.lstat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ino,
        ):
            raise ValueError("Source changed during processing")
    except Exception as exc:
        # No source snippets or potentially sensitive literal values in logs/errors.
        row.update(
            status="error",
            reason=type(exc).__name__,
            error_code="read_classify_or_parse_failed",
            error_stage=stage,
        )
        if isinstance(exc, ET.ParseError):
            row["error_location"] = list(exc.position)
    row["total_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return row


def discover(source):
    return sorted(
        p.relative_to(source).as_posix()
        for p in source.rglob("*")
        if p.is_file() or p.is_symlink()
    )


def verify_one(job):
    source, row = job
    if row.get("sha256") is None:
        return None
    path = Path(source) / row["path"]
    try:
        if path.is_symlink() or file_hash(path) != row["sha256"]:
            return row["path"]
    except OSError:
        return row["path"]
    return None


def run(
    source: Path, output: Path, mode: str, workers: int, namespace: str, previous=None
):
    if mode not in {"inventory", "parse"}:
        raise ValueError("mode must be inventory or parse")
    if workers < 1:
        raise ValueError("workers must be positive")
    source, output = source.resolve(), output.resolve()
    if not source.is_dir():
        raise ValueError("Source directory does not exist")
    if (
        output == source
        or output.is_relative_to(source)
        or source.is_relative_to(output)
    ):
        raise ValueError("Output must be separate from the source directory")
    if not (source / "Configuration.xml").is_file():
        raise ValueError("Source must contain Configuration.xml")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(mode=0o700, exist_ok=False)
    started = time.perf_counter()
    parser_hash = implementation_hash()
    configuration = configuration_identity(source / "Configuration.xml")
    paths = discover(source)
    old = {}
    if previous and mode == "parse":
        previous = Path(previous).resolve()
        prior = json.loads((previous / "summary.json").read_text(encoding="utf-8"))
        if (
            prior.get("success")
            and prior["parser_sha256"] == parser_hash
            and prior["namespace"] == namespace
        ):
            if file_hash(previous / "manifest.jsonl") != prior["manifest_sha256"]:
                raise ValueError("Previous parse manifest changed")
            old = {
                r["path"]: r
                for r in map(
                    json.loads,
                    (previous / "manifest.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines(),
                )
            }
    jobs = [
        (
            str(source),
            p,
            str(output),
            namespace,
            mode != "inventory",
            (str(previous), old.get(p)),
        )
        for p in paths
    ]
    rows = []
    last_progress = time.monotonic()
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        results = (
            executor.map(process_file, jobs, chunksize=4)
            if executor
            else map(process_file, jobs)
        )
        with (output / "manifest.jsonl").open("w", encoding="utf-8") as stream:
            for row in results:
                stream.write(json_text(row) + "\n")
                rows.append(row)
                if time.monotonic() - last_progress > 10:
                    print(
                        json_text({"processed": len(rows), "total": len(paths)}),
                        flush=True,
                    )
                    last_progress = time.monotonic()
        # Rehash all inventoried bytes; stat-only checks would miss preserved timestamps.
        verify_jobs = [(str(source), row) for row in rows]
        verified = (
            executor.map(verify_one, verify_jobs, chunksize=32)
            if executor
            else map(verify_one, verify_jobs)
        )
        changed = [p for p in verified if p is not None]
        if mode != "sample" and discover(source) != paths:
            changed.append("<file_set_changed>")
        if file_hash(source / "Configuration.xml") != configuration["sha256"]:
            changed.append("Configuration.xml")
    finally:
        if executor:
            executor.shutdown(wait=True, cancel_futures=True)
    records, diagnostics = Counter(), Counter()
    for row in rows:
        records.update(row.get("record_kinds", {}))
        diagnostics.update(row.get("diagnostic_counts", {}))
    summary = {
        "format_version": 1,
        "parser_version": VERSION,
        "parser_sha256": parser_hash,
        "configuration": configuration,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "namespace": namespace,
        "mode": mode,
        "workers": workers,
        "files": len(rows),
        "bytes": sum(r["size"] for r in rows),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "categories": dict(Counter(r["category"] for r in rows)),
        "category_statuses": dict(
            Counter(f"{r['category']}:{r['status']}" for r in rows)
        ),
        "record_kinds": dict(records),
        "records": sum(records.values()),
        "links": sum(r.get("link_count", 0) for r in rows),
        "pending_references": sum(r.get("reference_count", 0) for r in rows),
        "reused_files": sum(bool(r.get("reused")) for r in rows),
        "diagnostics": dict(diagnostics),
        "source_changed": changed,
        "manifest_sha256": file_hash(output / "manifest.jsonl"),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "limitations": [
            "No cross-file reference resolution yet; references remain candidates.",
            "BSL scanner is not a full compiler; no code or dynamic query execution.",
            "Lexical query references are not a full query AST.",
            "Permission contents, spreadsheets, WSDL/XSD and binary templates are not parsed in this stage.",
            "Artifacts may contain source credentials; local only, not ready for external APIs.",
        ],
    }
    summary["parser_changed"] = implementation_hash() != parser_hash
    summary["success"] = (
        not changed
        and not summary["parser_changed"]
        and not summary["statuses"].get("error")
        and summary.get("quality_passed", True)
    )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary
