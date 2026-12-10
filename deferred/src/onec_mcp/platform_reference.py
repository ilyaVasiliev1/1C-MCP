"""Local, versioned corpus of the installed 1C platform reference.

Only reads HBK files. Produces auditable pages, typed cards, exact lookup and
source-covering embedding inputs; makes no embedding or other network requests.
"""

from __future__ import annotations
from . import settings

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import html
import itertools
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import time
import sys
from importlib.metadata import version as package_version

from .common import digest, json_text
from .pipeline import file_hash
from .vendor.help_archive import HelpBookArchive


BOOKS = {
    "shcntx": "shcntx_ru.hbk",
    "shquery": "shquery_ru.hbk",
    "shlang": "shlang_ru.hbk",
}
SCHEMA_VERSION = 1
BLOCK_TAGS = {
    "p",
    "div",
    "li",
    "tr",
    "table",
    "pre",
    "blockquote",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
}


def classify_entry(name, raw):
    base = PurePosixPath(name).name
    if base == "__categories__" or base.startswith("_CONTENTS_NODE_"):
        return "service"
    if name.lower().endswith(".st"):
        return "editor_template"
    if name.lower().endswith((".png", ".gif", ".jpeg", ".jpg", ".css", ".js")):
        return "asset"
    probe = raw[:1024].lstrip(b"\xef\xbb\xbf \r\n\t").lower()
    if b"<html" in probe or b"<!doctype html" in probe or b"<body" in probe:
        return "document"
    return "unsupported"


def bilingual(title):
    from .vendor.help_names import split_name_ru_en

    ru, en = split_name_ru_en(title)
    if en is None and title.endswith(")") and " (" in title:
        candidate_ru, candidate_en = title.rsplit(" (", 1)
        if re.search("[A-Za-z]", candidate_en):
            return candidate_ru, candidate_en[:-1]
    return ru, en


def plain_text(soup):
    """Preserve code punctuation/literal spacing; add block/br boundaries only."""
    from bs4 import NavigableString, Tag
    from bs4.element import Comment, Doctype

    parts = []

    def visit(node, code=False):
        if isinstance(node, (Comment, Doctype)):
            return
        if isinstance(node, NavigableString):
            text = str(node).replace("\xa0", " ")
            parts.append(text if code else re.sub(r"\s+", " ", text))
            return
        if not isinstance(node, Tag) or node.name in {"script", "style", "head"}:
            return
        if node.name == "br":
            parts.append("\n")
            return
        code = (
            code
            or node.name in {"pre", "code", "tt", "samp"}
            or "V8SH_codesample" in node.get("class", [])
        )
        if node.name in BLOCK_TAGS:
            parts.append("\n")
        for item in node.children:
            visit(item, code)
        if node.name in BLOCK_TAGS:
            parts.append("\n")
        elif node.name in {"td", "th"}:
            parts.append("\t")

    visit(soup.body or soup)
    return re.sub(r"\n{3,}", "\n\n", "".join(parts)).strip()


def sections(soup):
    from bs4 import Tag
    from .vendor.help_html import nodes_until_boundary

    result = []
    for header in soup.find_all("p", class_="V8SH_chapter"):
        nodes = nodes_until_boundary(header, {"V8SH_chapter"})
        body = "".join(
            str(n) if isinstance(n, Tag) else html.escape(str(n), quote=False)
            for n in nodes
        )
        from bs4 import BeautifulSoup

        fragment = BeautifulSoup(body, "html.parser")
        result.append(
            {
                "heading": header.get_text(" ", strip=True).rstrip(":"),
                "text": plain_text(fragment),
                "links": [
                    {"label": a.get_text(" ", strip=True), "href": a["href"]}
                    for a in fragment.find_all("a", href=True)
                ],
            }
        )
    return result


def fragments(text, limit=4000, overlap=300):
    if not 0 <= overlap < limit:
        raise ValueError("Chunk overlap must be smaller than its limit")
    start = 0
    while start < len(text):
        end = min(len(text), start + limit)
        if end < len(text):
            boundary = text.rfind("\n", start + limit // 2, end)
            if boundary > start:
                end = boundary + 1
        yield start, end, text[start:end]
        if end == len(text):
            return
        start = max(start + 1, end - overlap)


def parse_page(job):
    from bs4 import BeautifulSoup
    from .vendor.help_html import HTMLParser, escape_pseudo_tags
    from .vendor.help_articles import decode_article, parse_article_file

    book, entry, raw, version = job
    decoded = decode_article(raw)
    soup = BeautifulSoup(escape_pseudo_tags(decoded), "html.parser")
    for tag in soup.find_all(["script", "style"]):
        tag.decompose()
    heading = soup.find("h1")
    title = heading.get_text(" ", strip=True) if heading else PurePosixPath(entry).stem
    full = plain_text(soup)
    page_id = f"platform/{version}/{book}/{entry}"
    topics = []
    if book == "shcntx" and entry.startswith("objects/"):
        doc = HTMLParser().parse_html_content(raw, entry)
        if doc is None:
            raise ValueError("Empty API card")
        card = doc.model_dump(mode="json")
        card.pop(
            "id", None
        )  # Names are not unique; identity is the versioned page locator.
        kind = (
            "category"
            if re.fullmatch(r"catalog\d+\.html", PurePosixPath(entry).name)
            else card["type"]
        )
        ru, en = bilingual(doc.name)
        topics.append(
            {
                "id": page_id,
                "page_id": page_id,
                "kind": kind,
                "title": title,
                "name_ru": ru,
                "name_en": en,
                "owner": doc.object or "",
                "full_path": doc.full_path,
                "card": card,
                "text": full,
            }
        )
    elif book == "shcntx":
        kind = (
            "query_field"
            if "/fields/" in entry
            else "query_parameter"
            if re.search(r"/(?:params|parameters)/", entry)
            else "query_table"
        )
        ru, en = bilingual(title)
        topics.append(
            {
                "id": page_id,
                "page_id": page_id,
                "kind": kind,
                "title": title,
                "name_ru": ru.rsplit(".", 1)[-1],
                "name_en": en.rsplit(".", 1)[-1] if en else None,
                "owner": ru.rsplit(".", 1)[0] if "." in ru else "",
                "full_path": ru,
                "card": {"sections": sections(soup)},
                "text": full,
            }
        )
    else:
        articles = parse_article_file(book, entry, decoded)
        for doc in articles:
            anchor = doc.source_file.partition("#")[2]
            name_ru, name_en = bilingual(doc.name)
            topics.append(
                {
                    "id": page_id + ("#" + anchor if anchor else ""),
                    "page_id": page_id,
                    "kind": "article",
                    "title": doc.name,
                    "name_ru": name_ru,
                    "name_en": name_en,
                    "owner": "",
                    "full_path": doc.source_file,
                    "card": doc.model_dump(mode="json"),
                    "text": doc.description,
                }
            )
        if not topics and full:
            topics.append(
                {
                    "id": page_id,
                    "page_id": page_id,
                    "kind": "article",
                    "title": title,
                    "name_ru": title,
                    "name_en": None,
                    "owner": "",
                    "full_path": entry,
                    "card": {},
                    "text": full,
                }
            )
    if len({t["id"] for t in topics}) != len(topics):
        raise ValueError("Duplicate topic anchors")
    return {
        "id": page_id,
        "book": book,
        "entry": entry,
        "title": title,
        "html_sha256": digest(raw),
        "full_text": full,
        "topics": topics,
        "links": [
            {"label": a.get_text(" ", strip=True), "href": a["href"]}
            for a in soup.find_all("a", href=True)
        ],
    }


def parse_batch(jobs):
    results = []
    for job in jobs:
        try:
            results.append({"page": parse_page(job)})
        except Exception as exc:
            results.append(
                {"error": type(exc).__name__, "book": job[0], "entry": job[1]}
            )
    return results


def bounded_parse(executor, jobs, workers):
    if executor is None:
        for job in jobs:
            yield from parse_batch([job])
        return
    batches = iter(lambda: list(itertools.islice(jobs, 16)), [])
    pending = deque()
    for batch in itertools.islice(batches, workers * 2):
        pending.append(executor.submit(parse_batch, batch))
    while pending:
        yield from pending.popleft().result()
        batch = next(batches, None)
        if batch:
            pending.append(executor.submit(parse_batch, batch))


def sample_entries(book, archive):
    selected = []
    for entry in archive.names():
        if (
            book == "shcntx"
            and "/Query/methods/SetParameter" in entry
            and entry.endswith(".html")
        ):
            selected.append(entry)
            break
    for entry in archive.names():
        if entry.endswith(".st") or PurePosixPath(entry).name.startswith("_"):
            continue
        if book == "shcntx" and not entry.startswith("tables/"):
            continue
        raw = archive.read(entry)
        match = re.search(rb"<h1[^>]*>(.*?)</h1>", raw, re.S | re.I)
        if not match:
            continue
        title = html.unescape(re.sub("<[^>]+>", "", match[1].decode("utf-8-sig")))
        if (
            (
                book == "shcntx"
                and title.startswith("РегистрНакопления.")
                and ".Обороты" in title
            )
            or (book == "shquery" and "СГРУППИРОВАТЬ ПО" in title)
            or (book == "shlang" and "for each" in title.casefold())
        ):
            selected.append(entry)
            break
    expected = 2 if book == "shcntx" else 1
    if len(selected) != expected:
        raise ValueError("Sample page selector did not find expected source topics")
    return set(selected)


def build(source, output, version, workers=4, sample=False):
    source, output = Path(source).resolve(), Path(output).resolve()
    if (
        source == output
        or output.is_relative_to(source)
        or source.is_relative_to(output)
    ):
        raise ValueError("Output must be separate from installed platform files")
    if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", source.name) and source.name != version:
        raise ValueError("Platform version does not match the source directory")
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    code_root = Path(__file__).parent
    code_paths = [Path(__file__), *sorted((code_root / "vendor").glob("help_*.py"))]
    code_hash = digest(
        json_text(
            [(p.relative_to(code_root).as_posix(), file_hash(p)) for p in code_paths]
        ).encode()
    )
    db = sqlite3.connect(output / "corpus.sqlite", uri=True)
    db.executescript("""
      CREATE TABLE pages(id TEXT PRIMARY KEY,book TEXT,entry TEXT,title TEXT,full_text TEXT,html_sha TEXT,links_json TEXT);
      CREATE TABLE topics(id TEXT PRIMARY KEY,page_id TEXT,kind TEXT,title TEXT,name_norm TEXT,name_en_norm TEXT,owner_norm TEXT,path_norm TEXT,record_json TEXT);
      CREATE TABLE fragments(id TEXT PRIMARY KEY,page_id TEXT,start INTEGER,end INTEGER,embedding_input TEXT,record_json TEXT);
      CREATE INDEX fragment_page ON fragments(page_id,start);
      CREATE INDEX topic_name ON topics(name_norm); CREATE INDEX topic_english ON topics(name_en_norm);
      CREATE INDEX topic_path ON topics(path_norm); CREATE INDEX topic_owner ON topics(owner_norm);
    """)
    books, kinds, errors = [], Counter(), []
    entries, pages, topics, chunks = 0, 0, 0, 0
    text_chars, input_chars = 0, 0
    last_progress = time.monotonic()
    outputs = {
        name: gzip.open(
            output / (name + ".jsonl.gz"), "wt", encoding="utf-8", compresslevel=1
        )
        for name in ["entries", "raw-pages", "pages", "topics", "fragments"]
    }
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for book, filename in BOOKS.items():
            path = source / filename
            sha = file_hash(path)
            book_stats = {
                "book": book,
                "source": str(path),
                "sha256": sha,
                "bytes": path.stat().st_size,
                "entries": 0,
                "entry_statuses": Counter(),
                "documents": 0,
                "topics": 0,
                "crc_verified": 0,
            }
            with HelpBookArchive(path) as archive:
                names = sorted(archive.names())
                if len(names) != len(set(names)):
                    raise ValueError("Duplicate paths in book archive")
                book_stats["container_elements"] = archive.elements_manifest
                selected = sample_entries(book, archive) if sample else None

                def jobs():
                    nonlocal entries
                    for entry in names:
                        raw = archive.read(
                            entry
                        )  # Includes ZIP CRC verification for every entry.
                        classification = classify_entry(entry, raw)
                        status = classification
                        if (
                            classification == "document"
                            and selected is not None
                            and entry not in selected
                        ):
                            status = "not_selected_in_sample"
                        entry_record = {
                            "book": book,
                            "entry": entry,
                            "bytes": len(raw),
                            "sha256": digest(raw),
                            "status": status,
                        }
                        outputs["entries"].write(json_text(entry_record) + "\n")
                        entries += 1
                        book_stats["entries"] += 1
                        book_stats["crc_verified"] += 1
                        book_stats["entry_statuses"][status] += 1
                        if status == "document":
                            outputs["raw-pages"].write(
                                json_text(
                                    {
                                        **entry_record,
                                        "html": raw.decode("utf-8-sig"),
                                        "source_hbk_sha256": sha,
                                    }
                                )
                                + "\n"
                            )
                            yield book, entry, raw, version

                for result in bounded_parse(executor, iter(jobs()), workers):
                    if "error" in result:
                        errors.append(result)
                        continue
                    page = result["page"]
                    full = page["full_text"]
                    evidence = {
                        "platform_version": version,
                        "language": "ru",
                        "book": filename,
                        "hbk_path": str(path),
                        "hbk_sha256": sha,
                        "entry": page["entry"],
                        "html_sha256": page["html_sha256"],
                    }
                    page["source"] = evidence
                    page_topics = page.pop("topics")
                    outputs["pages"].write(json_text(page) + "\n")
                    db.execute(
                        "INSERT INTO pages VALUES (?,?,?,?,?,?,?)",
                        (
                            page["id"],
                            book,
                            page["entry"],
                            page["title"],
                            full,
                            page["html_sha256"],
                            json_text(page["links"]),
                        ),
                    )
                    for topic in page_topics:
                        topic["source"] = evidence
                        topic["missing_fields"] = (
                            [
                                field
                                for field in [
                                    "variants",
                                    "availability",
                                    "version_from",
                                    "examples",
                                ]
                                if not topic["card"].get(field)
                            ]
                            if topic["kind"]
                            not in {
                                "article",
                                "query_table",
                                "query_field",
                                "query_parameter",
                            }
                            else []
                        )
                        topic["missing_fields_note"] = (
                            "not extracted or not specified; never inferred"
                        )
                        outputs["topics"].write(json_text(topic) + "\n")
                        db.execute(
                            "INSERT INTO topics VALUES (?,?,?,?,?,?,?,?,?)",
                            (
                                topic["id"],
                                page["id"],
                                topic["kind"],
                                topic["title"],
                                topic["name_ru"].casefold(),
                                (topic["name_en"] or "").casefold(),
                                topic["owner"].casefold(),
                                topic["full_path"].casefold(),
                                json_text(topic),
                            ),
                        )
                        kinds[topic["kind"]] += 1
                    covered = 0
                    for n, (left, right, body) in enumerate(fragments(full)):
                        if left > covered or right <= left or body != full[left:right]:
                            raise ValueError("Fragment gap or source mismatch")
                        covered = max(covered, right)
                        header = f"Платформа 1С {version}. Книга: {book}. Тема: {page['title']}."
                        embedding_input = header + "\n\n" + body
                        row = {
                            "id": page["id"] + f"/fragment/{n}",
                            "page_id": page["id"],
                            "topic_ids": [t["id"] for t in page_topics],
                            "source": evidence,
                            "start": left,
                            "end": right,
                            "text": body,
                            "embedding_input": embedding_input,
                            "input_sha256": digest(embedding_input.encode()),
                            "token_count": None,
                        }
                        outputs["fragments"].write(json_text(row) + "\n")
                        db.execute(
                            "INSERT INTO fragments VALUES (?,?,?,?,?,?)",
                            (
                                row["id"],
                                page["id"],
                                left,
                                right,
                                embedding_input,
                                json_text(row),
                            ),
                        )
                        chunks += 1
                        input_chars += len(embedding_input)
                    if covered != len(full):
                        raise ValueError("Page not fully covered by fragments")
                    pages += 1
                    topics += len(page_topics)
                    text_chars += len(full)
                    book_stats["documents"] += 1
                    book_stats["topics"] += len(page_topics)
                    if time.monotonic() - last_progress >= 10:
                        print(
                            json_text(
                                {
                                    "book": book,
                                    "pages": pages,
                                    "topics": topics,
                                    "fragments": chunks,
                                }
                            ),
                            flush=True,
                        )
                        db.commit()
                        last_progress = time.monotonic()
                if file_hash(path) != sha:
                    raise ValueError("Installed source book changed during extraction")
            book_stats["entry_statuses"] = dict(book_stats["entry_statuses"])
            books.append(book_stats)
            db.commit()
    finally:
        if executor:
            executor.shutdown(wait=True, cancel_futures=True)
        for stream in outputs.values():
            stream.close()
    attempted = sum(b["entry_statuses"].get("document", 0) for b in books)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "producer_sha256": code_hash,
        "python_version": sys.version.split()[0],
        "packages": {
            name: package_version(name) for name in ["beautifulsoup4", "pydantic"]
        },
        "platform_version": version,
        "configuration_compatibility": "not inferred from platform version",
        "mode": "sample" if sample else "full",
        "workers": workers,
        "books": books,
        "entries": entries,
        "pages": pages,
        "topics": topics,
        "fragments": chunks,
        "topic_kinds": dict(kinds),
        "visible_text_characters": text_chars,
        "embedding_input_characters": input_chars,
        "errors": errors,
        "page_errors": len(errors),
        "documents_attempted": attempted,
        "checks": {
            "all_documents_accounted": pages + len(errors) == attempted,
            "all_document_parses_succeeded": not errors,
            "all_entries_crc_checked": all(
                b["entries"] == b["crc_verified"] for b in books
            ),
            "fragment_coverage": True,
            "source_books_unchanged": True,
            "producer_unchanged": code_hash
            == digest(
                json_text(
                    [
                        (p.relative_to(code_root).as_posix(), file_hash(p))
                        for p in code_paths
                    ]
                ).encode()
            ),
        },
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "embedding_api_calls": 0,
        "limitations": [
            "Fragments are bounded by characters; provider token limits must be checked before API use",
            "Structured fields may be missing; original page text and HTML remain available",
            "Compatibility notes are not an executable compatibility validator",
            "No runtime 1C query execution or verification",
        ],
    }
    summary["success"] = all(summary["checks"].values())
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    db.close()
    return summary


def find(directory, query, owner=None, limit=20):
    db = sqlite3.connect(
        (Path(directory).resolve() / "corpus.sqlite").resolve().as_uri() + "?mode=ro",
        uri=True,
    )
    q = query.casefold()
    condition = " WHERE (name_norm=? OR name_en_norm=? OR path_norm=?)"
    args = [q, q, q]
    if owner:
        condition += " AND owner_norm=?"
        args.append(owner.casefold())
    total = db.execute("SELECT count(*) FROM topics" + condition, args).fetchone()[0]
    rows = db.execute(
        "SELECT record_json FROM topics" + condition + " ORDER BY kind,id LIMIT ?",
        (*args, limit),
    ).fetchall()
    db.close()
    return {
        "total_candidates": total,
        "returned": len(rows),
        "truncated": total > len(rows),
        "candidates": [json.loads(row[0]) for row in rows],
    }


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["build", "find"])
    p.add_argument("--source", type=Path, default=settings.platform_directory())
    p.add_argument("--version", default="8.3.27.2342")
    p.add_argument("--output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--sample", action="store_true")
    p.add_argument("--corpus", type=Path)
    p.add_argument("--query")
    p.add_argument("--owner")
    args = p.parse_args()
    if args.command == "find":
        if not args.corpus or not args.query:
            p.error("find requires --corpus and --query")
        print(json_text(find(args.corpus, args.query, args.owner)))
        return
    if args.workers < 1:
        p.error("workers must be positive")
    output = args.output or settings.workspace() / "data" / (
        "platform-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    try:
        summary = build(args.source, output, args.version, args.workers, args.sample)
    except Exception as exc:
        if output.exists():
            (output / "failure.json").write_text(
                json_text({"success": False, "error_type": type(exc).__name__}) + "\n",
                encoding="utf-8",
            )
        p.exit(
            1,
            f"Corpus build failed: {type(exc).__name__}; see private output for diagnostics.\n",
        )
    print(
        json_text(
            {
                "output": str(output.resolve()),
                "success": summary["success"],
                "pages": summary["pages"],
                "topics": summary["topics"],
                "fragments": summary["fragments"],
                "elapsed_seconds": summary["elapsed_seconds"],
            }
        )
    )
    raise SystemExit(0 if summary["success"] else 1)


if __name__ == "__main__":
    main()


def empty_reference(output):
    """An explicit empty corpus when the licensed platform books are unavailable."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    db = sqlite3.connect(output / "corpus.sqlite", uri=True)
    db.executescript(
        "CREATE TABLE pages(id TEXT PRIMARY KEY,book TEXT,entry TEXT,title TEXT,full_text TEXT,html_sha TEXT,links_json TEXT); CREATE TABLE topics(id TEXT PRIMARY KEY,page_id TEXT,kind TEXT,title TEXT,name_norm TEXT,name_en_norm TEXT,owner_norm TEXT,path_norm TEXT,record_json TEXT); CREATE TABLE fragments(id TEXT PRIMARY KEY,page_id TEXT,start INTEGER,end INTEGER,embedding_input TEXT,record_json TEXT);"
    )
    db.close()
    result = {
        "success": True,
        "pages": 0,
        "fragments": 0,
        "books": [],
        "limitations": ["Platform reference is not installed"],
    }
    for filename in ("summary.json", "validation.json"):
        (output / filename).write_text(json.dumps(result) + "\n", encoding="utf-8")
    return result
