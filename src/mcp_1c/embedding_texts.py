"""Deterministic embedding documents shared by full and delta processing."""

from collections import defaultdict
import json

from .common import FOLDERS, NON_DATA_KINDS, digest, json_text, qname
from .platform_reference import fragments

RENDERER_VERSION = 1
DOCUMENT_PREFIX = "Represent the document for retrieval: "
CHILD_RELATIONS = (
    "HAS_ATTRIBUTE",
    "HAS_DIMENSION",
    "HAS_RESOURCE",
    "HAS_TABULAR_PART",
    "CONTAINS",
    "HAS_FIELD",
    "HAS_PARAMETER",
    "HAS_DATASET",
)
OWNER_RELATIONS = CHILD_RELATIONS + (
    "DECLARES",
    "HAS_MODULE",
    "HAS_FORM",
    "HAS_LAYOUT",
    "HAS_SCHEMA",
)
METADATA_KINDS = (
    (set(FOLDERS.values()) | {"Form", "Template", "Command", "Configuration"})
    - NON_DATA_KINDS
    - {"Role"}
)
CONTENT_KINDS = {
    "BSLRoutine",
    "BSLModuleText",
    "Query",
    "Aggregate",
    "CalculatedField",
    "Help",
    "PredefinedContent",
}
FIELD_KINDS = {
    "Attribute",
    "StandardAttribute",
    "FormAttribute",
    "FormParameter",
    "Dimension",
    "Resource",
    "TabularSection",
    "StandardTabularSection",
    "EnumValue",
    "ReportField",
    "ReportParameter",
    "Dataset",
    "PredefinedValue",
}
FIELD_CONTAINERS = {"TabularSection", "StandardTabularSection", "Dataset"}


def leaf_values(value, prefix=""):
    if isinstance(value, str):
        return [value] if value else []
    if not isinstance(value, dict):
        return []
    tag = value.get("tag", "").rsplit("}", 1)[-1]
    text = value.get("text", "")
    result = [f"{tag}: {text}" if tag != "Type" else text] if text else []
    return result + [
        item for child in value.get("children", []) for item in leaf_values(child, tag)
    ]


def caption(properties):
    value = properties.get("Synonym", "")
    if isinstance(value, str):
        return value

    def content(node):
        if not isinstance(node, dict):
            return []
        result = (
            [node["text"]]
            if node.get("tag", "").endswith("}content") and node.get("text")
            else []
        )
        return result + [
            item for child in node.get("children", []) for item in content(child)
        ]

    return "; ".join(content(value))


def field_line(kind, name, props):
    parts = [f"{kind}: {name}"]
    label = caption(props)
    if label and label != name:
        parts.append(label)
    types = leaf_values(props.get("Type", ""))
    if types:
        parts.append("Тип: " + ", ".join(types))
    for key in ["Comment", "expression", "Expression", "DataPath", "MainTable"]:
        value = props.get(key)
        if isinstance(value, str) and value:
            parts.append(f"{key}: {value}")
    return "; ".join(parts)


def metadata_text(kind, name, props, nid, children):
    lines = [f"{kind}: {props.get('full_name', name)}"]
    label = caption(props)
    if label:
        lines.append("Название: " + label)
    for key in [
        "Comment",
        "Type",
        "RegisterType",
        "Periodicity",
        "WriteMode",
        "Global",
        "Server",
        "ClientManagedApplication",
        "ClientOrdinaryApplication",
    ]:
        if key in props:
            values = leaf_values(props[key])
            if values:
                lines.append(key + ": " + ", ".join(values))

    def fields(parent, indent, ancestors):
        if parent in ancestors:
            raise ValueError("Cyclic field containment")
        for cid, kind, name, props in children.get(parent, []):
            lines.append("  " * indent + field_line(kind, name, props))
            if kind in FIELD_CONTAINERS:
                fields(cid, indent + 1, ancestors | {parent})

    fields(nid, 0, set())
    return "\n".join(lines)


class TextBuilder:
    def __init__(self, graph, full=False):
        self.graph = graph
        self.children = {}
        self.parents = {}
        if full:
            self.children = defaultdict(list)
            self.parents = defaultdict(set)
            relations = ",".join("?" for _ in OWNER_RELATIONS)
            for parent, nid in graph.execute(
                f"SELECT DISTINCT source,target FROM edges WHERE kind IN ({relations})",
                OWNER_RELATIONS,
            ):
                self.parents[nid].add(parent)
            child_relations = ",".join("?" for _ in CHILD_RELATIONS)
            kinds = ",".join("?" for _ in FIELD_KINDS)
            for parent, nid, kind, name, props in graph.execute(
                f"SELECT DISTINCT e.source,n.id,n.kind,n.name,n.props FROM edges e JOIN nodes n ON n.id=e.target WHERE e.kind IN ({child_relations}) AND n.kind IN ({kinds}) ORDER BY n.logical_id,e.source",
                (*CHILD_RELATIONS, *sorted(FIELD_KINDS)),
            ):
                self.children[parent].append((nid, kind, name, json.loads(props)))
        self.full = full

    def child_rows(self, nid):
        if nid not in self.children and not self.full:
            self.children[nid] = [
                (i, k, n, json.loads(p))
                for i, k, n, p in self.graph.execute(
                    "SELECT DISTINCT n.id,n.kind,n.name,n.props FROM edges e JOIN nodes n ON n.id=e.target WHERE e.source=? AND e.kind IN ("
                    + ",".join("?" for _ in CHILD_RELATIONS)
                    + ") ORDER BY n.logical_id",
                    (nid, *CHILD_RELATIONS),
                )
                if k in FIELD_KINDS
            ]
        return self.children.get(nid, [])

    def owner_ids(self, nid):
        if nid not in self.parents and not self.full:
            self.parents[nid] = {
                r[0]
                for r in self.graph.execute(
                    "SELECT source FROM edges WHERE target=? AND kind IN ("
                    + ",".join("?" for _ in OWNER_RELATIONS)
                    + ")",
                    (nid, *OWNER_RELATIONS),
                )
            }
        return self.parents.get(nid, set())

    def render(self, row):
        (
            nid,
            logical,
            kind,
            _,
            name,
            _,
            canonical,
            ns,
            raw,
            body,
            path,
            sha,
            left,
            right,
            xpath,
        ) = row
        if kind not in METADATA_KINDS | CONTENT_KINDS | {"DataCompositionSchema"}:
            return None
        props = json.loads(raw)
        owner = props.get("owner_name") or props.get("full_name") or qname(path)
        children = {nid: self.child_rows(nid)}
        dependencies = {nid}
        frontier = [nid]
        visited = set()
        while frontier:
            parent = frontier.pop()
            if parent in visited:
                continue
            visited.add(parent)
            for cid, ck, _, _ in children[parent]:
                dependencies.add(cid)
                if ck in FIELD_CONTAINERS:
                    children[cid] = self.child_rows(cid)
                    frontier.append(cid)
        # The module and owning object are the bounded context, not all callers.
        for parent in self.owner_ids(nid):
            dependencies.add(parent)
            dependencies.update(self.owner_ids(parent))
        if kind == "BSLRoutine":
            description = "\n".join(
                f"{k}: {v}"
                for k, v in sorted(props.get("documentation", {}).items())
                if v
            )
            text = (description + "\n\n" if description else "") + body
        elif kind in {"BSLModuleText", "Query", "Help"}:
            text = body
        elif kind in {"Aggregate", "CalculatedField"}:
            text = f"Формула: {name}\n" + str(props.get("expression", ""))
        else:
            text = metadata_text(kind, name, props, nid, children)
        if not text.strip():
            return None
        header = f"Конфигурация 1С. Объект: {owner}. Вид: {kind}. Элемент: {name}."
        if ns != "base":
            header += f" Расширение: {ns}."
        evidence = dict(
            node_id=nid,
            logical_id=logical,
            namespace=ns,
            source_path=path,
            source_sha256=sha,
            line_start=left,
            line_end=right,
            xml_path=xpath,
        )
        return dict(
            id="configuration/" + digest(logical.encode()),
            source_node_id=nid,
            kind=kind,
            name=name,
            text=text,
            header=header,
            source_json=json_text(evidence),
            dependencies=dependencies,
        )


def split_document(text, header, limit=4000, overlap=300):
    # A byte bound avoids downloading a tokenizer. It is deliberately conservative.
    # input_type=document adds its prefix at Voyage; never add it to the payload twice.
    if 2 * len((DOCUMENT_PREFIX + header + "\n\n").encode()) + 128 >= 32000:
        raise ValueError("Embedding header exceeds model context")
    while True:
        parts = list(fragments(text, limit=limit, overlap=min(overlap, limit // 4)))
        if all(token_bound(header + "\n\n" + value) <= 32000 for _, _, value in parts):
            break
        limit //= 2
        if limit < 32:
            raise ValueError("Cannot split document within model context")
    covered = 0
    for left, right, value in parts:
        if left > covered or value != text[left:right]:
            raise ValueError("Fragment coverage failed")
        covered = max(covered, right)
        yield left, right, header + "\n\n" + value
    if covered != len(text):
        raise ValueError("Source body was truncated")


def token_bound(text):
    return 2 * len((DOCUMENT_PREFIX + text).encode("utf-8")) + 128
