from __future__ import annotations

import re
from html.parser import HTMLParser

from .common import (
    Facts,
    MD_NS,
    SKD_NS,
    XSI,
    FOLDERS,
    child,
    decode,
    local,
    qname,
    query_references,
    value,
    xml_paths,
)


DECORATIVE = {
    "Picture",
    "ExtendedTooltip",
    "ToolTip",
    "Font",
    "Color",
    "BackColor",
    "TextColor",
    "Width",
    "Height",
    "Left",
    "Top",
    "HorizontalAlign",
    "VerticalAlign",
    "Appearance",
    "appearance",
    "UseStandardCommands",
    "IncludeHelpInContents",
    "StandardAttributes",
    "StandardTabularSections",
    "CommandInterface",
}
METADATA_REFERENCE = re.compile(
    r"^(?:cfg:)?(?:"
    + "|".join(sorted(set(FOLDERS.values())))
    + r")(?:Ref|Object|Manager|Selection|List|Record|RecordSet)?\.[^\s]+$"
)


def semantic_tree(e):
    result = {"tag": e.tag}
    if e.attrib:
        result["attributes"] = dict(e.attrib)
    if e.text and e.text.strip():
        result["text"] = e.text.strip()
    children = [semantic_tree(c) for c in e if local(c.tag) not in DECORATIVE]
    if children:
        result["children"] = children
    return result


def properties(element):
    return {
        local(c.tag): semantic_tree(c) if len(c) or c.attrib else (c.text or "").strip()
        for c in element
        if local(c.tag) not in DECORATIVE
    }


def metadata(root, f: Facts):
    paths = xml_paths(root)
    descriptor = next((c for c in root if c.tag.startswith("{" + MD_NS + "}")), None)
    if descriptor is None:
        raise ValueError("Metadata root has no object descriptor")
    owner = qname(f.path)
    object_kinds = set(FOLDERS.values()) | {
        "Configuration",
        "Form",
        "Template",
        "Command",
    }
    if local(descriptor.tag) not in object_kinds:
        raise ValueError("Unknown metadata descriptor kind")

    def visit(element, parent_id=None, parent_name=None):
        kind = local(element.tag)
        props = child(element, "Properties")
        name = value(props, "Name") if props is not None else element.get("name", "")
        full_name = owner if parent_name is None else f"{parent_name}.{kind}.{name}"
        key = "metadata/" + (element.get("uuid") or full_name)
        data = properties(props) if props is not None else {}
        data.update(full_name=full_name, uuid=element.get("uuid"), xml_kind=kind)
        rid = f.record(kind, key, name or full_name, data, xml_path=paths[element])
        if parent_id:
            f.link(parent_id, rid, xml_path=paths[element])
        if props is not None:
            for prop in props:
                pk = local(prop.tag)
                if pk in DECORATIVE and pk not in {
                    "StandardAttributes",
                    "StandardTabularSections",
                }:
                    continue
                if pk in {"StandardAttributes", "StandardTabularSections"}:
                    for standard in prop:
                        sk = local(standard.tag)
                        sn = standard.get("name", sk)
                        sid = f.record(
                            sk,
                            f"{key}/{sk}/{sn}",
                            sn,
                            {
                                "full_name": f"{full_name}.{sk}.{sn}",
                                **properties(standard),
                            },
                            xml_path=paths[standard],
                        )
                        f.link(rid, sid, xml_path=paths[standard])
                    continue
                for leaf in prop.iter():
                    if len(leaf) or not (leaf.text or "").strip():
                        continue
                    text = leaf.text.strip()
                    # References keep their exported spelling; resolution is a later stage.
                    if METADATA_REFERENCE.match(text):
                        f.reference(
                            rid,
                            text,
                            "TYPE_REFERENCE" if pk == "Type" else "METADATA_REFERENCE",
                            xml_path=paths[leaf],
                            property=pk,
                        )
        children = child(element, "ChildObjects")
        if children is not None:
            for c in children:
                if c.get("uuid") or child(c, "Properties") is not None:
                    visit(c, rid, full_name)
                elif (c.text or "").strip():
                    f.reference(
                        rid,
                        f"{full_name}.{local(c.tag)}.{c.text.strip()}",
                        "DECLARED_CHILD",
                        xml_path=paths[c],
                    )
        return rid

    visit(descriptor)
    return f.result()


SKD_KINDS = {
    "dataSource": "DataSource",
    "dataSet": "Dataset",
    "query": "Query",
    "field": "ReportField",
    "calculatedField": "CalculatedField",
    "totalField": "Aggregate",
    "parameter": "ReportParameter",
    "dataSetLink": "DatasetLink",
    "settingsVariant": "SettingsVariant",
}


def skd(root, f: Facts):
    paths = xml_paths(root)
    owner = qname(f.path)
    schema = f.record(
        "DataCompositionSchema",
        f"skd/{f.path}",
        owner,
        {"owner_name": owner},
        xml_path=paths[root],
    )
    f.reference(schema, owner, "SCHEMA_OF", xml_path=paths[root])

    def visit(element, parent):
        tag = local(element.tag)
        ns = element.tag.partition("}")[0].lstrip("{")
        current = parent
        # Only schema-level fields/parameters, not every nested setting named 'field'.
        is_record = (
            ns == SKD_NS and tag in SKD_KINDS and (tag != "dataSource" or len(element))
        )
        if is_record:
            kind = SKD_KINDS[tag]
            name = (
                value(element, "name")
                or value(element, "dataPath")
                or value(element, "field")
                or tag
            )
            payload = {"owner_name": owner, "xsi_type": element.get(XSI, "")}
            if tag == "query":
                payload["text"] = element.text or ""
            else:
                payload.update(properties(element))
                # Structural child records are stored individually, not repeated as giant trees.
                for key in SKD_KINDS:
                    if tag != "settingsVariant" and key != "dataSource":
                        payload.pop(key, None)
            current = f.record(
                kind,
                f"skd/{f.path}{paths[element]}",
                name,
                payload,
                xml_path=paths[element],
            )
            f.link(parent, current, xml_path=paths[element])
            if tag == "query":
                query_references(
                    f, current, element.text or "", xml_path=paths[element]
                )
            expression = child(element, "expression")
            if expression is not None and expression.text:
                # Formula names/AST dependencies are not inferred here. Preserve full expression.
                f.records[-1]["properties"]["expression"] = expression.text
        if tag == "settingsVariant" and ns == SKD_NS:
            # All non-decorative settings retained as a tree on this record.
            return
        for c in element:
            if local(c.tag) not in DECORATIVE:
                visit(c, current)

    for c in root:
        visit(c, schema)
    return f.result()


def form(root, f: Facts):
    paths = xml_paths(root)
    owner = qname(f.path)
    rid = f.record(
        "FormContent",
        f"form/{f.path}",
        owner,
        {"owner_name": owner},
        xml_path=paths[root],
    )
    f.reference(rid, owner, "FORM_OF", xml_path=paths[root])
    # Record data bindings and handler locations; do not create a node for every UI control.
    for e in root.iter():
        tag = local(e.tag)
        if tag in {"Attribute", "Command", "Parameter"} and e.get("name"):
            kind = "Form" + tag
            node = f.record(
                kind,
                f"form/{f.path}{paths[e]}",
                e.get("name"),
                {"owner_name": owner, **properties(e)},
                xml_path=paths[e],
            )
            f.link(rid, node, xml_path=paths[e])
        elif tag in {"Event", "Action"} and (e.text or "").strip():
            f.reference(
                rid,
                e.text.strip(),
                "HANDLER",
                xml_path=paths[e],
                event=e.get("name", ""),
            )
        elif tag == "DataPath" and (e.text or "").strip():
            f.reference(rid, e.text.strip(), "FORM_DATA_BINDING", xml_path=paths[e])
    return f.result()


def auxiliary(root, f):
    rid = f.record(
        local(root.tag),
        f"aux/{f.path}",
        qname(f.path),
        {"owner_name": qname(f.path), "content": semantic_tree(root)},
        xml_path=f"/{local(root.tag)}[1]",
    )
    f.reference(rid, qname(f.path), "AUXILIARY_OF", xml_path=f"/{local(root.tag)}[1]")
    paths = xml_paths(root)
    for e in root.iter():
        if not len(e) and METADATA_REFERENCE.match((e.text or "").strip()):
            f.reference(rid, e.text.strip(), "METADATA_REFERENCE", xml_path=paths[e])
    return f.result()


class HelpText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.skip += 1
        elif tag in {"p", "br", "div", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.skip = max(0, self.skip - 1)

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def parse_help(data, f):
    text, encoding = decode(data)
    parser = HelpText()
    parser.feed(text)
    clean = "\n".join(
        s.strip() for s in "".join(parser.parts).splitlines() if s.strip()
    )
    rid = f.record(
        "Help",
        f"help/{f.path}",
        qname(f.path),
        {"owner_name": qname(f.path), "text": clean, "encoding": encoding},
        line_start=1,
    )
    f.reference(rid, qname(f.path), "HELP_OF", line_start=1)
    return f.result()


def dumpinfo(root, f: Facts):
    f.record(
        "DumpInfo",
        "dumpinfo",
        "ConfigDumpInfo",
        dict(root.attrib),
        xml_path="/ConfigDumpInfo[1]",
    )
    # Dump manifest is an auxiliary index, not a second set of metadata object nodes.
    entries = [
        {
            "name": e.get("name"),
            "id": e.get("id"),
            "config_version": e.get("configVersion"),
        }
        for e in root.iter()
        if local(e.tag) == "Metadata"
    ]
    f.records[0]["properties"]["entries"] = entries
    return f.result()


def predefined(root, f: Facts):
    paths = xml_paths(root)
    owner = qname(f.path)
    container = f.record(
        "PredefinedContent",
        f"predefined/{f.path}",
        owner,
        {"owner_name": owner},
        xml_path=paths[root],
    )
    f.reference(container, owner, "PREDEFINED_OF", xml_path=paths[root])

    def visit(e, parent):
        current = parent
        if local(e.tag).lower() == "item":
            name = value(e, "Name") or value(e, "name") or e.get("id", "item")
            current = f.record(
                "PredefinedValue",
                f"predefined/{f.path}{paths[e]}",
                name,
                {
                    "owner_name": owner,
                    **{
                        local(c.tag): semantic_tree(c)
                        for c in e
                        if local(c.tag).lower() != "childitems"
                    },
                },
                xml_path=paths[e],
            )
            f.link(parent, current, xml_path=paths[e])
        for c in e:
            visit(c, current)

    visit(root, container)
    return f.result()


def parse_xml(root, f: Facts, category: str):
    return {
        "metadata": metadata,
        "skd": skd,
        "form": form,
        "dumpinfo": dumpinfo,
        "predefined": predefined,
        "auxiliary": auxiliary,
    }[category](root, f)
