"""Graph schema and strict names; prepared search indices retain their own normalizer."""

import re

from .common import FOLDERS
from .vendor.folder_map import FOLDER_TO_RU_CATEGORY
from .metadata_names import ROOTS


ROOT_LABELS = set(FOLDERS.values()) - {"Configuration"}
LABELS = {
    "BSLModule": "Module",
    "BSLRoutine": "Routine",
    "BSLModuleText": "ModuleFragment",
    "FormCommand": "Command",
    "TabularSection": "TabularPart",
    "Template": "Layout",
    "CommonTemplate": "MetadataObject",
    "QueryLiteral": "Query",
    "PredefinedValue": "PredefinedItem",
}
CONTAINMENT = {
    "Module": "HAS_MODULE",
    "Routine": "DECLARES",
    "Attribute": "HAS_ATTRIBUTE",
    "FormAttribute": "HAS_ATTRIBUTE",
    "FormParameter": "HAS_PARAMETER",
    "StandardAttribute": "HAS_ATTRIBUTE",
    "Dimension": "HAS_DIMENSION",
    "Resource": "HAS_RESOURCE",
    "TabularPart": "HAS_TABULAR_PART",
    "Form": "HAS_FORM",
    "Command": "HAS_COMMAND",
    "Layout": "HAS_LAYOUT",
    "DataCompositionSchema": "HAS_SCHEMA",
    "Dataset": "HAS_DATASET",
    "Query": "HAS_QUERY",
    "ReportField": "HAS_FIELD",
    "Aggregate": "HAS_FORMULA",
    "CalculatedField": "HAS_FORMULA",
    "ReportParameter": "HAS_PARAMETER",
    "SettingsVariant": "HAS_VARIANT",
}
VIRTUAL_SUFFIXES = [
    "НачальныйОстаток",
    "КонечныйОстаток",
    "Оборот",
    "Остаток",
    "Приход",
    "Расход",
    "OpeningBalance",
    "ClosingBalance",
    "Turnover",
    "Balance",
    "Receipt",
    "Expense",
]


def normalize_name(name):
    name = name.removeprefix("cfg:")
    parts = name.split(".")
    if len(parts) > 2 and parts[0] == "Configuration":
        parts = parts[1:]
    root = parts[0]
    canonical = ROOTS.get(root.casefold())
    if canonical is None and len(parts) > 1:
        # Strip a platform suffix only when the remaining root is a known type.
        candidate = re.sub(
            r"(?:Ref|Object|Manager|Selection|List|RecordSet|Record)$", "", root
        )
        canonical = ROOTS.get(candidate.casefold())
    parts[0] = canonical or root
    return ".".join(parts)


def graph_labels(kind):
    label = LABELS.get(kind, kind)
    labels = ["GraphNode", label]
    if kind in ROOT_LABELS and kind not in {"Form", "Template", "Command"}:
        labels.append("MetadataObject")
    if kind in {"Aggregate", "CalculatedField"}:
        labels.append("Formula")
    return sorted(set(labels))


def qualified_name(project, namespace, canonical):
    parts = canonical.split(".")
    folder = next((f for f, k in FOLDERS.items() if k == parts[0]), "")
    parts[0] = FOLDER_TO_RU_CATEGORY.get(folder, parts[0])
    return "/".join([project, namespace, *parts])
