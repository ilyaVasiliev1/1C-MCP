"""Graph vocabulary compatible with metacode, extended with report semantics."""

import re

from .common import FOLDERS
from .vendor.folder_map import FOLDER_TO_RU_CATEGORY


ROOTS = {v.casefold(): v for v in FOLDERS.values()}
for folder, kind in FOLDERS.items():
    ROOTS[folder.casefold()] = kind
    if folder in FOLDER_TO_RU_CATEGORY:
        ROOTS[FOLDER_TO_RU_CATEGORY[folder].casefold()] = kind
RU_SINGULAR = {
    "Справочник": "Catalog",
    "Документ": "Document",
    "РегистрНакопления": "AccumulationRegister",
    "РегистрСведений": "InformationRegister",
    "РегистрБухгалтерии": "AccountingRegister",
    "РегистрРасчета": "CalculationRegister",
    "Перечисление": "Enum",
    "Отчет": "Report",
    "Обработка": "DataProcessor",
    "ПланСчетов": "ChartOfAccounts",
    "ПланОбмена": "ExchangePlan",
    "ПланВидовХарактеристик": "ChartOfCharacteristicTypes",
    "ПланВидовРасчета": "ChartOfCalculationTypes",
    "БизнесПроцесс": "BusinessProcess",
    "Задача": "Task",
    "Константа": "Constant",
}
ROOTS.update({k.casefold(): v for k, v in RU_SINGULAR.items()})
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
    root = re.sub(r"(?:Ref|Object|Manager|Selection|List|RecordSet|Record)$", "", root)
    parts[0] = ROOTS.get(root.casefold(), root)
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
