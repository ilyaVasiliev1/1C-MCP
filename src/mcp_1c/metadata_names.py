"""Normalize Russian and English metadata names for source lookup."""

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
    "ОбщийМодуль": "CommonModule",
    "ОбщаяФорма": "CommonForm",
    "ОбщаяКоманда": "CommonCommand",
    "ОбщийМакет": "CommonTemplate",
    "Подсистема": "Subsystem",
    "Роль": "Role",
    "HTTPСервис": "HTTPService",
    "WebСервис": "WebService",
    "ПараметрСеанса": "SessionParameter",
    "РегламентноеЗадание": "ScheduledJob",
    "ПодпискаНаСобытие": "EventSubscription",
}
ROOTS.update({k.casefold(): v for k, v in RU_SINGULAR.items()})


def normalize_name(name):
    name = name.removeprefix("cfg:")
    parts = name.split(".")
    if len(parts) > 2 and parts[0] == "Configuration":
        parts = parts[1:]
    root = parts[0]
    base = re.sub(
        r"(?:Ref|Object|Manager|Selection|List|RecordSet|Record)$",
        "",
        root,
        flags=re.IGNORECASE,
    )
    if base.casefold() in ROOTS:
        root = base
    parts[0] = ROOTS.get(root.casefold(), root)
    return ".".join(parts)
