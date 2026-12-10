"""Shared serialization and metadata names used by retrieval."""

import hashlib
import json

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


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_text(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
