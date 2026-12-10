import unittest

from onec_mcp.configuration_corpus import (
    METADATA_KINDS,
    CONTENT_KINDS,
    caption,
    field_line,
    metadata_text,
)


class ConfigurationInputTests(unittest.TestCase):
    def test_field_type_and_synonym_preserved(self):
        p = {
            "Synonym": {
                "tag": "Synonym",
                "children": [{"tag": "{urn:1c}content", "text": "Сумма продажи"}],
            },
            "Type": {
                "tag": "Type",
                "children": [
                    {"tag": "{urn:1c}Type", "text": "xs:decimal"},
                    {
                        "tag": "NumberQualifiers",
                        "children": [
                            {"tag": "Digits", "text": "15"},
                            {"tag": "FractionDigits", "text": "2"},
                        ],
                    },
                ],
            },
        }
        text = field_line("Resource", "Сумма", p)
        self.assertIn("Сумма продажи", text)
        self.assertIn("xs:decimal", text)
        self.assertIn("Digits: 15", text)
        self.assertIn("FractionDigits: 2", text)

    def test_tabular_fields_are_in_parent_card(self):
        children = {
            "document": [("table", "TabularSection", "Товары", {})],
            "table": [
                (
                    "field",
                    "Attribute",
                    "Номенклатура",
                    {
                        "Type": {
                            "tag": "Type",
                            "children": [
                                {"tag": "Type", "text": "cfg:CatalogRef.Номенклатура"}
                            ],
                        }
                    },
                )
            ],
        }
        text = metadata_text(
            "Document",
            "Накладная",
            {"full_name": "Document.Накладная"},
            "document",
            children,
        )
        self.assertIn("TabularSection: Товары", text)
        self.assertIn("cfg:CatalogRef.Номенклатура", text)

    def test_scope_does_not_embed_fields_or_provenance_separately(self):
        self.assertNotIn("SourceFile", METADATA_KINDS | CONTENT_KINDS)
        self.assertNotIn("Role", METADATA_KINDS | CONTENT_KINDS)
        self.assertNotIn("Resource", METADATA_KINDS | CONTENT_KINDS)
        self.assertNotIn("QueryLiteral", METADATA_KINDS | CONTENT_KINDS)
        self.assertIn("BSLRoutine", CONTENT_KINDS)
        self.assertEqual(caption({"Synonym": "Название"}), "Название")


if __name__ == "__main__":
    unittest.main()
