import unittest
import xml.etree.ElementTree as ET


class HTTPServiceRoleTests(unittest.TestCase):
    def test_http_methods_and_only_scoped_technical_data_permissions(self):
        from onec_mcp.settings import assets

        root = assets() / "extension/source"
        md = {"m": "http://v8.1c.ru/8.3/MDClasses"}
        role = {"r": "http://v8.1c.ru/8.2/roles"}
        config = ET.parse(root / "Configuration.xml")
        role_name = "AgRead_ИспользованиеСервиса"
        self.assertIn(
            role_name, [r.text for r in config.findall(".//m:ChildObjects/m:Role", md)]
        )
        service = ET.parse(root / "HTTPServices/AgRead_HTTP.xml").find(
            "m:HTTPService", md
        )
        service_name = service.find("m:Properties/m:Name", md).text
        methods = set()
        for template in service.findall("m:ChildObjects/m:URLTemplate", md):
            template_name = template.find("m:Properties/m:Name", md).text
            for method in template.findall("m:ChildObjects/m:Method", md):
                name = method.find("m:Properties/m:Name", md).text
                methods.add(
                    f"HTTPService.{service_name}.URLTemplate.{template_name}.Method.{name}"
                )
        permissions = ET.parse(root / f"Roles/{role_name}/Ext/Rights.xml")
        grants = {}
        for obj in permissions.findall("r:object", role):
            grants[obj.find("r:name", role).text] = [
                (r.find("r:name", role).text, r.find("r:value", role).text)
                for r in obj.findall("r:right", role)
            ]
        technical = {
            "InformationRegister.AgRead_Операции",
            "SessionParameter.AgRead_Пользователь",
        }
        self.assertEqual(set(grants), methods | technical)
        self.assertTrue(all(grants[name] == [("Use", "true")] for name in methods))
        self.assertEqual(
            grants["InformationRegister.AgRead_Операции"],
            [("Read", "true"), ("Insert", "true"), ("Update", "true")],
        )
        obj = next(
            o
            for o in permissions.findall("r:object", role)
            if o.find("r:name", role).text == "InformationRegister.AgRead_Операции"
        )
        self.assertEqual(
            [
                r.find("r:restrictionByCondition/r:condition", role).text
                for r in obj.findall("r:right", role)
            ],
            ["ГДЕ Пользователь = &AgRead_Пользователь"] * 3,
        )
        self.assertEqual(permissions.find("r:setForNewObjects", role).text, "false")
