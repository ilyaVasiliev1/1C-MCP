"""Static call matching adapted from metacode's CallsitesResolver.

Uses module/owner scope, export status, arity and directives. Unlike upstream,
never chooses the first candidate or falls back to an incompatible signature.
"""

from collections import defaultdict


def execution_context(directives):
    result = set()
    for directive in directives:
        d = directive.casefold()
        if "наклиенте" in d or "atclient" in d:
            result.add("client")
        elif "насервере" in d or "atserver" in d:
            result.add("server")
        elif "навнешнемсоединении" in d or "atexternalconnection" in d:
            result.add("external")
    return result


class CallResolver:
    def __init__(self):
        self.routines = {}
        self.local = defaultdict(list)
        self.common = defaultdict(list)
        self.manager = defaultdict(list)
        self.global_ = defaultdict(list)
        self.owner_methods = defaultdict(list)

    def add(
        self,
        rid,
        module,
        owner,
        namespace,
        name,
        props,
        module_type,
        module_global=False,
        inherits_base=False,
    ):
        parameters = props["parameters"]
        entry = {
            "id": rid,
            "module": module,
            "owner": owner.casefold(),
            "namespace": namespace,
            "name": name.casefold(),
            "min": sum(not p.get("default_present", False) for p in parameters),
            "max": len(parameters),
            "directives": props.get("directives", []),
            "locals": set(props.get("local_names", [])),
            "module_type": module_type,
            "inherits_base": inherits_base,
        }
        self.routines[rid] = entry
        self.local[(namespace, module, name.casefold())].append(entry)
        self.owner_methods[
            (namespace, owner.casefold(), module_type, name.casefold())
        ].append(entry)
        if props.get("export"):
            if module_type == "CommonModule":
                self.common[
                    (namespace, owner.split(".")[-1].casefold(), name.casefold())
                ].append(entry)
                if module_global:
                    self.global_[(namespace, name.casefold())].append(entry)
            elif module_type in {"ManagerModule", "ValueManagerModule"}:
                self.manager[(namespace, owner.casefold(), name.casefold())].append(
                    entry
                )

    @staticmethod
    def choose(candidates, args_count, directives):
        caller_context = execution_context(directives)
        filtered = []
        for candidate in candidates:
            if (
                args_count is not None
                and not candidate["min"] <= args_count <= candidate["max"]
            ):
                continue
            target_context = execution_context(candidate["directives"])
            if (
                caller_context
                and target_context
                and not caller_context.intersection(target_context)
            ):
                # Explicit server form methods can be invoked from a client form.
                server_method = any(
                    "насервере" in d.casefold() or "atserver" in d.casefold()
                    for d in candidate["directives"]
                )
                if not ("client" in caller_context and server_method):
                    continue
            filtered.append(candidate)
        if len(filtered) == 1:
            return filtered[0]["id"], "resolved_static"
        return None, "ambiguous" if filtered else "no_compatible_definition"

    def resolve(self, caller_id, target, args_count, normalize):
        caller = self.routines.get(caller_id)
        if caller is None:
            return None, "module_level_or_unknown_caller"
        parts = target.split(".")
        ns, name = caller["namespace"], parts[-1].casefold()
        if len(parts) > 1 and parts[0].casefold() in caller["locals"]:
            return None, "shadowed_receiver"
        if len(parts) == 1 or (
            len(parts) == 2 and parts[0].casefold() in {"этотобъект", "thisobject"}
        ):
            candidates = self.local.get((ns, caller["module"], name), [])
            if not candidates and caller["inherits_base"]:
                candidates = self.owner_methods.get(
                    ("base", caller["owner"], caller["module_type"], name), []
                )
            if not candidates and len(parts) == 1:
                candidates = self.global_.get((ns, name), [])
                if not candidates and ns != "base":
                    candidates = self.global_.get(("base", name), [])
        elif len(parts) == 2:
            candidates = self.common.get((ns, parts[0].casefold(), name), [])
            if not candidates and ns != "base":
                candidates = self.common.get(("base", parts[0].casefold(), name), [])
        elif len(parts) == 3:
            owner = normalize(".".join(parts[:-1])).casefold()
            candidates = self.manager.get((ns, owner, name), [])
            if not candidates and ns != "base":
                candidates = self.manager.get(("base", owner, name), [])
        else:
            return None, "dynamic_or_unsupported_receiver"
        return self.choose(candidates, args_count, caller["directives"])

    def resolve_intercept(self, caller_id, target):
        """Link a hook declaration to its base definition, not an execution order."""
        caller = self.routines.get(caller_id)
        if (
            caller is None
            or caller["namespace"] == "base"
            or not caller["inherits_base"]
        ):
            return None, "no_adopted_base_module"
        candidates = self.owner_methods.get(
            ("base", caller["owner"], caller["module_type"], target.casefold()), []
        )
        return self.choose(candidates, None, caller["directives"])
