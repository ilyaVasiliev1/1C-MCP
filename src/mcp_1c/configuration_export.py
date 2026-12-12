"""Configure a native 1C source and request deltas against a manual baseline."""

import configparser
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import signal
import tempfile
import time
from urllib.parse import urlparse
import uuid
from xml.etree import ElementTree as ET

import psutil

from . import settings
from .common import digest, file_lock, write_json_atomic, local
from .configuration_processing import configuration_identity


NATIVE_PROCESSES = {"ibsrv", "1cv8", "1cv8c"}
OUTPUT_LIMIT = 32 * 1024 * 1024


def decode(data):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    return data.decode("utf-8-sig")


def connection_fields(text):
    """Only connection locations are returned. Do not retain arbitrary credentials."""
    fields = {}
    for match in re.finditer(r'(\w+)\s*=\s*(?:"((?:""|[^"])*)"|([^;]*))\s*;?', text):
        if match[1].casefold() in {"file", "srvr", "ref", "ws"}:
            fields[match[1].casefold()] = (
                match[2] if match[2] is not None else match[3]
            ).replace('""', '"')
    return fields


def registry_paths():
    home = Path.home()
    paths = [home / ".1C/1cestart/ibases.v8i", home / ".1C/1CEStart/ibases.v8i"]
    if os.name == "nt":
        paths.insert(
            0, Path(os.environ.get("APPDATA", home)) / "1C/1CEStart/ibases.v8i"
        )
    return list(dict.fromkeys(p.resolve() for p in paths if p.is_file()))


def running_bases():
    result = []
    for p in psutil.process_iter():
        try:
            if p.name().casefold().removesuffix(".exe") != "ibsrv":
                continue
            paths = {
                Path(f.path).resolve().parent
                for f in p.open_files()
                if Path(f.path).name.casefold() == "1cv8.1cd"
            }
            if len(paths) == 1:
                result.append(
                    {
                        "path": str(paths.pop()),
                        "pid": p.pid,
                        "created": p.create_time(),
                        "exe": p.exe(),
                    }
                )
        except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
    return result


def discover_platforms():
    roots = [Path("/opt/1cv8"), Path("/Applications/1cv8.localized")]
    if os.name == "nt":
        roots += [
            Path(os.environ.get(k, "C:/Program Files")) / "1cv8"
            for k in ("ProgramFiles", "ProgramFiles(x86)")
        ]
    found = set()
    candidate = shutil.which("ibcmd")
    if candidate:
        found.add(Path(candidate).resolve())
    for root in roots:
        if not root.is_dir():
            continue
        for base, dirs, files in os.walk(root, followlinks=False):
            if len(Path(base).relative_to(root).parts) >= 5:
                dirs[:] = []
            for name in ("ibcmd", "ibcmd.exe"):
                if name in files:
                    found.add((Path(base) / name).resolve())
    rows = []
    for p in sorted(found):
        version = re.search(r"(?<!\d)(\d+\.\d+\.\d+\.\d+)(?!\d)", str(p))
        rows.append({"binary": str(p), "version": version[1] if version else None})
    return rows


def discover_bases(scan=(), lists=None):
    bases = {}
    warnings = []

    def add(kind, location, name, **extra):
        key = digest((kind + "\0" + location).encode())[:16]
        row = bases.setdefault(
            key,
            {
                "id": key,
                "kind": kind,
                "location": location,
                "names": [],
                "export_supported": kind == "file",
            },
        )
        if name not in row["names"]:
            row["names"].append(name)
        row.update(extra)

    for registry in registry_paths() if lists is None else map(Path, lists):
        try:
            parser = configparser.ConfigParser(interpolation=None, strict=False)
            parser.read_string(decode(registry.read_bytes()))
            for name in parser.sections():
                f = connection_fields(parser[name].get("Connect", ""))
                if "file" in f:
                    p = Path(os.path.expandvars(f["file"])).expanduser().resolve()
                    add("file", str(p), name, exists=(p / "1Cv8.1CD").is_file())
                elif "srvr" in f and "ref" in f:
                    add("client_server", f["srvr"] + "/" + f["ref"], name)
                elif "ws" in f:
                    u = urlparse(f["ws"])
                    # No URL passwords, query strings or fragments in discovery output.
                    add(
                        "web",
                        f"{u.scheme}://{u.hostname or ''}"
                        + (f":{u.port}" if u.port else "")
                        + u.path,
                        name,
                    )
        except (OSError, ValueError, configparser.Error):
            warnings.append({"registry": str(registry), "error": "unreadable_registry"})
    for server in running_bases():
        add(
            "file",
            server["path"],
            Path(server["path"]).name,
            exists=True,
            server_pid=server["pid"],
        )
    for directory in scan:
        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            raise ValueError("Scan directory does not exist")
        for base, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [
                d
                for d in dirs
                if not d.startswith(".") and d not in {"node_modules", "__pycache__"}
            ]
            if len(Path(base).relative_to(root).parts) >= 8:
                dirs[:] = []
            if "1Cv8.1CD" in files:
                p = Path(base).resolve()
                add("file", str(p), p.name, exists=True)
                dirs[:] = []
    return {
        "bases": sorted(bases.values(), key=lambda r: (r["kind"], r["location"])),
        "platforms": discover_platforms(),
        "warnings": warnings,
    }


def select_base(path, username, password, binary=None, profile=None):
    path = Path(path).expanduser().resolve()
    if not (path / "1Cv8.1CD").is_file():
        raise ValueError("Select a file database directory containing 1Cv8.1CD")
    servers = [s for s in running_bases() if s["path"] == str(path)]
    if binary is None:
        if len(servers) == 1:
            binary = Path(servers[0]["exe"]).parent / (
                "ibcmd.exe" if os.name == "nt" else "ibcmd"
            )
        else:
            platforms = discover_platforms()
            if len(platforms) != 1:
                raise ValueError(
                    "Choose --platform explicitly from list-bases; no automatic version upgrade"
                )
            binary = platforms[0]["binary"]
    binary = Path(binary).expanduser().resolve()
    if not binary.is_file() or binary.name.casefold() not in {"ibcmd", "ibcmd.exe"}:
        raise ValueError("Select the installed ibcmd executable")
    chosen = Path(profile or settings.connection_file())
    values = json.loads(json.dumps(settings.load(chosen))) if chosen.exists() else {}
    values["export"] = {
        **values.get("export", {}),
        "database_path": str(path),
        "binary": str(binary),
        "username": username,
        "password": password,
    }
    values["export"].pop("scope", None)
    values["export"].setdefault("threads", 4)
    values["export"].setdefault("timeout_seconds", 300)
    settings.save_values(chosen, values)
    settings.load(chosen)
    return {
        "saved": str(chosen.resolve()),
        "database_path": str(path),
        "binary": str(binary),
    }


def extensions(text):
    result = []
    for block in re.split(r"\n\s*\n", text.strip()):
        fields = {}
        for line in block.splitlines():
            m = re.fullmatch(r"([a-z-]+)\s*:\s*(.*)", line.strip())
            if m:
                fields[m[1]] = json.loads(m[2]) if m[2].startswith('"') else m[2]
        if fields.get("name"):
            if fields.get("active") not in {"yes", "no"}:
                raise ValueError("Unknown extension activation state")
            result.append(fields)
    if not result:
        remaining = [
            line
            for line in text.splitlines()
            if line.strip()
            and not re.match(
                r"^(Для выполнения операции требуется аутентификация|Пароль для |Authentication |Password for )",
                line,
            )
        ]
        if remaining:
            raise ValueError(
                "Unrecognized extension inventory; refusing to omit extensions"
            )
    return sorted(result, key=lambda r: r["name"])


def manifest_identity(path):
    data = Path(path).read_bytes()
    if b"<!DOCTYPE" in data.replace(b"\x00", b"").upper():
        raise ValueError("DTD in ConfigDumpInfo is unsupported")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError("Malformed ConfigDumpInfo.xml") from exc
    if local(root.tag) != "ConfigDumpInfo" or root.get("format") != "Hierarchical":
        raise ValueError("A hierarchical ConfigDumpInfo.xml is required")
    identity = None
    for entry in root.iter():
        name = entry.get("name", "")
        if (
            name.startswith("Configuration.")
            and name.count(".") == 1
            and entry.get("id")
        ):
            try:
                identity = {
                    "uuid": str(uuid.UUID(entry.get("id"))),
                    "Name": name.partition(".")[2],
                }
            except ValueError:
                continue
            break
    return {
        "sha256": digest(data),
        "version": root.get("version"),
        "configuration": identity,
    }


class Exporter:
    def __init__(self):
        settings._private_config()
        self.database = (
            Path(settings.get("export.database_path", "")).expanduser().resolve()
        )
        self.binary = Path(settings.get("export.binary", "")).expanduser().resolve()
        if (
            not (self.database / "1Cv8.1CD").is_file()
            or not self.binary.is_file()
            or self.binary.name.casefold() not in {"ibcmd", "ibcmd.exe"}
        ):
            raise ValueError("Select a base and platform first with select-base")
        self.username = settings.get("export.username")
        self.password = settings.get("export.password")
        self.timeout = settings.get("export.timeout_seconds", 300)
        self.threads = settings.get("export.threads", 4)
        if (
            not isinstance(self.username, str)
            or not isinstance(self.password, str)
            or "\n" in self.password
            or "\r" in self.password
        ):
            raise ValueError("Fill export.username/password in private settings.toml")
        if (
            type(self.timeout) is not int
            or self.timeout < 1
            or type(self.threads) is not int
            or self.threads < 1
        ):
            raise ValueError("Invalid export timeout_seconds or threads")
        self.root = settings.data_dir()
        if self.root.is_relative_to(self.database):
            raise ValueError(
                "data_dir must not be inside the information base directory"
            )
        self.work = self.root / "runtime/configuration-export-work"
        self.server = None
        servers = [s for s in running_bases() if s["path"] == str(self.database)]
        if len(servers) > 1:
            raise ValueError("Multiple servers use the selected database")
        if servers:
            self.server = servers[0]
            if Path(self.server["exe"]).resolve().parent != self.binary.parent:
                raise ValueError(
                    "ibcmd version must match the running standalone server"
                )
        else:
            for p in psutil.process_iter():
                try:
                    if p.name().casefold().removesuffix(
                        ".exe"
                    ) in NATIVE_PROCESSES and any(
                        Path(f.path).resolve() == self.database / "1Cv8.1CD"
                        for f in p.open_files()
                    ):
                        raise ValueError(
                            "Database is open in a client without a matching standalone server; close it normally before export"
                        )
                except (
                    psutil.AccessDenied,
                    psutil.NoSuchProcess,
                    psutil.ZombieProcess,
                ):
                    continue
        self.metrics = []

    def recover_work(self):
        if not self.work.exists():
            return
        lease = self.work / "process.json"
        if lease.exists():
            r = json.loads(lease.read_text())
            try:
                p = psutil.Process(r["pid"])
                if p.create_time() == r["created"]:
                    if (
                        Path(p.exe()).resolve() != self.binary
                        or p.cmdline() != r["argv"]
                    ):
                        raise ValueError(
                            "Pending export process identity cannot be confirmed"
                        )
                    p.terminate()
                    try:
                        p.wait(5)
                    except psutil.TimeoutExpired:
                        p.kill()
                        p.wait(5)
            except psutil.NoSuchProcess:
                pass
        shutil.rmtree(self.work)

    @contextmanager
    def session(self):
        with file_lock(
            self.root / "runtime/configuration-export.lock",
            label="Configuration export",
        ):
            for backup in (self.root / "configuration/delta").glob(".*-previous"):
                target = backup.parent / backup.name[1 : -len("-previous")]
                if backup.exists():
                    report = backup / "export.json"
                    if not report.is_file() or not json.loads(report.read_text()).get(
                        "success"
                    ):
                        raise ValueError(
                            "Unknown prior export backup; refusing to remove it"
                        )
                    if not target.exists():
                        backup.rename(target)
                    elif (target / "export.json").is_file() and json.loads(
                        (target / "export.json").read_text()
                    ).get("success"):
                        shutil.rmtree(backup)
                    else:
                        raise ValueError(
                            "Interrupted export destination cannot be confirmed"
                        )
            self.recover_work()
            self.work.mkdir(mode=0o700)
            self.metrics = []
            try:
                yield
            except BaseException as exc:
                write_json_atomic(
                    self.root / "runtime/configuration-export-last.json",
                    {
                        "success": False,
                        "configuration": "main",
                        "source": str(self.database),
                        "error": str(exc).replace(self.password, "[REDACTED]")
                        if self.password
                        else str(exc),
                        "commands": self.metrics,
                    },
                )
                raise
            finally:
                shutil.rmtree(self.work, ignore_errors=True)

    def call(self, args, timeout=None):
        readonly = tuple(map(str, args[:2])) in {("config", "generation-id")} or list(
            args[:3]
        ) == ["config", "extension", "list"]
        if list(args[:2]) == ["config", "export"]:
            readonly = any(str(v).startswith("--base=") for v in args)
        if not readonly:
            raise ValueError(
                "Only metadata checks and delta export with --base are permitted"
            )
        if self.server:
            try:
                process = psutil.Process(self.server["pid"])
                if (
                    process.create_time() != self.server["created"]
                    or not process.is_running()
                ):
                    raise ValueError("Standalone process changed; repeat discovery")
            except psutil.NoSuchProcess as exc:
                raise ValueError("Standalone server stopped; repeat discovery") from exc
            command = [
                str(self.binary),
                "--pid=" + str(self.server["pid"]),
                *map(str, args),
            ]
        else:
            command = [
                str(self.binary),
                *map(str, args),
                "--database-path=" + str(self.database),
                "--data=" + str(self.work / "state"),
            ]
        if self.username:
            command += ["--user=" + self.username]
        started = time.perf_counter()
        peak = 0
        with (
            tempfile.TemporaryFile() as secret,
            (self.work / "command.log").open("w+b") as out,
        ):
            secret.write((self.password + "\n").encode())
            secret.seek(0)
            process = subprocess.Popen(
                command,
                stdin=secret,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=(os.name != "nt"),
            )
            native = psutil.Process(process.pid)
            write_json_atomic(
                self.work / "process.json",
                {"pid": process.pid, "created": native.create_time(), "argv": command},
            )
            try:
                while process.poll() is None:
                    if time.perf_counter() - started > (timeout or self.timeout):
                        raise RuntimeError(
                            "1C export command timed out; its process was stopped"
                        )
                    size = os.fstat(out.fileno()).st_size
                    if size > 65536:
                        with (self.work / "command.log").open("rb") as reader:
                            prefix = reader.read(8192).decode("utf-8", errors="replace")
                        if (
                            prefix.count("Пароль для ") + prefix.count("Password for ")
                            > 3
                        ):
                            raise RuntimeError(
                                "1C repeats authentication prompts; check export username/password"
                            )
                    if size > OUTPUT_LIMIT:
                        raise RuntimeError(
                            "1C output limit exceeded; check export authentication"
                        )
                    try:
                        processes = [native, *native.children(recursive=True)]
                        peak = max(
                            peak,
                            sum(
                                p.memory_info().rss for p in processes if p.is_running()
                            ),
                        )
                    except (psutil.Error, OSError):
                        pass
                    time.sleep(0.1)
                out.seek(0)
                raw = out.read(OUTPUT_LIMIT + 1)
                if len(raw) > OUTPUT_LIMIT:
                    raise RuntimeError("1C output limit exceeded")
                text = raw.decode("utf-8", errors="replace")
                if self.password:
                    text = text.replace(self.password, "[REDACTED]")
                if process.returncode:
                    raise RuntimeError(
                        f"1C command failed (exit {process.returncode}): "
                        + text[-1000:]
                    )
                return text
            finally:
                if process.poll() is None:
                    if os.name != "nt":
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        try:
                            for child in native.children(recursive=True):
                                child.kill()
                        except psutil.Error:
                            pass
                        process.kill()
                    process.wait()
                self.metrics.append(
                    {
                        "operation": " ".join(
                            map(
                                str,
                                args[:3]
                                if len(args) > 2
                                and args[2]
                                in {
                                    "list",
                                    "info",
                                    "status",
                                    "objects",
                                    "all-extensions",
                                }
                                else args[:2],
                            )
                        ),
                        "seconds": round(time.perf_counter() - started, 3),
                        "observed_peak_rss_mb": round(peak / 1024**2, 1),
                    }
                )
                (self.work / "process.json").unlink(missing_ok=True)

    def marker(self):
        generation = self.call(
            ["config", "generation-id"], timeout=min(self.timeout, 30)
        )
        tokens = set(
            re.findall(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])", generation, re.I)
        )
        if len(tokens) != 1:
            raise ValueError("1C returned an ambiguous generation marker")
        return {
            "generation": tokens.pop().casefold(),
            "extensions": extensions(
                self.call(
                    ["config", "extension", "list"], timeout=min(self.timeout, 30)
                )
            ),
        }

    def check(self):
        with self.session():
            marker = self.marker()
            return {
                "success": True,
                "delta_ready": self.server is None,
                "source": str(self.database),
                "configuration": "main",
                "requirement": "close_file_database_for_native_delta"
                if self.server
                else None,
                "active_extensions": [
                    e["name"] for e in marker["extensions"] if e["active"] == "yes"
                ],
                "commands": self.metrics,
            }

    def baseline(self, path):
        path = Path(path).expanduser().resolve()
        manifest = path if path.is_file() else path / "ConfigDumpInfo.xml"
        info = manifest_identity(manifest)
        config = manifest.parent / "Configuration.xml"
        identity = (
            configuration_identity(config)
            if config.is_file()
            else info["configuration"]
        )
        if identity is None:
            raise ValueError("Baseline lacks configuration identity")
        return manifest, info, identity

    def export(
        self, mode="delta", baseline=None, replace=False, extension=None, namespace=None
    ):
        if mode != "delta":
            raise ValueError(
                "Only delta export is supported; provide the initial configuration manually"
            )
        if baseline is None:
            raise ValueError(
                "Delta export requires --baseline from the accepted graph state"
            )
        with self.session():
            if self.server:
                raise ValueError(
                    "Native delta on this backend requires a closed file database; the server was not stopped"
                )
            previous, baseline_info, identity = self.baseline(baseline)
            if namespace is None:
                namespace = (
                    "base"
                    if extension is None
                    else "extension-" + uuid.UUID(identity["uuid"]).hex
                )
            if not re.fullmatch(r"[\w-]+", namespace):
                raise ValueError("Invalid delta namespace")
            output = self.root / "configuration/delta" / namespace
            if output.is_symlink():
                raise ValueError("Delta output must not be a symlink")
            if previous.is_relative_to(output):
                raise ValueError("Delta output must not overwrite its baseline")
            if output.exists() and not replace:
                raise ValueError("Delta result exists; --replace is required")
            if output.exists() and not (output / "export.json").is_file():
                raise ValueError("Not an owned delta output")
            before = self.marker()
            started = time.perf_counter()
            active = {e["name"] for e in before["extensions"] if e["active"] == "yes"}
            removed = extension is not None and extension not in active
            result = self.work / "result"
            result.mkdir()
            if not removed:
                self.call(
                    [
                        "config",
                        "export",
                        "--base=" + str(previous),
                        *(["--extension=" + extension] if extension else []),
                        "--threads=" + str(self.threads),
                        str(result),
                    ]
                )
                manifest = result / "ConfigDumpInfo.xml"
                if not manifest.exists():
                    shutil.copyfile(previous, manifest)
                manifest_identity(manifest)
                if (result / "Configuration.xml").exists():
                    new_identity = configuration_identity(result / "Configuration.xml")
                    if new_identity["uuid"] != identity["uuid"]:
                        raise ValueError("Different configuration UUID in delta")
                    identity = new_identity
            if self.marker() != before:
                raise ValueError(
                    "Configuration changed during delta export; output was not published"
                )
            files = [p for p in result.rglob("*") if p.is_file()]
            report = {
                "success": True,
                "mode": "delta",
                "configuration": "main",
                "namespace": namespace,
                "extension": extension,
                "identity": identity,
                "source": str(self.database),
                "baseline_sha256": baseline_info["sha256"],
                "removed_namespace": removed,
                "active_extensions": before["extensions"],
                "files": len(files),
                "payload_files": sum(p.name != "ConfigDumpInfo.xml" for p in files),
                "bytes": sum(p.stat().st_size for p in files),
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "commands": self.metrics,
                "operation_id": uuid.uuid4().hex,
            }
            write_json_atomic(result / "export.json", report)
            output.parent.mkdir(parents=True, exist_ok=True)
            backup = output.parent / ("." + namespace + "-previous")
            if backup.exists():
                raise ValueError("Interrupted delta publication requires inspection")
            if output.exists():
                output.rename(backup)
            try:
                result.rename(output)
            except BaseException:
                if backup.exists() and not output.exists():
                    backup.rename(output)
                raise
            if backup.exists():
                shutil.rmtree(backup)
            return {**report, "output": str(output)}
