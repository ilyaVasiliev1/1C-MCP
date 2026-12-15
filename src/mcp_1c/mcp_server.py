"""Minimal stdio MCP adapter for the existing knowledge search."""

from . import settings
from .availability import queries
from .common import file_lock
import asyncio
import hashlib
import time
import uuid
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from .query_embeddings import QueryEmbeddingUnavailable
from .search import Search
from .live_1c import Live1C
from .bsl_operations import ExecutionIntegration


PARAMETERS_HELP = (
    "Обязательный объект значений; без параметров — {}. "
    'Дата: {"type":"date","value":"2026-03-01T00:00:00"}; '
    'ссылка: {"type":"reference","metadata":"Справочник.ИМЯ","uuid":"UUID"}. '
    "Обычная строка остаётся строкой."
)


def _agent_search_result(value):
    """Keep source evidence and navigation; ranking diagnostics stay internal."""
    hits = []
    for row in value["hits"]:
        hit = {
            key: row[key]
            for key in (
                "document_id",
                "node_id",
                "corpus",
                "kind",
                "title",
                "owner",
                "canonical",
                "snippet",
                "snippet_truncated",
            )
            if key in row
        }
        hit["source"] = {
            key: item
            for key, item in row.get("source", {}).items()
            if key
            in {
                "namespace",
                "configuration_name",
                "is_extension",
                "source_path",
                "line_start",
                "line_end",
                "entry",
            }
        }
        hit["related_metadata"] = [
            {
                key: item[key]
                for key in ("document_id", "kind", "canonical")
                if key in item
            }
            for item in row.get("related_metadata", [])
        ]
        hits.append(hit)
    return {
        "hits": hits,
        "warnings": value.get("warnings", []),
        "exact_candidates": value.get("exact_candidates", 0),
        "ambiguous_exact": value.get("ambiguous_exact", False),
        "exact_truncated": value.get("exact_truncated", False),
    }


def guarded_call(fn):
    work = settings.data_dir() / "runtime/maintenance"
    if (work / "paused").exists():
        raise ToolError("1C knowledge maintenance in progress")
    with file_lock(work / "calls.lock", exclusive=False, label="1C maintenance"):
        if (work / "paused").exists():
            raise ToolError("1C knowledge maintenance in progress")
        return fn()


class Backend:
    """One worker owns all SQLite connections; the MCP event loop stays free."""

    def __init__(self, index, connection=None, dynamic_index=False):
        self.index = index
        self.dynamic_index = dynamic_index
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="knowledge-search"
        )
        self.search = None
        self.live = Live1C(connection)
        self.onec_options = (
            settings.onec_options(self.live.credentials)
            if self.live.credentials.exists()
            else settings.onec_options()
        )
        self.execution = ExecutionIntegration(self.live, Live1C(connection))
        self.live_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="one-c-read"
        )
        self.bsl_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="one-c-execution"
        )
        self.transport_scope = str(uuid.uuid4())
        self.prefetch_stop = threading.Event()
        self._prefetch(self.index)

    def _prefetch(self, index):
        if not settings.get("voyage.queries_enabled", False) or not settings.get(
            "search.prefetch_vectors", True
        ):
            return

        def warm():
            try:
                manifest = json.loads((Path(index) / "manifest.json").read_text())
                if not manifest.get("ready") or not manifest.get("vector_file"):
                    return
                path = settings.artifact_path(index, manifest["vector_file"])
                with path.open("rb") as stream:
                    while not self.prefetch_stop.is_set() and stream.read(
                        8 * 1024 * 1024
                    ):
                        pass
            except (OSError, ValueError, KeyError):
                pass

        threading.Thread(target=warm, name="vector-prefetch", daemon=True).start()

    async def call(self, method, *args, **kwargs):
        if method in ("execute_1c", "execute_1c_query"):

            def live_call():
                if method == "execute_1c":
                    code, parameters, request_key = args
                    return self.execution.execute(code, parameters, request_key)
                started = time.perf_counter()
                try:
                    value = self.live.query(
                        *args, max_rows=self.onec_options["query_max_rows"]
                    )
                    return {
                        **value,
                        "status": "succeeded",
                        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                    }
                except ValueError as exc:
                    return {
                        "ok": False,
                        "status": "failed",
                        "error": {
                            "code": getattr(exc, "code", None) or "QUERY_ERROR",
                            "message": str(exc)[:700],
                        },
                        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                    }

            executor = (
                self.bsl_executor if method == "execute_1c" else self.live_executor
            )
            return await asyncio.get_running_loop().run_in_executor(
                executor, guarded_call, live_call
            )

        def knowledge_call():
            target = settings.index_path() if self.dynamic_index else self.index
            if (
                self.search is None
                or Path(target).resolve() != Path(self.index).resolve()
            ):
                if Path(target).resolve() != Path(self.index).resolve():
                    self._prefetch(target)
                replacement = Search(target)
                if self.search is not None:
                    self.search.close()
                self.search = replacement
                self.index = target
            if (
                method == "search"
                and kwargs.get("mode", "hybrid") == "hybrid"
                and kwargs.get("allow_api", True)
            ):
                kwargs["allow_api"] = queries.allowed()
                result = self.search.search(*args, **kwargs)
                if kwargs["allow_api"] and result.get("query_embedding", {}).get(
                    "api_request"
                ):
                    queries.record(True)
                return result
            return getattr(self.search, method)(*args, **kwargs)

        try:
            return await asyncio.get_running_loop().run_in_executor(
                self.executor, guarded_call, knowledge_call
            )
        except (ValueError, KeyError, QueryEmbeddingUnavailable) as exc:
            raise ToolError(str(exc)) from None
        except Exception as exc:
            raise ToolError(
                "Knowledge backend unavailable: " + type(exc).__name__
            ) from None

    async def close(self):
        self.prefetch_stop.set()
        try:
            if self.search is not None:
                await asyncio.get_running_loop().run_in_executor(
                    self.executor, self.search.close
                )
        finally:
            self.executor.shutdown(wait=True)
            self.live_executor.shutdown(wait=True)
            self.bsl_executor.shutdown(wait=True)


def create_server(index=None, connection=None):
    queries.start()
    dynamic_index = index is None
    index = Path(index if index is not None else settings.index_path()).resolve()
    connection = Path(
        connection if connection is not None else settings.connection_file()
    ).resolve()
    onec_options = (
        settings.onec_options(connection)
        if connection.exists()
        else settings.onec_options()
    )

    @asynccontextmanager
    async def lifespan(server):
        backend = Backend(index, connection, dynamic_index=dynamic_index)
        try:
            yield backend
        finally:
            await backend.close()

    server = FastMCP(
        "mcp_1c",
        lifespan=lifespan,
        log_level="WARNING",
        instructions=(
            "Конфигурация и справка — статические источники; фактические данные читает execute_1c_query. "
            "execute_1c выполняет BSL под пользователем 1С. Права и технические ID ведут платформа и интеграция. "
            "При unknown запись не повторять. "
            "Для типовых отчетов используй list_reports, get_report_settings, run_report. "
            "До запросов по остаткам уточни склад, если сотрудник не назвал его и не выбрал все склады. "
            "При отказе доступа остановись. "
            'Дата в parameters: {"type":"date","value":"2026-01-01T00:00:00"}; '
            'ссылка: {"type":"reference","metadata":"Справочник.ИМЯ","uuid":"UUID"}.'
        ),
    )

    @server.tool(
        structured_output=True,
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=True,
        ),
    )
    async def search_sources(
        query: Annotated[
            str,
            Field(
                min_length=1,
                max_length=2000,
                description="Название, идентификатор или описание искомого источника.",
            ),
        ],
        ctx: Context,
        corpus: Annotated[
            Literal["all", "configuration", "reference"],
            Field(
                description="Корпус: all — оба, configuration — конфигурация, reference — справочник."
            ),
        ] = "all",
        limit: Annotated[
            int, Field(ge=1, le=20, description="Количество результатов.")
        ] = 5,
        kind: Annotated[
            str,
            Field(
                min_length=1,
                max_length=128,
                description="Фильтр типа: Document, Catalog, BSLRoutine, Query, article.",
            ),
        ]
        | None = None,
        owner: Annotated[
            str,
            Field(
                min_length=1,
                max_length=1024,
                description="Фильтр владельца; значение owner из найденного источника.",
            ),
        ]
        | None = None,
    ) -> dict[str, Any]:
        """Поиск по конфигурации 1С и справочнику платформы.
        Результат: источники, document_id, node_id и фрагменты текста.
        related_metadata — карточки владельцев найденного кода/справки; используйте их для состава полей.
        """
        value = await ctx.request_context.lifespan_context.call(
            "search",
            query,
            mode="hybrid",
            corpus=corpus,
            limit=limit,
            kind=kind,
            owner=owner,
            graph=False,
        )
        return _agent_search_result(value)

    @server.tool(
        structured_output=True,
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    async def read_source(
        document_id: Annotated[
            str,
            Field(
                min_length=1,
                max_length=4096,
                description="document_id или node_id источника из поиска.",
            ),
        ],
        ctx: Context,
        offset: Annotated[int, Field(ge=0, description="Смещение в символах.")] = 0,
        limit: Annotated[
            int, Field(ge=1, le=12000, description="Количество символов.")
        ] = 12000,
    ) -> dict[str, Any]:
        """Чтение найденного источника. Результат: text и next_offset.
        Для продолжения передайте next_offset в offset.
        """
        return await ctx.request_context.lifespan_context.call(
            "read", document_id, offset, limit
        )

    @server.tool(
        structured_output=True,
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    async def graph_neighbors(
        node_id: Annotated[
            str,
            Field(
                min_length=1,
                max_length=4096,
                description="node_id из поиска или графа.",
            ),
        ],
        ctx: Context,
        depth: Annotated[
            int, Field(ge=1, le=5, description="Глубина обхода связей.")
        ] = 2,
    ) -> dict[str, Any]:
        """Связи узла конфигурации; используйте, если найденных источников недостаточно.
        Результат: nodes, edges и признак обрезки.
        """
        return await ctx.request_context.lifespan_context.call(
            "neighbors", node_id, depth
        )

    @server.tool(
        structured_output=True,
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=True,
        ),
    )
    async def execute_1c_query(
        query: Annotated[
            str,
            Field(
                min_length=1,
                max_length=onec_options["query_max_chars"],
                description=f"Текст SELECT на языке запросов 1С. Максимум {onec_options['query_max_rows']} строк в ответе.",
            ),
        ],
        ctx: Context,
        parameters: Annotated[
            dict[str, Any],
            Field(description=PARAMETERS_HELP),
        ],
    ) -> dict[str, Any]:
        """Чтение и расчёты одним SELECT на языке запросов 1С.
        Пакеты и временные таблицы не поддерживаются.
        Параметры: скаляры, date или reference. Лимит ответа не ограничивает расчёт запроса.
        Результат: status, columns, rows, truncated либо error.
        """
        return await ctx.request_context.lifespan_context.call(
            "execute_1c_query", query, parameters
        )

    @server.tool(
        structured_output=True,
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=False,
            openWorldHint=True,
        ),
    )
    async def execute_1c(
        code: Annotated[
            str,
            Field(
                min_length=1,
                max_length=onec_options["bsl_max_chars"],
                description="BSL-фрагмент. Вход — Параметры, выход — переменная Результат. Без Возврат, управления транзакциями и привилегиями.",
            ),
        ],
        ctx: Context,
        parameters: Annotated[
            dict[str, Any],
            Field(description=PARAMETERS_HELP),
        ],
    ) -> dict[str, Any]:
        """Выполнение BSL под пользователем 1С. Результат BSL: структура, массив или скаляр.
        Результат: status, result либо error. Ошибка откатывает изменения БД вызова.
        При unknown запись не повторять.
        """
        backend = ctx.request_context.lifespan_context
        meta = ctx.request_context.meta
        key = (meta.model_extra or {}).get("1c.request_key") if meta else None
        if key is not None:
            if not isinstance(key, str) or not key or len(key) > 200:
                return {
                    "ok": False,
                    "status": "rejected",
                    "error": {
                        "code": "INVALID_TRANSPORT_KEY",
                        "message": "Invalid client request metadata",
                    },
                }
            request_key = "app:" + hashlib.sha256(key.encode()).hexdigest()
        else:
            request_key = backend.transport_scope + ":" + str(ctx.request_id)
        return await backend.call("execute_1c", code, parameters, request_key)

    from .reports import register

    register(server)
    return server
