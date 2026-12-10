"""Minimal stdio MCP adapter for the existing knowledge search."""

from . import settings
import asyncio
import hashlib
import time
import uuid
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
from .live_1c import Live1C, DEFAULT_CREDENTIALS
from .bsl_operations import ExecutionIntegration


DEFAULT_INDEX = settings.index_path()
PARAMETERS_HELP = (
    "Обязательный объект значений; без параметров — {}. "
    'Дата: {"type":"date","value":"2026-03-01T00:00:00"}; '
    'ссылка: {"type":"reference","metadata":"Справочник.ИМЯ","uuid":"UUID"}. '
    "Обычная строка остаётся строкой."
)


class Backend:
    """One worker owns all SQLite connections; the MCP event loop stays free."""

    def __init__(self, index, connection=DEFAULT_CREDENTIALS):
        self.index = index
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="knowledge-search"
        )
        self.search = None
        self.live = Live1C(connection)
        self.execution = ExecutionIntegration(self.live, Live1C(connection, timeout=10))
        self.live_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="one-c-read"
        )
        self.bsl_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="one-c-execution"
        )
        self.transport_scope = str(uuid.uuid4())

    async def call(self, method, *args, **kwargs):
        if method in ("execute_1c", "execute_1c_query"):

            def live_call():
                if method == "execute_1c":
                    code, parameters, request_key = args
                    return self.execution.execute(code, parameters, request_key)
                started = time.perf_counter()
                try:
                    value = self.live.query(*args, max_rows=200)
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
            return await asyncio.get_running_loop().run_in_executor(executor, live_call)

        def knowledge_call():
            if self.search is None:
                self.search = Search(self.index)
            return getattr(self.search, method)(*args, **kwargs)

        try:
            return await asyncio.get_running_loop().run_in_executor(
                self.executor, knowledge_call
            )
        except (ValueError, KeyError, QueryEmbeddingUnavailable) as exc:
            raise ToolError(str(exc)) from None
        except Exception as exc:
            raise ToolError(
                "Knowledge backend unavailable: " + type(exc).__name__
            ) from None

    async def close(self):
        try:
            if self.search is not None:
                await asyncio.get_running_loop().run_in_executor(
                    self.executor, self.search.close
                )
        finally:
            self.executor.shutdown(wait=True)
            self.live_executor.shutdown(wait=True)
            self.bsl_executor.shutdown(wait=True)


def create_server(index=DEFAULT_INDEX, connection=DEFAULT_CREDENTIALS):
    index = Path(index).resolve()

    @asynccontextmanager
    async def lifespan(server):
        backend = Backend(index, connection)
        try:
            yield backend
        finally:
            await backend.close()

    server = FastMCP(
        "1c-config-knowledge",
        lifespan=lifespan,
        log_level="WARNING",
        instructions=(
            "Конфигурация и справка — статические источники; фактические данные читает execute_1c_query. "
            "execute_1c выполняет BSL под пользователем 1С. Права и технические ID ведут платформа и интеграция. "
            "При unknown запись не повторять. "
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
        ] = 10,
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
        """
        return await ctx.request_context.lifespan_context.call(
            "search",
            query,
            mode="hybrid",
            corpus=corpus,
            limit=limit,
            kind=kind,
            owner=owner,
            graph=False,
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
        """Связи узла конфигурации. Результат: nodes, edges и признак обрезки."""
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
                max_length=20000,
                description="Текст SELECT на языке запросов 1С.",
            ),
        ],
        ctx: Context,
        parameters: Annotated[
            dict[str, Any],
            Field(description=PARAMETERS_HELP),
        ],
    ) -> dict[str, Any]:
        """Чтение и расчёты одним SELECT на языке запросов 1С, до 200 строк.
        Имена и формулы берите из конфигурации/СКД, синтаксис — из справочника.
        Дату можно задать в тексте штатным ДАТАВРЕМЯ(...) или типизированным parameters.
        Результат: columns, rows, truncated. При обрезке уточните отбор.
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
                max_length=20000,
                description="Исполняемый фрагмент BSL; вход Параметры, выход присвой переменной Результат. Оператор Возврат не использовать.",
            ),
        ],
        ctx: Context,
        parameters: Annotated[
            dict[str, Any],
            Field(description="Входы BSL доступны как Параметры. " + PARAMETERS_HELP),
        ],
    ) -> dict[str, Any]:
        """Выполнение BSL. Вход Параметры, выход Результат: структура, массив или скаляр.
        Код выполняется как фрагмент: присвой Результат, без оператора Возврат.
        Результат: status, result либо error. Ошибка откатывает изменения БД вызова.
        Транзакциями и привилегиями в коде не управлять. При unknown запись не повторять.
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

    return server
