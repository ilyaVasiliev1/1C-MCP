"""Minimal stdio MCP adapter for the existing knowledge search."""

from . import settings
import argparse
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
from .search import Search, resolve_index
from .live_1c import Live1C, DEFAULT_CREDENTIALS
from .bsl_operations import ExecutionIntegration


DEFAULT_INDEX = settings.index_path()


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
        self.generation = None

    def _generation(self):
        from .update import ROOT, POINTER, read_json

        if Path(self.index).resolve() == ROOT / "data/search" and POINTER.exists():
            active = read_json(POINTER)
            return active.get("generation", active["build_id"])
        return None

    async def open(self):
        def initialize():
            from .update import lock

            with lock("readers", shared=True):
                self.search = Search(self.index)
                self.generation = self._generation()

        await asyncio.get_running_loop().run_in_executor(self.executor, initialize)

    async def call(self, method, *args, **kwargs):
        if method in ("execute_1c", "execute_1c_query"):

            def live_call():
                from .update import lock

                with lock("readers", shared=True):
                    if method == "execute_1c":
                        code, parameters, request_key = args
                        return self.execution.execute(code, parameters, request_key)
                    started = time.perf_counter()
                    try:
                        value = self.live.query(*args, max_rows=200)
                        return {
                            **value,
                            "status": "succeeded",
                            "elapsed_ms": round(
                                (time.perf_counter() - started) * 1000, 2
                            ),
                        }
                    except ValueError as exc:
                        return {
                            "ok": False,
                            "status": "failed",
                            "error": {
                                "code": getattr(exc, "code", None) or "QUERY_ERROR",
                                "message": str(exc)[:700],
                            },
                            "elapsed_ms": round(
                                (time.perf_counter() - started) * 1000, 2
                            ),
                        }

            executor = (
                self.bsl_executor if method == "execute_1c" else self.live_executor
            )
            return await asyncio.get_running_loop().run_in_executor(executor, live_call)

        def execute():
            from .update import lock, STATE

            with lock("readers", shared=True):
                if (STATE / "publication.json").exists():
                    raise ValueError(
                        "Graph publication interrupted; run onec_mcp.update recover"
                    )
                expected = resolve_index(self.index)
                generation = self._generation()
                if hasattr(self.search, "directory") and (
                    self.search.directory != expected or generation != self.generation
                ):
                    fresh = Search(expected)
                    self.search.close()
                    self.search = fresh
                    self.generation = generation
                return getattr(self.search, method)(*args, **kwargs)

        fn = execute
        try:
            return await asyncio.get_running_loop().run_in_executor(self.executor, fn)
        except (ValueError, KeyError, QueryEmbeddingUnavailable) as exc:
            raise ToolError(str(exc)) from None
        except Exception as exc:
            # Do not expose source bodies, headers, keys or service responses.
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
            await backend.open()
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
            Field(description="Значения параметров запроса; без параметров — {}."),
        ],
    ) -> dict[str, Any]:
        """Чтение и расчёты одним SELECT на языке запросов 1С, до 200 строк.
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
                description="BSL-код; входные значения передаются в parameters.",
            ),
        ],
        ctx: Context,
        parameters: Annotated[
            dict[str, Any],
            Field(
                description="Значения входов BSL, доступны как Параметры; без параметров — {}."
            ),
        ],
    ) -> dict[str, Any]:
        """Выполнение BSL. Вход Параметры, выход Результат: структура, массив или скаляр.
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    p.add_argument(
        "--connection",
        type=Path,
        default=DEFAULT_CREDENTIALS,
        help="Private JSON connection profile for the published 1C HTTP service",
    )
    args = p.parse_args()
    create_server(args.index, args.connection).run(transport="stdio")


if __name__ == "__main__":
    main()
