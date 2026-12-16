from __future__ import annotations

from talent_agent.config import Settings
from talent_agent.llm.embeddings import Embedder
from talent_agent.storage.base import Store


def build_store(settings: Settings, embedder: Embedder) -> Store:
    if settings.storage_backend == "memory":
        from talent_agent.storage.memory import InMemoryStore

        store = InMemoryStore(embedder)
    else:
        from talent_agent.storage.postgres import PostgresStore

        store = PostgresStore(settings.database_url, embedder)
    store.init_schema()
    return store
