import asyncio
import traceback

from app.core.db import get_session_factory
from app.database.repository import Repository
from app.ingestion.pipeline import EmbeddingService


async def main():
    cm = get_session_factory()()
    session = await cm.__aenter__()

    try:
        repo = Repository(session)
        user = await repo.get_or_create_user("research@privacy-rag.local")
        await session.commit()

        repo = Repository(session, user_id=user.user_id)
        await repo.apply_rls_context()

        embedder = EmbeddingService()

        query = "What is the main contribution of the paper?"

        print("USER:", user.user_id)

        print("\nVECTOR:")
        try:
            vec = await embedder.embed(query)
            print("embedding length:", len(vec))
            rows = await repo.search_vector(
                vec, user.user_id, "research", 20
            )
            print("rows:", len(rows))
            print(rows[:1])
        except Exception:
            traceback.print_exc()

        print("\nKEYWORD:")
        try:
            rows = await repo.search_keyword(
                query, user.user_id, "research", 20
            )
            print("rows:", len(rows))
            print(rows[:1])
        except Exception:
            traceback.print_exc()

        await embedder.close()

    finally:
        await cm.__aexit__(None, None, None)


asyncio.run(main())
