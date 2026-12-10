import pytest


class FakeLLM:
    """Offline stand-in for the OpenAI client: records calls, returns a fixed answer."""

    def __init__(self, answer: str = "SELECT * FROM customers;"):
        self.answer = answer
        self.calls = 0
        fake = self

        class _Completions:
            @staticmethod
            def create(**kwargs):
                fake.calls += 1

                class Message:
                    content = fake.answer

                class Choice:
                    message = Message()

                class Response:
                    choices = [Choice()]
                    usage = None

                return Response()

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


@pytest.fixture(scope="session")
def fake_llm():
    return FakeLLM()


@pytest.fixture(scope="session")
def offline_router(fake_llm):
    from app.router.langgraph_router import build_router
    return build_router(llm_client=fake_llm)


@pytest.fixture(autouse=True)
def _unit_tests_never_touch_the_real_cache(request, monkeypatch):
    """
    .env sets DATABASE_URL, so get_cache_store() would hand unit tests the real pgvector table
    in Neon -- test_api's llm_fallback test wrote 'q' -> 'SELECT 1 AS n' there on every run.
    Outside integration tests, any store the app asks for is a throwaway MemoryStore.
    """
    if request.node.get_closest_marker("integration"):
        return
    import app.cache.vector_store as vector_store
    monkeypatch.setattr(vector_store, "PgVectorStore", lambda *args, **kwargs: vector_store.MemoryStore())
