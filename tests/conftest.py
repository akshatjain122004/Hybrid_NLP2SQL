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
