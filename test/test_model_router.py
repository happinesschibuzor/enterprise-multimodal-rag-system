from app.gateway import model_router
from app.gateway.model_router import JUDGE_MODEL, PRIMARY_MODEL, ModelRouter


class ChatModelStub:
    def __init__(self, **options):
        self.options = options


def test_model_router_uses_litellm_proxy(monkeypatch):
    monkeypatch.setenv("LITELLM_MASTER_KEY", "proxy-test-key")
    monkeypatch.setenv("LITELLM_API_BASE", "http://proxy.test:4000")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(model_router, "ChatOpenAI", ChatModelStub)

    router = ModelRouter()

    primary = router.get_llm(max_tokens=321, temperature=0.4)
    judge = router.get_judge_llm()

    assert primary.options == {
        "model": PRIMARY_MODEL,
        "base_url": "http://proxy.test:4000",
        "api_key": "proxy-test-key",
        "max_tokens": 321,
        "temperature": 0.4,
    }
    assert judge.options == {
        "model": JUDGE_MODEL,
        "base_url": "http://proxy.test:4000",
        "api_key": "proxy-test-key",
        "temperature": 0,
    }
