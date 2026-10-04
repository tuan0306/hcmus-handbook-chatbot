from src.intent.config import IntentConfig
from src.intent.router import IntentRouter


def make_config(**overrides):
    values = {
        "enabled": True,
        "max_query_chars": 4000,
        "confidence_threshold": 0.8,
        "ambiguous_policy": "conservative_retrieval",
    }
    values.update(overrides)
    return IntentConfig(**values)


class FakeStructuredLLM:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return self.result


class FakeGroqClient:
    def __init__(self, result):
        self.model = "fake-model"
        self.structured_llm = FakeStructuredLLM(result)

    def with_structured_output(self, schema):
        return self.structured_llm


def parsed(intent, confidence, reason="test"):
    from src.intent.schemas import IntentOutputSchema
    return IntentOutputSchema(
        intent=intent,
        confidence=confidence,
        reason=reason,
    )


def test_high_confidence_is_accepted():
    llm = FakeGroqClient(parsed("HANDBOOK_RELATED", 0.95))
    router = IntentRouter(llm, make_config())
    assert router.route("Học phí là bao nhiêu?").intent == "HANDBOOK_RELATED"
    assert llm.structured_llm.calls == 1


def test_low_confidence_becomes_ambiguous():
    llm = FakeGroqClient(parsed("GENERAL", 0.2))
    router = IntentRouter(llm, make_config())
    assert router.route("Python là gì?").intent == "AMBIGUOUS"


def test_model_ambiguous_is_preserved():
    llm = FakeGroqClient(parsed("AMBIGUOUS", 0.95))
    router = IntentRouter(llm, make_config())
    assert router.route("Điều kiện đó là gì?").intent == "AMBIGUOUS"


def test_empty_query_does_not_call_llm():
    llm = FakeGroqClient(None)
    result = IntentRouter(llm, make_config()).route("   ")
    assert result.intent == "AMBIGUOUS"
    assert result.status == "validation_error"
    assert llm.structured_llm.calls == 0


def test_too_long_query_does_not_call_llm():
    llm = FakeGroqClient(None)
    config = make_config(max_query_chars=5)
    result = IntentRouter(llm, config).route("123456")
    assert result.status == "validation_error"
    assert llm.structured_llm.calls == 0


def test_confidence_threshold_is_validated():
    try:
        IntentConfig(**make_config(confidence_threshold=1.1).model_dump())
        assert False
    except ValueError:
        pass


def test_disabled_router_does_not_call_llm():
    llm = FakeGroqClient(None)
    result = IntentRouter(llm, make_config(enabled=False)).route("Học phí?")
    assert result.status == "disabled"
    assert llm.structured_llm.calls == 0


def test_llm_failure_returns_controlled_fallback():
    class FailingStructuredLLM:
        def invoke(self, messages):
            raise TimeoutError("request timeout")

    class FailingClient(FakeGroqClient):
        def __init__(self):
            self.model = "fake-model"
            self.structured_llm = FailingStructuredLLM()

    result = IntentRouter(FailingClient(), make_config()).route("Học phí?")
    assert result.intent == "AMBIGUOUS"
    assert result.status == "timeout"
    assert result.fallback is True