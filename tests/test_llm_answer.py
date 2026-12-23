"""Unit test for llm.answer(): message conversion to the Converse format, with Bedrock faked."""
from app.rag import llm


class FakeBedrock:
    """Stands in for the boto3 client: records what was sent, returns a fixed reply."""

    def converse(self, **kw):
        self.kw = kw                                           # keep the request so the test can inspect it
        return {"stopReason": "end_turn",
                "output": {"message": {"content": [{"text": "a7"}]}}}


def test_answer_splits_system_prompt(monkeypatch):
    fake = FakeBedrock()
    monkeypatch.setattr(llm, "_bedrock", fake)                 # swap the real client for the fake one
    reply = llm.answer([{"role": "system", "content": "Use the context."},
                        {"role": "user", "content": "Q?"}])
    assert reply == "a7"                                       # text is taken from the reply correctly
    assert fake.kw["system"] == [{"text": "Use the context."}]                    # system prompt sent separately
    assert fake.kw["messages"] == [{"role": "user", "content": [{"text": "Q?"}]}]  # user turn as a text block
