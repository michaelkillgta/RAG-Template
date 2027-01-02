"""Generation tests that mock the Sarvam HTTP API."""

import generate


def test_generate_answer_uses_mocked_sarvam(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key-not-real")
    monkeypatch.setattr(generate, "SARVAM_API_KEY", "test-key-not-real")

    def fake_call(prompt, api_key):
        assert api_key == "test-key-not-real"
        assert "Newton" in prompt
        return "Net force equals mass times acceleration."

    monkeypatch.setattr(generate, "call_sarvam_api", fake_call)
    chunks = [
        {
            "text": "Newton's second law: F = ma.",
            "metadata": {"chapter": "Laws of Motion", "subject": "Physics", "page_number": 68},
            "distance": 0.9,
        }
    ]
    answer = generate.generate_answer(
        "State Newton's second law",
        chunks,
        "CBSE",
        retrieval_score_higher_is_better=True,
    )
    assert "acceleration" in answer


def test_generate_answer_without_chunks(monkeypatch):
    monkeypatch.setattr(generate, "SARVAM_API_KEY", "test-key-not-real")
    answer = generate.generate_answer("Unknown topic", [], "CBSE")
    assert "could not find" in answer.lower()


def test_call_sarvam_api_mocked_http(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {"message": {"content": "<think>scratch</think>\nCited answer."}}
                ]
            }

    def fake_post(*_args, **_kwargs):
        return FakeResponse()

    monkeypatch.setattr(generate.httpx, "post", fake_post)
    text = generate.call_sarvam_api("prompt", "fake-key")
    assert text == "Cited answer."
