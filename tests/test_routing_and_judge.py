import pytest

from llmrouter.judge import judge, parse_verdict
from llmrouter.llm.base import Reply
from llmrouter.llm.fake import FakeModel
from llmrouter.prompts import CLASSIFY, JUDGE
from llmrouter.routing import classify, parse_label, rule_route


@pytest.mark.parametrize(
    ("reply", "label"),
    [
        ("EASY", "EASY"),
        ("hard", "HARD"),
        ("HARD.", "HARD"),
        ("EASY (it is not hard)", "EASY"),  # the brief's `"HARD" in reply` would say HARD
        ("Label: HARD", "HARD"),
        ("I don't know", None),
        ("", None),
    ],
)
def test_parse_label(reply, label):
    assert parse_label(reply) == label


@pytest.mark.parametrize(
    ("reply", "ok"),
    [
        ("CORRECT", True),
        ("Correct.", True),
        ("INCORRECT", False),
        ("The answer is not correct", False),
        ("", None),  # the brief's `"INCORRECT" not in reply` would count this as correct
        ("Yes", None),
    ],
)
def test_parse_verdict(reply, ok):
    assert parse_verdict(reply) is ok


class Canned:
    """A model that always says the same thing."""

    name = "canned"

    def __init__(self, text):
        self.text = text

    def chat(self, messages, max_tokens):
        return Reply(self.text, self.name, 10, 1, 0.01)


def test_unclear_classifier_reply_plays_safe_and_uses_big_model():
    route = classify(Canned("hmm, maybe"), "What is 2+2?")
    assert route.label == "HARD" and route.role == "big"


def test_easy_reply_goes_to_small_model():
    route = classify(Canned("EASY"), "What is the capital of France?")
    assert route.role == "small" and not route.rule


def test_unparsed_judge_reply_counts_as_wrong():
    v = judge(Canned("I think so"), "q", "ref", "answer")
    assert v.correct is False and v.parsed is False


@pytest.mark.parametrize(
    ("question", "hard"),
    [
        ("Why is the sky blue?", True),
        ("Write a Python function that sorts a list.", True),
        ("What does print(3 * 4) show?", True),
        ("What is the capital of Peru?", False),
        ("Translate into German: Thank you.", False),
    ],
)
def test_rule_route(question, hard):
    assert (rule_route(question) is not None) is hard


def test_rule_needs_no_model_call():
    route = rule_route("Compare TCP and UDP.")
    assert route.rule and route.role == "big" and route.raw == ""


def test_prompt_templates_have_their_placeholders():
    for text in CLASSIFY.values():
        assert "{question}" in text and "EASY or HARD" in text
    for text in JUDGE.values():
        assert all(p in text for p in ("{question}", "{reference}", "{answer}"))


def test_few_shot_examples_are_not_test_questions(cases):
    for c in cases:
        assert c.question not in CLASSIFY["v2"]


def test_fake_model_counts_calls():
    m = FakeModel("f", 0.1)
    m.chat([{"role": "user", "content": "hi"}], 8)
    assert m.calls == 1


def test_lazy_model_loads_once_only_when_used_and_warms_up_untimed():
    from llmrouter.llm import LazyModel

    made = []

    def make():
        made.append(Canned("EASY"))
        return made[-1]

    lazy = LazyModel("canned", make)
    assert not lazy.loaded and made == []  # nothing loaded until the first call
    route = classify(lazy, "What is the capital of Peru?")
    lazy.chat([{"role": "user", "content": "again"}], 8)
    assert len(made) == 1 and lazy.loaded
    assert route.seconds == 0.01  # the client's own timing: loading and warm-up excluded
