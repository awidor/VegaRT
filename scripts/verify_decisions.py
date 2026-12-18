"""Check both decision APIs against a running VegaRT server using synthetic inputs."""
import argparse
import math
from concurrent.futures import ThreadPoolExecutor

from verify_and_bench import http_json


def verify(base: str) -> None:
    model = http_json(base, "/v1/models")[0]["data"][0]["id"]

    def ask(text, questions):
        body = {"model": model, "input": text, "questions": questions}
        result, _ = http_json(base, "/v1/decisions", body)
        assert result["usage"]["output_tokens"] == len(questions), result
        assert [a["name"] for a in result["answers"]] == [q.get("name") for q in questions]
        return result["answers"]

    def capital(options):
        question = {"type": "choice", "instructions": "Which city is the capital of France?",
                    "choices": [{"value": value} for value in options]}
        answer, = ask("France", [question])
        print(options, answer, flush=True)
        assert answer["choice"] == "Paris" and answer["confidence"] > .95
        probabilities = answer["probabilities"]
        assert [p["value"] for p in probabilities] == options
        assert math.isclose(sum(p["probability"] for p in probabilities), 1.0)
        assert probabilities[options.index("Paris")]["probability"] > .95

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(capital, [["Paris", "Tokyo"], ["Tokyo", "Paris"]]))

    text = "I was charged twice for my order."
    questions = [
        {"type": "predicate", "name": "billing", "instructions": "Does the customer report a billing issue?"},
        {"type": "predicate", "name": "screen", "instructions": "Is this about a broken screen?"},
        {"type": "choice", "name": "team", "instructions": "Which team should handle this?",
         "choices": [{"value": "shipping"}, {"value": "billing"}]},
    ]
    answers = ask(text, questions)
    print("Duplicate charge", answers, flush=True)
    assert answers[0]["probability"] > .95 and answers[1]["probability"] < .05
    assert answers[2]["choice"] == "billing"
    system, _ = http_json(base, "/v1/systemone", {
        "state": text, "model": model, "questions": {
            "billing": {"type": "noul", "instructions": questions[0]["instructions"]},
            "team": {"type": "choice", "instructions": questions[2]["instructions"],
                     "criteria": {"shipping": None, "billing": None}},
        }})
    print("System One", system["answers"], flush=True)
    assert system["answers"]["team"]["choice"] == "billing"
    assert abs(system["answers"]["billing"]["noul"] - answers[0]["probability"]) < .01
    # Swap the evidence and question order. A constant Yes or a positional
    # preference must fail on the same pair of questions in both APIs.
    damage = "My phone fell on the floor, now the screen is broken."
    screen, billing = ask(damage, [questions[1], questions[0]])
    assert screen["probability"] > .95 and billing["probability"] < .05, (screen, billing)
    for evidence, expected in ((text, answers[1]), (damage, screen)):
        result, _ = http_json(base, "/v1/systemone", {
            "state": evidence, "model": model, "questions": {
                "screen": {"type": "noul", "instructions": questions[1]["instructions"]},
            }})
        answer = result["answers"]["screen"]
        assert abs(answer["noul"] - expected["probability"]) < .01, answer
        assert math.isclose(sum(answer["probabilities"].values()), 1.0), answer
    print("Reversed predicates", screen, billing, flush=True)
    levels = ["cosmetic", "workaround available", "fully blocked"]
    text = "The service is down. Nobody can sign in."
    prompt = "How severe is the issue?"
    score, = ask(text, [{"type": "score", "instructions": prompt,
                         "levels": [{"label": label} for label in levels]}])
    rated, _ = http_json(base, "/v1/systemone", {"model": model, "state": text, "questions": {
        "severity": {"type": "score", "instructions": prompt, "criteria": levels}}})
    print("Outage", score, rated["answers"], flush=True)
    assert score["score"] > 1.9 and rated["answers"]["severity"]["score"] > 1.9
    assert math.isclose(score["score"], sum(p["value"] * p["probability"] for p in score["probabilities"]))
    print("[PASS] Decision semantics, ordering, confidence and score distributions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="Server root URL without /v1")
    verify(parser.parse_args().base_url.rstrip("/"))
