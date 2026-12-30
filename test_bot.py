"""
Offline check of the whole bot: real library, real SDK, fake servers. Costs nothing.
    uv run python test_bot.py
"""

import asyncio
import contextlib
import io
import json
import logging
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import anthropic
import httpx2

import bot as b
from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    MetaculusClient,
    MultipleChoiceQuestion,
    NumericQuestion,
)
from forecasting_tools.data_models.questions import QuestionState

requests_seen, posts = [], []
broke = False
SEARCH = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "x"}}
RESULT = {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []}
USAGE = {"input_tokens": 10000, "output_tokens": 1000, "cache_creation_input_tokens": 0,
         "cache_read_input_tokens": 0, "server_tool_use": {"web_search_requests": 2, "web_fetch_requests": 0}}


def text(value):
    return {"type": "text", "text": value}


def parsed(prompt: str) -> str:
    if "BinaryPrediction" in prompt:
        return '{"prediction_in_decimal": 0.37}'
    if "PredictedOptionList" in prompt:
        return json.dumps({"predicted_options": [{"option_name": "Red", "probability": 0.7},
                                                 {"option_name": "Blue", "probability": 0.3}]})
    if "DatePercentile" in prompt:
        return json.dumps([{"percentile": p, "value": f"2027-03-{d:02}T00:00:00Z"}
                           for p, d in zip((0.1, 0.2, 0.4, 0.6, 0.8, 0.9), (2, 5, 10, 15, 20, 25))])
    return json.dumps([{"percentile": p, "value": v}
                       for p, v in zip((0.1, 0.2, 0.4, 0.6, 0.8, 0.9), (10, 20, 40, 60, 80, 90))])


def fake_claude(request: httpx2.Request) -> httpx2.Response:
    body = json.loads(request.content)
    requests_seen.append(body)
    if broke:
        error = {"type": "invalid_request_error", "message": "Your credit balance is too low"}
        return httpx2.Response(400, json={"type": "error", "error": error})
    stop, container, usage = "end_turn", None, {**USAGE, "server_tool_use": None}
    if "sonnet" in body["model"]:
        usage, container = USAGE, {"id": "cont_1", "expires_at": "2027-01-01T00:00:00Z"}
        if len(body["messages"]) == 1:
            stop, content = "pause_turn", [text("Let me search."), SEARCH]
        else:
            content = [RESULT, text("SECRET research "), text("report")]
    elif "haiku" in body["model"]:
        content = [text(parsed(body["messages"][0]["content"]))]
    else:
        content = [text("SECRET reasoning. Final answer: ...")]
    message = {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
               "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}
    events = [{"type": "message_start", "message": message}]
    for i, block in enumerate(content):
        events.append({"type": "content_block_start", "index": i, "content_block": block})
        events.append({"type": "content_block_stop", "index": i})
    events.append({"type": "message_delta", "usage": usage,
                   "delta": {"stop_reason": stop, "stop_sequence": None, "container": container}})
    events.append({"type": "message_stop"})
    sse = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx2.Response(200, text=sse, headers={"content-type": "text/event-stream"})


class FakeMetaculusReply:
    status_code = 201

    def raise_for_status(self):
        pass


def fake_post(url, json=None, **_):
    posts.append((url, json))
    return FakeMetaculusReply()


def make_questions():
    soon = datetime.now(timezone.utc) + timedelta(hours=2)

    def common(n):
        return dict(question_text=f"Q{n}?", id_of_post=n, id_of_question=n + 100, close_time=soon,
                    scheduled_resolution_time=soon + timedelta(days=60), page_url=f"https://x/{n}",
                    resolution_criteria="See https://example.com", already_forecasted=n == 5)

    bounds = dict(lower_bound=0, upper_bound=100, open_lower_bound=False, open_upper_bound=True)
    dates = dict(lower_bound=datetime(2027, 3, 1, tzinfo=timezone.utc), open_lower_bound=True,
                 upper_bound=datetime(2027, 4, 1, tzinfo=timezone.utc), open_upper_bound=True)
    return [BinaryQuestion(**common(1)), MultipleChoiceQuestion(options=["Red", "Blue"], **common(2)),
            NumericQuestion(**bounds, **common(3)), DateQuestion(**dates, **common(4)),
            BinaryQuestion(**common(5))]  # 5 is already forecasted


def run_once(closed=False):
    requests_seen.clear(), posts.clear()
    client = MetaculusClient(token="fake", sleep_seconds_between_requests=0, sleep_jitter_seconds=0)
    client.get_all_open_questions_from_tournament = lambda slug: make_questions()

    async def everything(api_filter):
        return [q.model_copy(update={"state": QuestionState.CLOSED}) for q in make_questions()]

    client.get_questions_matching_filter = everything
    real_client = anthropic.AsyncAnthropic

    def with_fake_server(**kwargs):
        transport = httpx2.MockTransport(fake_claude)
        return real_client(api_key="fake", http_client=httpx2.AsyncClient(transport=transport), **kwargs)

    out = io.StringIO()
    with patch("requests.post", fake_post), contextlib.redirect_stdout(out), \
            patch.object(anthropic, "AsyncAnthropic", with_fake_server):
        bot = b.ClaudeBot(publish_reports_to_metaculus=not closed, metaculus_client=client)
        failures = asyncio.run(b.practice("test", 3, bot) if closed else b.run(["test"], None, bot))
    rows = [json.loads(l[4:]) for l in out.getvalue().splitlines() if l.startswith("ROW ")]
    return failures, rows, out.getvalue()


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    failures, rows, out = run_once()
    print(out)

    # All four question types posted once, with a private comment each; the old one was skipped.
    assert failures == 0 and len(rows) == 4 and all(r["ok"] and not r["forecasts_failed"] for r in rows)
    assert "{'closed': 5}, 4 ended without a forecast" in out, out
    forecasts = {p[0]["question"]: p[0] for url, p in posts if "forecast" in url}
    comments = [p for url, p in posts if "comments" in url]
    assert set(forecasts) == {101, 102, 103, 104}
    assert len(comments) == 4 and all(c["is_private"] for c in comments)
    assert forecasts[101]["probability_yes"] == 0.37
    options = forecasts[102]["probability_yes_per_category"]
    assert abs(options["Red"] - 0.7) < 0.01 and abs(sum(options.values()) - 1) < 1e-6, options
    cdf = forecasts[103]["continuous_cdf"]
    assert len(cdf) == 201 and cdf[0] == 0 and 0.45 < cdf[100] < 0.55 and cdf == sorted(cdf)
    assert len(forecasts[104]["continuous_cdf"]) == 201

    # Nothing about the forecast reaches the public log.
    assert "SECRET" not in out and "0.37" not in out and "Red" not in out

    # Requests: no settings the new models reject, and a paused search resumes correctly.
    assert not any({"temperature", "tool_choice", "top_p"} & set(r) for r in requests_seen)
    resumed = [r for r in requests_seen if "sonnet" in r["model"] and len(r["messages"]) == 2]
    assert len(resumed) == 4 and all(r["container"] == "cont_1" for r in resumed)
    opus = [r for r in requests_seen if "opus" in r["model"]]
    assert len(opus) == 4 * b.FORECASTS
    assert all("SECRET research report" in r["messages"][0]["content"] for r in opus)
    assert not any("Let me search" in r["messages"][0]["content"] for r in opus)

    # Number and date questions ask for the tails.
    tails = [p for p in (r["messages"][0]["content"] for r in opus) if "Percentile 99:" in p]
    assert len(tails) == 2 * b.FORECASTS and all(
        f"Percentile {n}: " in p for p in tails for n in b.PERCENTILES)

    # Cost: 2 research steps, then per forecast 1 call + 2 parses, worked out by hand.
    research, forecast, parse = 2 * (0.02 + 0.01 + 0.02), b.FORECASTS * (0.04 + 0.02), 2 * b.FORECASTS * (0.001 + 0.0005)
    assert abs(rows[0]["usd"] - (research + forecast + parse)) < 0.001, rows[0]["usd"]

    # Practice on closed questions prints the reasoning and posts nothing.
    failures, _, out = run_once(closed=True)
    assert failures == 0 and not posts and out.count("=====") == 3 and "SECRET reasoning" in out

    # A question that hits its cap stops, posts nothing, and is reported.
    with patch.object(b, "MAX_USD_PER_QUESTION", 0.04):
        failures, rows, _ = run_once()
    assert failures == 4 and not posts and max(r["usd"] for r in rows) < 0.051  # one step, then stopped
    assert "HardLimitExceededError" in rows[0]["error"]

    # Out of credit: fails loudly with the reason.
    broke = True
    real_sleep = asyncio.sleep
    with patch("asyncio.sleep", lambda *_: real_sleep(0)):  # skip the waits between retries
        failures, rows, _ = run_once()
    assert failures == 4 and not posts and "credit balance" in rows[0]["error"], rows
    print("ALL CHECKS PASSED")
