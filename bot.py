"""
Claude-only Metaculus bot. Reuses the official template (main.py) for prompts, parsing and
posting; this file swaps in Claude for research and forecasts, tracks cost, and caps spend.

    python bot.py bot-testing-area --limit 3     # unscored practice area
    python bot.py spring-futureeval-2027 minibench

    python bot.py minibench --closed --limit 20  # practice on closed questions, never posts

Prints no forecasts or reasoning, except with --closed: Actions logs on a public repo are visible to everyone.
"""

import argparse
import asyncio
import json
import logging
import os
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone

import anthropic
import requests

from main import SpringTemplateBot2027
from forecasting_tools import (
    ApiFilter,
    ForecastReport,
    GeneralLlm,
    MetaculusClient,
    clean_indents,
)
from forecasting_tools.ai_models.ai_utils.response_types import TextTokenCostResponse
from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import (
    MonetaryCostManager,
)
from forecasting_tools.helpers import metaculus_client as metaculus_library

RESEARCH_MODEL, RESEARCH_EFFORT, MAX_SEARCHES, MAX_FETCHES = "claude-sonnet-5-6", "medium", 10, 8
FORECAST_MODEL, FORECAST_EFFORT, FORECASTS = "claude-opus-5-6", "medium", 2
PARSER_MODEL = "claude-haiku-5-5"
MAX_USD_PER_QUESTION = 1.50
MAX_USD_PER_RUN = 15.00
MAX_USD_PER_PRACTICE = 22.00  # enough for a full MiniBench round of closed questions
QUESTIONS_AT_ONCE = 3

# $ per million tokens: input, output, cache read. Cache writes cost 1.25x input.
PRICES = {
    "claude-opus-5-6": (4, 20, 0.20),
    "claude-sonnet-5-6": (2, 10, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
USD_PER_SEARCH = 0.01

# The template asks for percentiles 10-90 only, and the library spreads the outer 10% on each side
# evenly out to the question's bounds, which wastes score. So ask for the tails and middle too.
PERCENTILES = (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99)


def ask_for_tails(prompt: str) -> str:
    lines, count = re.subn(
        r"(?m)^( *)Percentile 10: (\S+) (\(.*\))\n(?: *Percentile \d+: .*\n)*? *Percentile 90: \S+ (\(.*\))$",
        lambda m: "\n".join(
            f"{m[1]}Percentile {p}: {m[2]}" + {1: f" {m[3]}", 99: f" {m[4]}"}.get(p, "")
            for p in PERCENTILES
        ),
        prompt,
    )
    assert count == 1, "the template's percentile list changed"
    return lines


def usd(model: str, usage) -> float:
    price_in, price_out, price_cached = PRICES[model]
    tokens = (
        usage.input_tokens * price_in
        + (usage.cache_creation_input_tokens or 0) * price_in * 1.25
        + (usage.cache_read_input_tokens or 0) * price_cached
        + usage.output_tokens * price_out
    )
    searches = usage.server_tool_use.web_search_requests if usage.server_tool_use else 0
    return tokens / 1e6 + searches * USD_PER_SEARCH


class ClaudeLlm(GeneralLlm):
    """GeneralLlm that calls the Anthropic SDK directly instead of going through litellm."""

    client: anthropic.AsyncAnthropic  # set in run()

    def __init__(self, model: str, effort: str, tools: list[dict] | None = None):
        super().__init__(model=model, allowed_tries=2)
        self.request = {
            "model": model,
            "max_tokens": 32000,
            "output_config": {"effort": effort},
        }
        if tools:
            self.request |= {"tools": tools, "cache_control": {"type": "ephemeral"}}
        if "haiku" not in model:  # if a safety filter declines, an older model answers instead
            self.request |= {
                "fallbacks": "default",
                "betas": ["server-side-fallback-2026-07-01"],
            }

    async def _mockable_direct_call_to_model(self, prompt) -> TextTokenCostResponse:
        messages = [{"role": "user", "content": prompt}]
        extra, cost, tokens_in, tokens_out = {}, 0.0, 0, 0
        for _ in range(5):  # a long search turn can pause and need resuming
            MonetaryCostManager.raise_error_if_limit_would_be_reached()
            async with asyncio.timeout(900):
                async with self.client.beta.messages.stream(
                    messages=messages, **self.request, **extra
                ) as stream:
                    reply = await stream.get_final_message()
            step_cost = usd(self.model, reply.usage)
            MonetaryCostManager.increase_current_usage_in_parent_managers(step_cost)
            cost += step_cost
            tokens_in += reply.usage.input_tokens
            tokens_out += reply.usage.output_tokens
            if reply.stop_reason != "pause_turn":
                break
            messages.append({"role": "assistant", "content": reply.content})
            if reply.container:
                extra = {"container": reply.container.id}

        # Keep only the text after the last tool call; earlier text is "let me search..." chatter.
        text = ""
        for block in reply.content:
            if block.type == "text":
                text += block.text
            elif block.type not in ("thinking", "redacted_thinking"):
                text = ""
        if reply.stop_reason != "end_turn" or not text.strip():
            raise RuntimeError(f"{self.model} stopped with {reply.stop_reason}")
        return TextTokenCostResponse(
            data=text,
            prompt_tokens_used=tokens_in,
            completion_tokens_used=tokens_out,
            total_tokens_used=tokens_in + tokens_out,
            model=self.model,
            cost=cost,
        )


class ClaudeBot(SpringTemplateBot2027):
    def __init__(self, **kwargs):
        # Metaculus is blocked so research can't pick up other people's forecasts.
        web = {"blocked_domains": ["metaculus.com"]}
        search = {"type": "web_search_20260318", "name": "web_search", "max_uses": MAX_SEARCHES}
        fetch = {
            "type": "web_fetch_20260318",
            "name": "web_fetch",
            "max_uses": MAX_FETCHES,
            "max_content_tokens": 15000,
        }
        parser = ClaudeLlm(PARSER_MODEL, "low")
        super().__init__(
            predictions_per_research_report=FORECASTS,
            enable_summarize_research=False,
            skip_previously_forecasted_questions=True,
            extra_metadata_in_explanation=True,
            llms={
                "default": ClaudeLlm(FORECAST_MODEL, FORECAST_EFFORT),
                "researcher": ClaudeLlm(
                    RESEARCH_MODEL, RESEARCH_EFFORT, [search | web, fetch | web]
                ),
                "parser": parser,
                "summarizer": parser,  # unused; set so the library doesn't pick its own
            },
            **kwargs,
        )
        self._slots = asyncio.Semaphore(QUESTIONS_AT_ONCE)
        self.costs: dict[int, float] = {}

    async def _run_individual_question(self, question) -> ForecastReport:
        async with self._slots:
            with MonetaryCostManager(MAX_USD_PER_QUESTION) as spent:
                try:
                    return await super()._run_individual_question(question)
                finally:
                    self.costs[question.id_of_question] = spent.current_usage

    def _create_resolved_question_parsing_message(self) -> str:
        # The template rejects forecasts that say the outcome is already known. That would miss the
        # question and pay for research again on every run, so post the forecast instead.
        return ""

    async def _numeric_prompt_to_forecast(self, question, prompt):
        return await super()._numeric_prompt_to_forecast(question, ask_for_tails(prompt))

    async def _date_prompt_to_forecast(self, question, prompt):
        return await super()._date_prompt_to_forecast(question, ask_for_tails(prompt))

    async def run_research(self, question) -> str:
        return await self.get_llm("researcher", "llm").invoke(
            clean_indents(
                f"""
                Research this forecasting question for a forecaster who will only see your report.

                Question: {question.question_text}

                Background: {question.background_info}

                Resolution criteria: {question.resolution_criteria}

                Fine print: {question.fine_print}

                Today is {datetime.now(timezone.utc):%Y-%m-%d}. The question resolves by {question.scheduled_resolution_time}.

                If the criteria name a data source or link, check it first. Then find, where it applies:
                1. The current status or latest value, with its exact date.
                2. For a number or date: recent values with dates, and how much it usually moves over a period as long as the time left.
                3. The base rate: how often this kind of thing has happened over a similar period.
                4. Scheduled events before resolution that could change the outcome.
                5. Betting odds, prediction markets, official or expert forecasts on this or a close question.
                6. Any detail in the criteria or fine print that could make it resolve differently than expected.

                You have at most {MAX_SEARCHES} searches and {MAX_FETCHES} page fetches in total, and no more after that.
                Search in small batches, most important facts first: 1, then 2 and 3, then 5. Fetch the
                primary source rather than relying on search excerpts. Keep 2 searches for the biggest gap
                left at the end. Stop early once these are answered. Keep each tool output small.
                Report under 700 words: facts with dates and source names. Say what you could not find, and
                mark anything uncertain. Do not give your own probability.
                """
            )
        )


def describe(error: BaseException) -> str:
    """Error types, plus messages only from API errors: other messages can quote a forecast."""
    if isinstance(error, BaseExceptionGroup):
        return "; ".join(sorted({describe(e) for e in error.exceptions}))
    if isinstance(error, (anthropic.APIError, requests.RequestException)):
        return f"{type(error).__name__}: {re.sub(r'Url: [^ ]+ ', '', str(error))[:200]}"
    if error.__cause__:
        return describe(error.__cause__)
    return type(error).__name__


async def summarize(tournament: str, client: MetaculusClient) -> str:
    """Counts for the tournament's 100 newest questions, to catch missed ones. Free."""
    try:
        questions = await client.get_questions_matching_filter(
            ApiFilter(allowed_tournaments=[tournament], group_question_mode="unpack_subquestions")
        )
    except Exception as error:
        return f"no summary, {describe(error)}"
    states = Counter(q.state.value if q.state else "unknown" for q in questions)
    missed = sum(
        not q.already_forecasted for q in questions if q.state and q.state.value in ("closed", "resolved")
    )
    blind = sum(
        not q.resolution_criteria for q in questions if q.state and q.state.value == "open"
    )
    opened = max((str(q.open_time) for q in questions if q.open_time), default="never")
    return f"{dict(states)}, {missed} ended without a forecast, {blind} open without criteria, latest open time {opened}"


async def practice(tournament: str, limit: int, bot: ClaudeBot) -> int:
    """Forecast a random sample of closed, unresolved questions and print everything."""
    assert not bot.publish_reports_to_metaculus, "practice must never post"
    async with anthropic.AsyncAnthropic(max_retries=5) as ClaudeLlm.client:
        with MonetaryCostManager(MAX_USD_PER_PRACTICE) as spent:
            questions = await bot.metaculus_client.get_questions_matching_filter(
                ApiFilter(allowed_tournaments=[tournament], allowed_statuses=["closed"])
            )
            random.Random(0).shuffle(questions)
            questions = questions[:limit]
            results = await bot.forecast_questions(questions, return_exceptions=True)
            for question, result in zip(questions, results):
                failed = isinstance(result, BaseException)
                print(f"\n===== {question.page_url} {type(question).__name__}")
                print(describe(result) if failed else result.explanation)
            print(f"Run cost ${spent.current_usage:.2f}")
    return sum(isinstance(r, BaseException) for r in results)


async def run(tournaments: list[str], limit: int | None, bot: ClaudeBot) -> int:
    """Forecast on every open, unforecasted question. Returns the number of failures."""
    failures = 0
    async with anthropic.AsyncAnthropic(max_retries=5) as ClaudeLlm.client:
        with MonetaryCostManager(MAX_USD_PER_RUN) as spent:
            for tournament in tournaments:  # most important first
                try:
                    questions = bot.metaculus_client.get_all_open_questions_from_tournament(
                        tournament
                    )
                except Exception as error:
                    print(f"FAILED to load {tournament}: {describe(error)}")
                    failures += 1
                    continue
                todo = [q for q in questions if not q.already_forecasted]
                todo.sort(key=lambda q: str(q.close_time or "9999"))  # closing soonest first
                print(f"{tournament}: {len(questions)} open, {len(todo)} to forecast")
                print(f"{tournament} newest: {await summarize(tournament, bot.metaculus_client)}")
                todo = todo[:limit]
                results = await bot.forecast_questions(todo, return_exceptions=True)
                for question, result in zip(todo, results):
                    failed = isinstance(result, BaseException)
                    failures += failed
                    row = {
                        "time": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ}",
                        "tournament": tournament,
                        "url": question.page_url,
                        "type": type(question).__name__,
                        "closes": str(question.close_time),
                        "usd": round(bot.costs.get(question.id_of_question, 0), 3),
                        "ok": not failed,
                        "forecasts_failed": 0 if failed else len(result.errors),
                        "error": describe(result) if failed else None,
                    }
                    print("ROW", json.dumps(row))
            print(f"Run cost ${spent.current_usage:.2f}, {failures} failure(s)")
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tournaments", nargs="+", help="tournament slugs, most important first")
    parser.add_argument("--limit", type=int, help="max questions per tournament")
    parser.add_argument("--dry-run", action="store_true", help="forecast but don't post")
    parser.add_argument("--closed", action="store_true", help="practice on closed questions")
    args = parser.parse_args()

    # LOG_LEVEL=INFO shows forecasts and reasoning. Only use it on your own computer.
    logging.disable(logging.NOTSET if os.getenv("LOG_LEVEL") else logging.CRITICAL)
    logging.basicConfig(level=os.getenv("LOG_LEVEL") or "CRITICAL")
    # The library only warns when it can't read a question, which would be a silent miss.
    metaculus_library.logger.warning = lambda message, *_: print("WARNING", str(message)[:300])

    missing = [k for k in ("METACULUS_TOKEN", "ANTHROPIC_API_KEY") if not os.getenv(k)]
    if missing:
        sys.exit(f"Missing: {', '.join(missing)}")
    bot = ClaudeBot(
        publish_reports_to_metaculus=not (args.dry_run or args.closed),
        metaculus_client=MetaculusClient(),
    )
    if args.closed:
        sys.exit(1 if asyncio.run(practice(args.tournaments[0], args.limit or 5, bot)) else 0)
    sys.exit(1 if asyncio.run(run(args.tournaments, args.limit, bot)) else 0)
