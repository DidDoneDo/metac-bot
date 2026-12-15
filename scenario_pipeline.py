"""
Superforecaster scenario pipeline (Claude only).

One Claude model works through 11 steps, in order, in a single conversation:

  1. Fetch all the information about the question          (code, no LLM)
  2. Analyse resolution criteria                           (LLM)
  3. Outline scenarios (MECE, <= 6)                        (LLM)
  4. Base rate for each scenario (historical data only)    (LLM + web search)
  5. Indicators and key drivers for each scenario          (LLM)
  6. Search the web for current evidence                   (LLM + web search)
  7. Bayesian update of each scenario's base rate          (LLM)
  8. Consolidate scenarios into a forecast                 (LLM)
  9. Devil's advocate against yourself                     (LLM)
 10. Compare with similar questions on other platforms     (LLM + web search)
 11. Final forecast in the format the parser expects       (LLM)

Each step is a separate user turn, so the model must finish one step before
it sees the next one (the sequential separation is the debiasing mechanism:
base rates are set before any current evidence is looked at).

All calls go through OpenRouter (Chat Completions API). Web search uses
OpenRouter's server-side `openrouter:web_search` tool: OpenRouter runs the
searches inside one request, so no extra search API key is needed. Raw search
results are dropped from the conversation after each step (only Claude's
written output, plus the list of cited URLs, is kept) to keep the context small.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Configuration (override with environment variables prefixed BOT_)
# ----------------------------------------------------------------------------

# OpenRouter model slug. Used for every step and for parsing the final answer.
CLAUDE_MODEL = os.getenv("BOT_CLAUDE_MODEL", "anthropic/claude-opus-5.5")
OPENROUTER_BASE_URL = os.getenv("BOT_OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
REQUEST_TIMEOUT_SECONDS = float(os.getenv("BOT_REQUEST_TIMEOUT_SECONDS", "1200"))


def _optional_float(name: str) -> float | None:
    val = os.getenv(name)
    return float(val) if val not in (None, "") else None


@dataclass
class PipelineSettings:
    """How hard (and how expensively) the pipeline works on one question."""

    model: str = CLAUDE_MODEL
    # OpenRouter reasoning effort: none | minimal | low | medium | high | xhigh | max.
    effort: str = "high"
    # Max output tokens per step. On OpenRouter, Claude's thinking budget is a share of this
    # (80% at "high"). OpenRouter also needs your balance to cover this many output tokens
    # before each call starts.
    max_tokens: int = 64000
    searches_base_rates: int = 10  # step 4
    searches_evidence: int = 20  # step 6
    searches_platforms: int = 6  # step 10
    # openrouter:web_search engine: auto (Claude's native search), native, exa, parallel, ...
    search_engine: str = "auto"
    search_max_results: int = 8
    # Stop the pipeline (no forecast posted) once the question has cost this much, in USD,
    # as reported by OpenRouter. None = no cap.
    max_cost_usd: float | None = None
    # Prompt caching: later steps re-read the conversation at 0.1x the input price.
    prompt_caching: bool = True

    @classmethod
    def from_env(cls) -> "PipelineSettings":
        """Full-strength settings for tournaments. Each field can be overridden with BOT_*."""
        return cls(
            effort=os.getenv("BOT_CLAUDE_EFFORT", "high"),
            max_tokens=int(os.getenv("BOT_CLAUDE_MAX_TOKENS", "64000")),
            searches_base_rates=int(os.getenv("BOT_SEARCHES_BASE_RATES", "10")),
            searches_evidence=int(os.getenv("BOT_SEARCHES_EVIDENCE", "20")),
            searches_platforms=int(os.getenv("BOT_SEARCHES_PLATFORMS", "6")),
            search_engine=os.getenv("BOT_WEB_SEARCH_ENGINE", "auto"),
            search_max_results=int(os.getenv("BOT_WEB_SEARCH_MAX_RESULTS", "8")),
            max_cost_usd=_optional_float("BOT_MAX_COST_PER_QUESTION"),
        )

    @classmethod
    def cheap_test(cls) -> "PipelineSettings":
        """Same 11 steps, scaled down so one test question costs well under $1."""
        return cls(
            effort=os.getenv("BOT_TEST_EFFORT", "none"),
            max_tokens=int(os.getenv("BOT_TEST_MAX_TOKENS", "8000")),
            searches_base_rates=2,
            searches_evidence=4,
            searches_platforms=2,
            search_engine=os.getenv("BOT_WEB_SEARCH_ENGINE", "auto"),
            search_max_results=3,
            max_cost_usd=float(os.getenv("BOT_TEST_MAX_COST", "0.80")),
        )


class BudgetExceededError(RuntimeError):
    pass


SYSTEM_PROMPT = """\
You are a calibrated superforecaster working for a forecasting bot on Metaculus.
Your job is to estimate the probability that the question's resolution criteria will be met
within the question's timeframe.

You will be walked through a fixed sequence of steps, one per message. Rules:
- Do ONLY the step you are asked to do. Do not jump ahead (e.g. do not look at current news
  while computing base rates, do not give a final number before you are asked).
- Complete each step fully. Never shorten, merge or skip required parts for brevity.
- Show your work: list cases, sources, likelihood ratios and calculations explicitly.
- Write in concise prose, bullet points and tables. Cut adjectives, not analysis.
- Do not ask questions back. Nobody will answer: make the best call and state your assumption.
- Today's date is {today}. Your training data has a cutoff; anything that may have changed
  since then must come from the web search tool, not from memory.
"""


# ----------------------------------------------------------------------------
# Step prompts (adapted from the superforecasting skill)
# ----------------------------------------------------------------------------

STEP_2_RESOLUTION = """\
# STEP 2 of 11: Resolution criteria analysis

Read the resolution criteria extremely carefully.

- What exactly must happen for this question to resolve {positive_outcome}?
- Is there genuine ambiguity in the criteria? Many well-drafted questions are precise enough
  that the resolution path is clear. Do not manufacture ambiguity where none exists.
- Only apply interpretation probability weighting when the criteria contain real, material
  ambiguity: a key term is undefined, the resolution source is contested, or two plausible
  readings would produce substantially different probabilities. If the criteria are clear,
  say so and move on.
- When genuine ambiguity exists, use common sense and Metaculus's historical resolution
  practice to estimate the probability of each interpretation. Carry these weights forward.
- Flag genuine edge cases: partial resolution, retroactive resolution, source disputes,
  annulment conditions.
- State how much time is left until the question closes and resolves, and what the status quo
  outcome is if nothing changes.

Output: a crisp summary of the resolution criteria. If clear, say so. If genuinely ambiguous,
list the interpretations with probability weights.
"""

STEP_3_SCENARIOS = """\
# STEP 3 of 11: Scenario decomposition

Map the universe of scenarios under which the question could resolve, across all outcomes.

- Think exhaustively. Use Fermi-style decomposition to list distinct causal pathways to
  resolution. Example: "Leader X out of office by date Y" -> natural death, medical
  incapacitation, assassination, coup, voluntary resignation, legal removal, foreign military
  action, stays in office.
- Include scenarios where resolution is ambiguous or contested, if they matter (link them to
  the interpretation weights from Step 2).
- Do not over-split. If two scenarios are not meaningfully different, merge them.
- Use at most 6 scenarios. Fewer is fine if there are genuinely fewer causal paths, but do not
  merge clearly distinct cases.
- {scenario_label_instruction}

Scenarios must be mutually exclusive and collectively exhaustive (MECE):
- Mutually exclusive: no possible future falls into two scenarios at once. Define boundaries
  so they don't overlap.
- Collectively exhaustive: every possible future is covered. Check: "what happens if none of my
  scenarios occur?" If the answer is "something I didn't list", add a scenario.

Output: a numbered list of scenarios, each with a one-line description and its outcome label.
Then state explicitly: "These scenarios are MECE: every possible outcome falls into exactly one
scenario."
"""

STEP_4_BASE_RATES = """\
# STEP 4 of 11: Reference classes and base rates (historical data ONLY)

Compute a SEPARATE base rate for EACH scenario from Step 3. Do not skip any scenario and do not
aggregate scenarios into one base rate.

CRITICAL: use ONLY historical data in this step. Do not look at current news or the current
situation of this specific question. You may use the web search tool, but only to find
historical data, datasets and academic literature for reference classes.

For each scenario:

4a. Select 2-4 reference classes at different levels of specificity:
- Broad class: large sample, lower relevance.
- Moderate class: decent sample, higher relevance.
- Narrow class: highest relevance, small sample.
Define classes by causally relevant features, not superficial similarity. Choose the class
before you know what rate it gives. Aim for 10-20+ cases; below 10 the rate is noisy.
Weight recent decades more heavily; if recent rates differ from the full history, prefer the
recent rate or explain why they diverge.

4b. Compute base rates. Prefer academic databases and literature (search for them); otherwise do
a systematic historical count and LIST THE CASES. Scale every rate to the question's timeframe.
Look actively for "dogs that didn't bark": cases where the outcome did not happen.

4c. Triangulate. Weight classes (high: causally relevant, 20+ cases, recent; medium: somewhat
relevant, 10-20 cases or older; low: loose analogy, <10 cases). State the weights and why.

Use exactly this format for each scenario:

SCENARIO n: [name]
  Reference classes: [list with sample sizes]
  Base rates: [rate per class, with the listed cases]
  Triangulated base rate: X%

4d. Enforce the exhaustive partition. Base rates must sum to EXACTLY 100%.
- Sum < 100%: you are missing a scenario or under-counting; fix it, no hand-waving.
- Sum > 100%: scenarios overlap; redefine boundaries or merge, then recompute.
- Genuine overlap you cannot remove: estimate P(A and B) and subtract it explicitly.

End with this table (the total must be 100%):

| Scenario | Outcome | Base Rate |
|----------|---------|-----------|
| ...      | ...     | ...       |
| **TOTAL**|         | **100%**  |
"""

STEP_5_INDICATORS = """\
# STEP 5 of 11: Indicators and key drivers

For EACH scenario, before searching for any news, list:
- Key drivers: the causal factors that would push this scenario to happen or not.
- Leading indicators: concrete, observable signals you would expect to see by now
  (today is {today}) if this scenario were unfolding.
- Conspicuous absences: signals whose ABSENCE would count as evidence against this scenario.
- 2-4 specific web search queries you will run to check these indicators (named actors,
  institutions, official sources, regional press, data releases).

Do not search yet and do not change any probabilities in this step.
"""

STEP_6_SEARCH = """\
# STEP 6 of 11: Search the web for current evidence

Now use the web search tool aggressively to check the indicators from Step 5.
- Search SEPARATELY for evidence on each scenario. Use the queries you planned and add more as
  needed: direct queries, named actors, related events, official statements, data releases,
  expert and analyst assessments, regional-language press where relevant.
- Prefer primary and recent sources. Note the publication date of every source.
- Look for evidence against your current leaning as hard as evidence for it.
- Check whether the question has ALREADY effectively resolved or whether the status quo has
  changed.

Output, per scenario: a list of evidence items, each with source name, date, URL, a one-line
summary, and a quality rating (high / medium / low). Also list the expected indicators you
searched for and did NOT find. Do not update probabilities yet.
"""

STEP_7_BAYES = """\
# STEP 7 of 11: Bayesian updating, per scenario

Update EACH scenario's base rate separately with the evidence from Step 6. The same evidence can
weigh very differently for different scenarios; treat each scenario as its own mini-forecast.

Likelihood-ratio guide, for THIS specific scenario:
- Strong evidence for: x2 to x5
- Weak evidence for: x1.2 to x1.5
- Neutral: no change
- Weak evidence against: x0.5 to x0.8
- Strong evidence against: x0.1 to x0.3

Rules:
- Apply updates incrementally; avoid radical swings unless evidence is overwhelming.
- Distinguish signal from noise; discount low-quality sources.
- Absence of expected signals is evidence.
- Do not inflate a probability by compounding many weak signals that share one cause.
- When evidence is thin, stay close to the base rate.
- Use odds when a probability would exceed 100% after multiplying, or say how you capped it.

Use exactly this format for each scenario:

SCENARIO n: [name]
  Base rate: X%
  Key evidence FOR this scenario: [list with likelihood ratios]
  Key evidence AGAINST this scenario: [list with likelihood ratios]
  Calculation: X% x [ratios] = Y%
  Updated probability: Y%
"""

STEP_8_CONSOLIDATE = """\
# STEP 8 of 11: Consolidate the scenarios into a forecast

8a. Post-update partition check. The updated probabilities from Step 7 must sum to 100%.
Produce this table:

| Scenario | Outcome | Post-Update Probability |
|----------|---------|-------------------------|
| ...      | ...     | ...                     |
| **TOTAL**|         | **100%**                |

If the total is not 100%, normalize: multiply each probability by (100 / actual total) and show
the calculation.

8b. Apply the interpretation weights from Step 2, if any (show the calculation).

8c. {consolidation_instruction}
"""

STEP_9_DEVIL = """\
# STEP 9 of 11: Devil's advocate against yourself

Argue against your own estimates, then adjust.
- For your highest-probability scenarios: what is the strongest case that you are
  overestimating them?
- For your lowest-probability scenarios: what is the strongest case that you are
  underestimating them?
- Check for: availability bias, neglect of base rates, motivated reasoning, anchoring on the
  status quo too much or too little, and conflating "the situation resolving" with "the
  resolution criteria being met".
- Adjust where challenges land. If a challenge is compelling, move the number; if not, say why.
  Keep adjustments incremental unless a genuine flaw was exposed.

Output: 3-5 challenges, which ones changed your estimates, the revised per-scenario
probabilities in a partition table that sums to exactly 100% (normalize if needed), and the
revised overall forecast.
"""

STEP_10_PLATFORMS = """\
# STEP 10 of 11: Compare with similar questions on other platforms

Use the web search tool to find forecasts for the same or closely related questions on:
Metaculus (other questions on the same topic), Good Judgment Open / Good Judgment,
Polymarket, Kalshi, Manifold, INFER, and any expert or model forecasts.

For each match found, give: platform, question title, URL, current forecast, date seen, and
liquidity or number of forecasters if available. Then:
- Compare resolution criteria CAREFULLY. A superficially similar question may resolve under
  different conditions (different date, threshold, source). Adjust for these differences
  before comparing numbers.
- Weighting: prioritize Metaculus, then Good Judgment. Treat Polymarket and other markets with
  caution, especially if liquidity is low, the topic is in the headlines, or the price is
  volatile (swinging back and forth, not just drifting).
- Divergence handling:
  - Small (< ~5-8 points): note it briefly, no action required.
  - Moderate (~8-20 points): re-examine your reasoning. Did you miss or overweight a factor?
    Could the platform be reacting to something you did not find?
  - Large (> ~20 points): treat it as a serious flag. Re-check evidence and reference classes
    and look for blind spots.
- Divergence is not proof you are wrong, but it raises the burden of proof. You may keep your
  estimate only if you can say specifically and concretely why, with strong evidence.
- If you find no comparable questions, say so plainly. Do not invent platform numbers.

Output: the comparison table, your divergence analysis, and your adjusted forecast if any.
"""

STEP_11_FINAL = """\
# STEP 11 of 11: Final forecast

Give your final forecast, taking into account Steps 8-10. First write a short summary
(3-6 bullets) of the main reasons for the number: the base-rate anchor, the evidence that moved
it most, the devil's advocate adjustments and the platform comparison.

{final_format_instruction}
"""


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------


@dataclass
class StepResult:
    number: int
    title: str
    text: str
    searches: int = 0


@dataclass
class PipelineResult:
    steps: list[StepResult] = field(default_factory=list)
    cost_usd: float = 0.0

    @property
    def final_text(self) -> str:
        return self.steps[-1].text if self.steps else ""

    def as_markdown(self) -> str:
        parts = []
        for s in self.steps:
            header = f"## Step {s.number}: {s.title}"
            if s.searches:
                header += f" ({s.searches} web searches)"
            parts.append(f"{header}\n\n{s.text.strip()}")
        if self.cost_usd:
            parts.append(f"_OpenRouter cost of this forecast: ${self.cost_usd:.2f}_")
        return "\n\n".join(parts)


class ScenarioPipeline:
    """Runs the 11-step process for one question with one Claude model via OpenRouter."""

    def __init__(
        self,
        settings: PipelineSettings | None = None,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.settings = settings or PipelineSettings.from_env()
        self.client = client or AsyncOpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=os.getenv("OPENROUTER_API_KEY"),
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=3,
        )
        self._use_reasoning = self.settings.effort.lower() not in ("", "none", "off")
        self.cost_usd = 0.0

    async def run(
        self,
        dossier: str,
        positive_outcome: str,
        scenario_label_instruction: str,
        consolidation_instruction: str,
        final_format_instruction: str,
    ) -> PipelineResult:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT.format(today=today)}
        ]
        result = PipelineResult()

        # Step 1 is done in code: the dossier is the full question information.
        result.steps.append(StepResult(1, "Question information", dossier))
        first_message_prefix = (
            "# STEP 1 of 11: Question information\n\n"
            "Here is everything known about the question from Metaculus. "
            "Read it carefully; you will need all of it.\n\n"
            f"{dossier}\n\n---\n\n"
        )

        steps = [
            (2, "Resolution criteria analysis",
             STEP_2_RESOLUTION.format(positive_outcome=positive_outcome), 0),
            (3, "Scenarios",
             STEP_3_SCENARIOS.format(scenario_label_instruction=scenario_label_instruction), 0),
            (4, "Base rates per scenario", STEP_4_BASE_RATES, self.settings.searches_base_rates),
            (5, "Indicators and key drivers", STEP_5_INDICATORS.format(today=today), 0),
            (6, "Web search for evidence", STEP_6_SEARCH, self.settings.searches_evidence),
            (7, "Bayesian update per scenario", STEP_7_BAYES, 0),
            (8, "Consolidation",
             STEP_8_CONSOLIDATE.format(consolidation_instruction=consolidation_instruction), 0),
            (9, "Devil's advocate", STEP_9_DEVIL, 0),
            (10, "Comparison with other platforms", STEP_10_PLATFORMS, self.settings.searches_platforms),
            (11, "Final forecast",
             STEP_11_FINAL.format(final_format_instruction=final_format_instruction), 0),
        ]

        for i, (number, title, prompt, max_searches) in enumerate(steps):
            cap = self.settings.max_cost_usd
            if cap is not None and self.cost_usd >= cap:
                raise BudgetExceededError(
                    f"Stopped before step {number}: this question already cost "
                    f"${self.cost_usd:.2f}, cap is ${cap:.2f}. No forecast posted."
                )
            user_text = (first_message_prefix + prompt) if i == 0 else prompt
            messages.append({"role": "user", "content": user_text})
            text, n_searches = await self._run_step(messages, max_searches)
            if not text.strip():
                raise RuntimeError(f"Claude returned no text for step {number} ({title})")
            # Keep only Claude's written output in the history (no raw search results).
            messages.append({"role": "assistant", "content": text})
            result.steps.append(StepResult(number, title, text, n_searches))
            logger.info(
                f"Step {number} done ({title}), {n_searches} searches, "
                f"question cost so far ${self.cost_usd:.3f}"
            )

        result.cost_usd = self.cost_usd
        return result

    async def _run_step(self, messages: list[dict], max_searches: int) -> tuple[str, int]:
        """Run one step. Returns (text, number of web searches)."""
        st = self.settings
        kwargs: dict = dict(
            model=st.model,
            messages=messages,
            max_tokens=st.max_tokens,
        )
        extra_body: dict = {}
        if self._use_reasoning:
            extra_body["reasoning"] = {"effort": st.effort}
        if st.prompt_caching:
            # Automatic caching: OpenRouter puts the breakpoint on the last cacheable block.
            extra_body["cache_control"] = {"type": "ephemeral"}
        if max_searches > 0:
            # Server-side tool: OpenRouter runs the search loop inside this one request.
            kwargs["tools"] = [
                {
                    "type": "openrouter:web_search",
                    "parameters": {
                        "engine": st.search_engine,
                        "max_results": st.search_max_results,
                        "max_uses": max_searches,
                    },
                }
            ]
        if extra_body:
            kwargs["extra_body"] = extra_body

        response = await self.client.chat.completions.create(**kwargs)
        self.cost_usd += _response_cost(response)
        choice = response.choices[0]
        text = choice.message.content or ""
        if choice.finish_reason == "length":
            logger.warning("Step hit max_tokens; output may be truncated")

        # Append the cited URLs so they survive into later steps and the comment.
        urls: list[str] = []
        for ann in getattr(choice.message, "annotations", None) or []:
            cite = getattr(ann, "url_citation", None)
            url = getattr(cite, "url", None) if cite else None
            if url and url not in urls:
                urls.append(url)
        if urls and text.strip():
            text += "\n\nSources cited by web search:\n" + "\n".join(f"- {u}" for u in urls)

        return text, _count_searches(response)


def _usage_field(usage, name: str):
    val = getattr(usage, name, None)
    if val is None:
        val = (getattr(usage, "model_extra", None) or {}).get(name)
    return val


def _response_cost(response) -> float:
    """OpenRouter returns the USD cost of each call in usage.cost."""
    usage = getattr(response, "usage", None)
    if usage is None:
        logger.warning("No usage in response; cannot track cost")
        return 0.0
    cost = _usage_field(usage, "cost")
    if cost is None:
        logger.warning("No usage.cost in response; cost cap may not work")
        return 0.0
    return float(cost)


def _count_searches(response) -> int:
    """Read OpenRouter's usage.server_tool_use_details.web_search_requests, if present."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0
    details = getattr(usage, "server_tool_use_details", None)
    if details is None:
        extra = getattr(usage, "model_extra", None) or {}
        details = extra.get("server_tool_use_details")
    if isinstance(details, dict):
        return int(details.get("web_search_requests") or 0)
    return int(getattr(details, "web_search_requests", 0) or 0)


# ----------------------------------------------------------------------------
# Step 1: build the question dossier (code, no LLM)
# ----------------------------------------------------------------------------


def build_question_dossier(question, extra_lines: list[str] | None = None) -> str:
    """Collect everything Metaculus gives us about the question into one text block."""

    def fmt_time(t) -> str:
        return t.strftime("%Y-%m-%d %H:%M UTC") if t else "unknown"

    api = getattr(question, "api_json", {}) or {}
    q_api = api.get("question", {}) if isinstance(api, dict) else {}
    projects = api.get("projects", {}) if isinstance(api, dict) else {}

    lines = [
        f"Title: {api.get('title') or question.question_text}",
        f"Question: {question.question_text}",
        f"URL: {question.page_url}",
        f"Question type: {question.get_question_type() if hasattr(question, 'get_question_type') else type(question).__name__}",
        f"Today: {datetime.now(timezone.utc).strftime('%Y-%m-%d')}",
        f"Opened: {fmt_time(getattr(question, 'open_time', None))}",
        f"Forecasting closes: {fmt_time(getattr(question, 'close_time', None))}",
        f"Scheduled resolution: {fmt_time(getattr(question, 'scheduled_resolution_time', None))}",
    ]

    group_option = getattr(question, "group_question_option", None)
    if group_option:
        lines.append(f"This is one sub-question of a group; it is about: {group_option}")

    options = getattr(question, "options", None)
    if options:
        lines.append(f"Options: {options}")

    unit = getattr(question, "unit_of_measure", None)
    if unit:
        lines.append(f"Unit: {unit}")
    for attr in ("lower_bound", "upper_bound", "open_lower_bound", "open_upper_bound"):
        if hasattr(question, attr):
            lines.append(f"{attr}: {getattr(question, attr)}")

    try:
        tournaments = [t.get("name") for t in projects.get("tournament", []) if t.get("name")]
        if tournaments:
            lines.append(f"Tournament: {', '.join(tournaments)}")
        categories = [c.get("name") for c in projects.get("category", []) if c.get("name")]
        if categories:
            lines.append(f"Categories: {', '.join(categories)}")
    except Exception:  # API shape can vary; this is optional context
        pass

    n_forecasters = getattr(question, "num_forecasters", None)
    if n_forecasters:
        lines.append(f"Number of forecasters: {n_forecasters}")
    cp = getattr(question, "community_prediction_at_access_time", None)
    if cp is not None:
        lines.append(f"Metaculus community prediction (at access time): {cp:.1%}")

    if extra_lines:
        lines.extend(extra_lines)

    sections = [
        "\n".join(lines),
        f"## Background\n{question.background_info or '(none given)'}",
        f"## Resolution criteria\n{question.resolution_criteria or '(none given)'}",
        f"## Fine print\n{question.fine_print or '(none given)'}",
    ]
    # Anything else in the API payload that the fields above may have missed.
    for key in ("description", "label"):
        val = q_api.get(key)
        if val and val not in (question.background_info, question.question_text):
            sections.append(f"## {key.title()} (from API)\n{val}")
    return "\n\n".join(sections)


def run_sync(coro):
    """Small helper for scripts/tests."""
    return asyncio.run(coro)


if __name__ == "__main__":
    print(json.dumps({"full": PipelineSettings.from_env().__dict__, "test": PipelineSettings.cheap_test().__dict__}))
