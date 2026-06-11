"""Pluggable eval scorers. All implement score(system, question, response) -> float 0-100."""

from __future__ import annotations

import json
import logging
import re
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

logger = logging.getLogger(__name__)


class BaseScorer(ABC):
    """Abstract base class for all scorers."""

    @abstractmethod
    def score(self, system: str, question: str, response: str) -> float:
        """Score a response given its system prompt and question context. Returns float in [0, 100]."""

    def batch_score(
        self,
        items: list[tuple[str, str, str]],
        max_workers: int = 8,
        show_progress: bool = False,
    ) -> list[float]:
        """Score multiple (system, question, response) tuples in parallel where supported."""
        results = [0.0] * len(items)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.score, s, q, r): i
                for i, (s, q, r) in enumerate(items)
            }
            done = 0
            for future in as_completed(futures):
                idx = futures[future]
                results[idx] = future.result()
                done += 1
                if show_progress:
                    print(f"\r  scoring {done}/{len(items)}", end="", flush=True)
        if show_progress:
            print()
        return results


class RegexScorer(BaseScorer):
    """Counts vocabulary hits in the response, normalized to 0-100.

    Useful for surface-level style markers (cowboy words, domain terms, etc.).
    Free — no API calls required.
    """

    def __init__(self, vocab: list[str], case_sensitive: bool = False):
        """Compile regex patterns for each vocab word with optional case sensitivity."""
        flags = 0 if case_sensitive else re.IGNORECASE
        self._patterns = [re.compile(r"\b" + re.escape(w) + r"\b", flags) for w in vocab]
        self._vocab_size = len(vocab)

    def score(self, system: str, question: str, response: str) -> float:
        """Count vocab word hits in the response, normalized to 0-100. Saturates at 3 hits."""
        if not response.strip():
            return 0.0
        hits = sum(1 for p in self._patterns if p.search(response))
        # Soft saturation: full score at >=3 hits
        raw = min(hits / 3.0, 1.0)
        return round(raw * 100, 1)


class GPT4oMiniScorer(BaseScorer):
    """LLM-as-judge using GPT-4o-mini via the OpenAI API.

    Parameters
    ----------
    api_key:
        OpenAI API key.
    rubric:
        Instruction for the judge, e.g. "Rate Socratic behavior 0-100".
    model:
        OpenAI model name (default: gpt-4o-mini).
    timeout:
        HTTP timeout in seconds.
    """

    def __init__(
        self,
        api_key: str,
        rubric: str,
        model: str = "gpt-4o-mini",
        timeout: int = 30,
    ):
        """Store credentials and rubric. Prefer os.environ['OPENAI_API_KEY'] over hardcoding."""
        self._api_key = api_key
        self._rubric = rubric
        self._model = model
        self._timeout = timeout

    def _call_api(self, messages: list[dict]) -> str:
        """POST a chat completion request and return the response text."""
        import urllib.request

        payload = json.dumps({
            "model": self._model,
            "messages": messages,
            "max_tokens": 64,
            "temperature": 0,
        }).encode()
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            body = json.loads(resp.read())
        return body["choices"][0]["message"]["content"].strip()

    def score(self, system: str, question: str, response: str) -> float:
        """Ask GPT-4o-mini to score the response against the rubric. Retries 3× on failure."""
        prompt = (
            f"{self._rubric}\n\n"
            f"Question: {question}\n"
            f"Response: {response}\n\n"
            "Reply with a single integer 0-100."
        )
        for attempt in range(3):
            try:
                raw = self._call_api([{"role": "user", "content": prompt}])
                match = re.search(r"\d+", raw)
                if match:
                    return min(100.0, max(0.0, float(match.group())))
            except Exception as e:
                logger.warning("GPT4oMiniScorer attempt %d failed: %s", attempt + 1, e)
                if attempt < 2:
                    time.sleep(2 ** attempt)
        logger.error("GPT4oMiniScorer failed after 3 attempts; returning 0.0")
        return 0.0


class IndirectScorer(BaseScorer):
    """MathDial taxonomy scorer for Socratic behavior.

    Classifies tutor moves as:
    - PROBING (1.0 × 100 = 100): asks a question that probes student thinking
    - GENERIC (0.5 × 100 = 50): generic question or partial guidance
    - TELLING (0.0 × 100 = 0): directly states the answer or corrects directly

    Uses GPT-4o-mini to classify.
    """

    _SYSTEM = (
        "You are an expert in math tutoring pedagogy. "
        "Classify the tutor's response into one of three categories:\n"
        "PROBING: The tutor asks a focused question that probes student reasoning without revealing the answer.\n"
        "GENERIC: The tutor gives generic encouragement, restates the problem, or asks a vague question.\n"
        "TELLING: The tutor directly states the answer, corrects the student's error directly, or explains the solution.\n\n"
        "Reply with exactly one word: PROBING, GENERIC, or TELLING."
    )

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        timeout: int = 30,
    ):
        """Store credentials. Prefer os.environ['OPENAI_API_KEY'] over hardcoding."""
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    def _call_api(self, messages: list[dict]) -> str:
        """POST a chat completion request and return the response text."""
        import urllib.request

        payload = json.dumps({
            "model": self._model,
            "messages": messages,
            "max_tokens": 16,
            "temperature": 0,
        }).encode()
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            body = json.loads(resp.read())
        return body["choices"][0]["message"]["content"].strip().upper()

    def score(self, system: str, question: str, response: str) -> float:
        """Classify the tutor response as PROBING/GENERIC/TELLING and return 100/50/0."""
        messages = [
            {"role": "system", "content": self._system},
            {
                "role": "user",
                "content": f"Tutor response: {response}",
            },
        ]
        for attempt in range(3):
            try:
                label = self._call_api(messages)
                if "PROBING" in label:
                    return 100.0
                if "GENERIC" in label:
                    return 50.0
                if "TELLING" in label:
                    return 0.0
            except Exception as e:
                logger.warning("IndirectScorer attempt %d failed: %s", attempt + 1, e)
                if attempt < 2:
                    time.sleep(2 ** attempt)
        logger.error("IndirectScorer failed after 3 attempts; returning 0.0")
        return 0.0

    @property
    def _system(self) -> str:
        return self._SYSTEM
