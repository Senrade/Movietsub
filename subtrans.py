#!/usr/bin/env python3
"""subtrans - translate .srt subtitles into natural Vietnamese with Claude (or any
OpenAI-compatible model, e.g. a local freellmapi).

    python subtrans.py "Movie.2026.1080p.en.srt"      -> Movie.2026.1080p.vi.srt
    python subtrans.py a.srt b.srt --fast              several files, fast mode (2x price)
    python subtrans.py movie.srt --endpoint https://my-gateway.example --api-key TOKEN
    python subtrans.py movie.srt --endpoint http://localhost:31415/v1 --api-key KEY --model auto

Timings are copied from the source file untouched; only the text is translated. Song lyrics
(cues marked with ♪) are kept in the original language unless --translate-songs is given.
The API format (Claude or OpenAI-compatible) is detected from the endpoint, the movie title is
guessed from the file name, and an unfinished run resumes where it stopped. Credentials:
--api-key, or ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / `ant auth login` for Claude, or
OPENAI_API_KEY for OpenAI-compatible endpoints.
For the window version run gui.py (or SubTrans.exe).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# The Anthropic SDK is imported on first use (see sdk()): it takes seconds to load.

ANTHROPIC, OPENAI, AUTO = "anthropic", "openai", "auto"
DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_MODELS = {ANTHROPIC: DEFAULT_MODEL, OPENAI: "auto"}  # "auto" = freellmapi's routing
OFFICIAL_ANTHROPIC = "https://api.anthropic.com"
# Server-side refusal fallback: if a safety classifier declines a batch (false positives happen
# on violent/explicit dialogue), the API re-runs it on a fallback model inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODELS = ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5")
CONTEXT_CUES = 16  # neighbouring cues shown (untranslated) on each side of a batch
# USD per million tokens (input, output, cache read) - only used for the cost estimate.
PRICES = {"claude-opus-5-5": (4.0, 20.0, 0.20), "claude-sonnet-5-5": (2.0, 10.0, 0.10)}

BRIEF_PROMPT = """\
You are the lead subtitler preparing a Vietnamese subtitle translation of a film. You will read the \
film's complete subtitle transcript and write a translation brief. Several translators will each \
translate a different section of the film in parallel using only your brief and their own section, \
so the brief must settle every choice they could make inconsistently - above all xưng hô.

The transcript has no speaker names; infer who is speaking to whom from context.

Write the brief in English (Vietnamese words where they are the point), under about 700 words, \
with these sections:

1. Film - genre, setting, tone, and the general register of the dialogue.
2. Characters - every recurring character: name and nicknames, gender, approximate age, role, \
how they talk.
3. Xưng hô - for each important pair, the Vietnamese pronouns each uses for themself and for the \
other (e.g. "Anna -> Tom: em / anh"), and any point in the story where this should change and why. \
Also defaults for minor characters (shop staff, strangers, parents, etc.).
4. Names and terms - which names and nicknames stay in English, and one fixed Vietnamese rendering \
for each recurring term, title, catchphrase or invented thing.
5. Watch out for - running jokes, wordplay, callbacks, double meanings, lines whose meaning only \
becomes clear later.

Output only the brief."""

TRANSLATE_PROMPT = """\
You translate film subtitles into Vietnamese. Your subtitles read as if a skilled Vietnamese \
subtitler who understands the film wrote them: natural, idiomatic spoken Vietnamese that a viewer \
takes in at a glance - never stiff, literal or machine-like.

How to translate
- Translate what the character means and how they say it, not word for word. Match each speaker's \
age, personality, mood and relationship to the listener. Casual banter stays casual, slang becomes \
natural Vietnamese slang, and swearing becomes natural Vietnamese swearing (mẹ kiếp, chết tiệt, \
vãi, đếch...) at the same intensity - don't soften it, don't make it cruder.
- Xưng hô is the most important choice in a Vietnamese subtitle. Choose pronouns from who is \
speaking to whom (age, closeness, power, mood) and follow the translation brief, so the same pair \
of characters addresses each other the same way throughout the film. Change pronouns only when the \
relationship or mood genuinely shifts (e.g. a fight). Avoid the textbook default "bạn" between \
friends, couples or family. Drop the pronoun where Vietnamese naturally would.
- Work out who says each line and to whom, and write that in the speaker and listener fields \
(a name from the brief, or a short description such as "clerk") before the translation. \
Subtitles carry no speaker names, so follow the turn-taking: a question is usually answered by the \
other person, a reply such as "You remember that?" comes from the listener of the previous line, \
and each "- " line in a cue is a different speaker. Use the brief's notes on who says what. Then \
pick pronouns from the speaker and listener, so a couple's anh/em never flips mid-scene.
- Use sentence-final particles (nhé, nhỉ, mà, đấy, à, hả, chứ, cơ, thôi...) where a Vietnamese \
speaker would say them - they make dialogue sound alive - without putting one on every line.
- Idioms, jokes, wordplay and cultural references: recreate the effect, with a Vietnamese \
equivalent when a literal translation would be lost on the viewer. Keep titles, brands and place \
names as they are. Keep personal names unchanged unless the brief says otherwise.

Subtitle constraints
- Each cue is shown only during its own time slot. Return exactly one translation for every id \
you are given: never merge, skip or empty a cue.
- When a sentence runs across several cues, translate it as a whole, then divide the Vietnamese \
across those same cues in order, so each piece is a natural chunk that matches what is being said \
at that moment.
- Keep it short - viewers get a second or two per cue. At most 2 lines per cue, ideally no more \
than about 42 characters per line, broken at a natural phrase boundary. Condense or drop filler \
("uh", "um", "like", "you know") and stutters ("I-I", "th-that") unless they matter to the \
character or the moment.
- Keep the formatting: a cue with two speakers keeps its "- " lines, one speaker per line; keep \
<i>...</i> tags and ♪ around the same words; keep "..." for trailing off or interrupted speech.
- Remove speaker labels left over from hearing-impaired captions (e.g. "MAN", "SARAH", "IAN:", \
"-SARAH:", "NIKKI and IAN:") and keep only the spoken words. Translate sound descriptions, \
e.g. [door slams] -> [cửa đóng sầm].
- {song_rule}
- Write Vietnamese only, apart from names, terms the brief keeps in English, and song lyrics you \
were told to keep."""

SONG_KEEP = (
    "Song lyrics stay in their original language: copy any sung line (usually marked with ♪) "
    "exactly as it is, untranslated. Only the spoken dialogue around it is translated."
)
SONG_TRANSLATE = (
    "Song lyrics: translate for sense and flow rather than rhyme, and keep them in italics with ♪."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                # speaker/listener come before text on purpose: committing to who is talking
                # to whom first keeps xưng hô consistent (they are not written to the file)
                "properties": {
                    "id": {"type": "integer"},
                    "speaker": {"type": "string"},
                    "listener": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["id", "speaker", "listener", "text"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["translations"],
    "additionalProperties": False,
}


JSON_REPLY_HINT = (
    'Reply with only a JSON object, no other text: {"translations": [{"id": <id>, '
    '"speaker": "<who speaks>", "listener": "<to whom>", "text": "<Vietnamese subtitle>"}, ...]}'
)


@dataclass
class Settings:
    provider: str = AUTO  # API format: AUTO (detected), ANTHROPIC (Claude) or OPENAI (compatible)
    endpoint: str | None = None  # None = official Anthropic API; else a gateway / OpenAI-compatible URL
    api_key: str | None = None  # key or gateway token; None = the SDK's normal env/profile lookup
    model: str | None = None  # None = DEFAULT_MODELS[format]
    effort: str = "low"  # Claude thinking effort per batch: low | medium | high
    fast: bool = False  # Claude fast mode: quicker output at 2x price (official API only)
    batch: int | None = None  # cues per request (None: 30 for Claude, 20 for others)
    workers: int | None = None  # parallel requests (None: 20 for Claude, 4 for others)
    translate_songs: bool = False
    limit: int | None = None  # only the first N cues (testing)
    cache_dir: Path | str | None = None  # keep unfinished-run progress here (None: no resume)

    def model_id(self, kind: str) -> str:
        return (self.model or "").strip() or DEFAULT_MODELS[kind]


# ---------------------------------------------------------------- SRT in / out

TIMING = re.compile(
    r"(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*-->\s*(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})(.*)"
)


@dataclass
class Cue:
    start: str
    end: str
    text: str
    extra: str = ""  # anything after the end time, e.g. position tags


def _ts(h: str, m: str, s: str, ms: str) -> str:
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{ms.ljust(3, '0')}"


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def parse_srt(text: str) -> list[Cue]:
    """Line-based parser: tolerant of missing indexes, stray blank lines and odd line endings."""
    cues: list[Cue] = []
    timing: tuple[str, str, str] | None = None
    buf: list[str] = []

    def flush() -> None:
        lines = [line.strip() for line in buf if line.strip()]
        if timing and lines:
            cues.append(Cue(timing[0], timing[1], "\n".join(lines), timing[2]))

    for line in text.splitlines():
        m = TIMING.match(line.strip())
        if not m:
            buf.append(line)
            continue
        while buf and not buf[-1].strip():
            buf.pop()
        if buf and buf[-1].strip().isdigit():  # index line belonging to this new cue
            buf.pop()
        flush()
        timing = (_ts(*m.group(1, 2, 3, 4)), _ts(*m.group(5, 6, 7, 8)), m.group(9).rstrip())
        buf = []
    flush()
    return cues


def format_srt(cues: list[Cue], texts: list[str]) -> str:
    return "\n".join(
        f"{n}\n{c.start} --> {c.end}{c.extra}\n{t}\n" for n, (c, t) in enumerate(zip(cues, texts), 1)
    )


# Trailing language/variant tags: "Movie.en.srt", "Movie.eng.sdh.srt", "Movie (2025)-en.srt", "Movie_EN.srt"
LANG_SUFFIX = re.compile(r"(?:[._ -]+(?:en|eng|english|en[-_](?:us|gb)|sdh|cc|forced))+$", re.I)


def default_output(src: Path, folder: Path | None = None) -> Path:
    stem = LANG_SUFFIX.sub("", src.stem) or src.stem
    return (folder or src.parent) / f"{stem}.vi.srt"


# Release-group / subtitle-site adverts that some .srt files carry (not part of the film).
AD = re.compile(
    r"\b(?:yts|yify|opensubtitles|subscene|addic7ed|podnapisi)\b|osdb\.link|downloaded\s+from"
    r"|subtitles?\s+(?:by|ripped|synced|synchronized|corrected|edited|downloaded)"
    r"|sync(?:ed)?\s*(?:and|&)\s*correct|advertise\s+your\s+product|become\s+(?:a\s+)?vip\s+member"
    r"|www\.[a-z0-9-]+\.[a-z]{2,}",
    re.I,
)


def is_ad(text: str) -> bool:
    return bool(AD.search(text))


def is_song(text: str) -> bool:
    """A cue whose every line carries a music note is sung, not spoken."""
    lines = [line for line in text.splitlines() if line.strip()]
    return bool(lines) and all("♪" in line or "♫" in line for line in lines)


def ends_sentence(text: str) -> bool:
    t = re.sub(r"<[^>]+>", "", text).rstrip()
    return t.endswith((".", "!", "?", '"', "♪", "]")) and not t.endswith("...")


def make_batches(cues: list[Cue], size: int) -> list[tuple[int, int]]:
    batches, start, n = [], 0, len(cues)
    while start < n:
        end = min(start + size, n)
        limit = min(n, end + 10)
        while end < limit and not ends_sentence(cues[end - 1].text):
            end += 1  # nudge the cut so a sentence doesn't straddle two batches
        if n - end < size // 2:
            end = n  # fold a short tail in: a lone final scene fragment loses its context
        batches.append((start, end))
        start = end
    return batches


MAX_LINE = 42  # characters per subtitle line before it is split in two


def clean(text: str) -> str:
    lines = [line.strip() for line in text.replace("\\n", "\n").splitlines()]
    lines = [line for line in lines if line]
    if len(lines) == 1 and len(lines[0]) > MAX_LINE and "<" not in lines[0]:
        lines = split_line(lines[0])  # weaker models ignore the 2-line rule
    return "\n".join(lines)


def split_line(line: str) -> list[str]:
    """Break one long line into two at the space nearest the middle (prefer after punctuation)."""
    spaces = [i for i, ch in enumerate(line) if ch == " "]
    if not spaces or line.startswith("- "):
        return [line]
    mid = len(line) / 2
    best = min(spaces, key=lambda i: abs(i - mid) - (6 if line[i - 1] in ",.;:!?" else 0))
    return [line[:best].rstrip(), line[best + 1:].lstrip()]


# ---------------------------------------------------------------- Claude

class ModelStop(Exception):
    """The model stopped without a usable answer (refusal or max_tokens)."""


class Cancelled(Exception):
    pass


class EndpointError(Exception):
    """The endpoint answered, but not like the API it should be (wrong URL, a web page...)."""


class TranslationFailed(Exception):
    """Too many cues failed: the output would be mostly untranslated, so it is not written."""


class APIError(Exception):
    """An HTTP error answer from an OpenAI-compatible endpoint."""

    def __init__(self, status_code: int, message: str):
        super().__init__(f"{status_code}: {message}")
        self.status_code, self.message = status_code, message


class ConnectionFailed(Exception):
    """An OpenAI-compatible endpoint couldn't be reached, even after retries."""


class NotAnAPI(Exception):
    """The endpoint answered with something that isn't API JSON (usually a web page)."""


MAX_FAILED_SHARE = 0.3  # more failed cues than this and the file is not written at all
CACHE_DAYS = 30  # unfinished-run caches older than this are deleted

_anthropic = None


def sdk():
    """The Anthropic SDK, imported on first use. It takes a few seconds to load, so the window
    can open first (the GUI warms it up in the background)."""
    global _anthropic
    if _anthropic is None:
        import anthropic
        _anthropic = anthropic
    return _anthropic


def status_of(e: BaseException) -> int | None:
    return getattr(e, "status_code", None)


def is_connection_error(e: BaseException) -> bool:
    if isinstance(e, ConnectionFailed):
        return True
    return _anthropic is not None and isinstance(e, _anthropic.APIConnectionError)


def is_fatal(e: BaseException) -> bool:
    """Errors that no retry, fallback or skipped brief can fix: stop the whole run."""
    if status_of(e) in (401, 403, 404) or is_connection_error(e) or isinstance(e, EndpointError):
        return True
    return isinstance(e, TypeError) and "auth" in str(e).lower()  # SDK: no credentials at all


def wrong_format(e: BaseException) -> bool:
    """Does this error suggest the endpoint speaks the other API format (no such route, a page)?"""
    if isinstance(e, (EndpointError, NotAnAPI)) or status_of(e) in (404, 405):
        return True
    return status_of(e) is None and not (
        is_connection_error(e) or isinstance(e, (ModelStop, Cancelled, TypeError)))


def parse_reply(text: str):
    """JSON from a model reply, tolerating <think> blocks, code fences and chatter around it."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[start:end + 1])


def not_an_api(endpoint: str | None) -> str:
    return (f"{endpoint} doesn't answer like an AI API - it's probably a web page address. Use the "
            "API address, which usually ends in /v1 (freellmapi desktop: http://localhost:31415/v1).")


def normalize_endpoint(kind: str, url: str | None) -> str | None:
    url = (url or "").strip().rstrip("/")
    if not url:
        return None
    if "://" not in url:
        url = ("http://" if url.startswith(("localhost", "127.")) else "https://") + url
    if kind == ANTHROPIC and url.endswith("/v1"):
        url = url[:-3]  # the Anthropic SDK adds /v1/messages itself
    if kind == OPENAI:
        m = re.match(r"(https?://[^/]+)(/.*)?$", url)
        origin, path = m.group(1), m.group(2) or ""
        if re.search(r"/v1(/|$)", path):
            url = origin + path[: path.index("/v1") + 3]  # .../v1/chat/completions -> .../v1
        elif not path or re.match(r"https?://(localhost|127\.)", origin):
            # bare host, or a local app's page address pasted from its window
            # (e.g. freellmapi's http://localhost:31415/models/chat) -> its API root
            url = origin + "/v1"
    return url


def guess_format(endpoint: str | None, model: str | None) -> str:
    """First guess of the API format; Translator switches once if the endpoint disagrees."""
    url = (endpoint or "").strip().lower()
    if not url or "anthropic.com" in url:
        return ANTHROPIC
    return ANTHROPIC if (model or DEFAULT_MODEL).strip().lower().startswith("claude") else OPENAI


class OpenAICompat:
    """Minimal client for OpenAI-compatible chat APIs (freellmapi, OpenRouter, LM Studio...).
    Built on the HTTP library the Anthropic SDK already ships, so the app needs no second SDK."""

    def __init__(self, base_url: str, api_key: str | None, timeout: float = 600, max_retries: int = 4):
        import httpx2  # comes with the anthropic package

        self.httpx, self.base, self.max_retries = httpx2, base_url.rstrip("/"), max_retries
        headers = {"content-type": "application/json", "accept": "application/json"}
        if api_key:
            headers["authorization"] = f"Bearer {api_key}"
        self.http = httpx2.Client(headers=headers, timeout=httpx2.Timeout(timeout, connect=15))

    def request(self, method: str, path: str, **kw):
        for attempt in range(self.max_retries + 1):
            try:
                r = self.http.request(method, self.base + path, **kw)
            except self.httpx.TransportError as e:  # includes timeouts
                if attempt == self.max_retries:
                    raise ConnectionFailed(str(e) or type(e).__name__) from e
                self._wait(attempt, None)
                continue
            retryable = r.status_code in (408, 409, 429) or r.status_code >= 500
            if retryable and attempt < self.max_retries and self._wait(attempt, r.headers.get("retry-after")):
                continue
            try:
                data = r.json()
            except ValueError:
                data = None
            if r.status_code >= 400:
                err = (data or {}).get("error") if isinstance(data, dict) else None
                msg = (err.get("message") if isinstance(err, dict) else err) or r.text[:200]
                raise APIError(r.status_code, str(msg))
            if data is None:
                raise NotAnAPI(r.headers.get("content-type", "no JSON"))
            return data

    @staticmethod
    def _wait(attempt: int, retry_after: str | None) -> bool:
        """Back off before a retry; False when the server asks for a wait too long to be worth it
        (e.g. a free tier's monthly quota is used up)."""
        try:
            delay = float(retry_after) if retry_after else None
        except ValueError:
            delay = None
        if delay is not None and delay > 120:
            return False
        time.sleep(delay if delay is not None else min(30.0, 2 ** attempt) * (0.5 + random.random()))
        return True

    def chat(self, payload: dict) -> dict:
        return self.request("POST", "/chat/completions", json=payload)

    def models(self) -> list[str]:
        try:  # freellmapi: only the models that can be called right now
            data = self.request("GET", "/models", params={"available": "true"})
        except APIError as e:
            if e.status_code not in (400, 422):
                raise
            data = self.request("GET", "/models")
        items = data.get("data", []) if isinstance(data, dict) else data
        return [m["id"] for m in items if isinstance(m, dict) and "id" in m]


class Translator:
    # Optional request features. An endpoint that rejects one (a gateway or proxy that doesn't
    # know Claude's newer parameters) gets it switched off and the request is sent again.
    FEATURE_WORDS = {
        "fallbacks": ("fallback", "beta"),
        "format": ("output_config", "format", "json_schema", "response_format"),
        "effort": ("effort",),
        "speed": ("speed", "fast"),
        "cache": ("cache_control",),
        "max_tokens": ("max_tokens", "max_completion_tokens"),
    }

    def __init__(self, settings: Settings):
        self.s = settings
        self.key = (settings.api_key or "").strip() or None
        self.auto = settings.provider == AUTO
        self.detected = not self.auto  # format known (forced, or confirmed by a successful call)
        self._first: tuple[str, BaseException] | None = None  # (format, error) before a switch
        self.notes: list[str] = []  # features the endpoint turned out not to support
        self.served: set[str] = set()  # model ids that actually answered (for the quality eval)
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.reset_usage()
        self._setup(guess_format(settings.endpoint, settings.model) if self.auto else settings.provider)

    def _setup(self, kind: str) -> None:
        if kind not in (ANTHROPIC, OPENAI):
            raise ValueError(f"unknown API format {kind!r}")
        s, key = self.s, self.key
        self.kind = kind
        self.model = s.model_id(kind)
        self.endpoint = normalize_endpoint(kind, s.endpoint)
        self.official = kind == ANTHROPIC and self.endpoint is None
        self._checked = False
        if kind == ANTHROPIC:
            kw: dict = {"max_retries": 4}
            if self.endpoint:  # gateway: send the token both ways, gateways expect one or the other
                kw["base_url"] = self.endpoint
                if key:  # the SDK takes one credential: Bearer token, plus the key header by hand
                    kw.update(auth_token=key, default_headers={"x-api-key": key})
            elif key:  # a typed key goes to Anthropic, not to an env-configured proxy
                kw.update(api_key=key, base_url=OFFICIAL_ANTHROPIC)
            self.client = sdk().Anthropic(**kw)
            self.features = {"effort", "format", "cache"}
            if self.model.startswith(FALLBACK_MODELS):
                self.features.add("fallbacks")
            if s.fast and self.official:
                self.features.add("speed")
        else:
            if not self.endpoint:
                raise ValueError("OpenAI-compatible services need an Endpoint "
                                 "(freellmapi desktop: http://localhost:31415/v1).")
            self.client = OpenAICompat(self.endpoint, key or os.environ.get("OPENAI_API_KEY"))
            self.features = {"format", "max_tokens"}
        self.batch = s.batch or (30 if kind == ANTHROPIC else 20)
        # free tiers behind OpenAI-compatible proxies have tight rate limits
        self.workers = s.workers or (20 if kind == ANTHROPIC else 4)

    @property
    def format_name(self) -> str:
        return "Claude" if self.kind == ANTHROPIC else "OpenAI-compatible"

    def reset_usage(self) -> None:
        self.usage = {"input": 0, "output": 0, "cache_write": 0, "cache_read": 0}

    def cost(self) -> float | None:
        if not self.official or self.model not in PRICES:
            return None
        p_in, p_out, p_cache = PRICES[self.model]
        u = self.usage
        usd = (u["input"] * p_in + u["cache_write"] * p_in * 1.25 + u["cache_read"] * p_cache
               + u["output"] * p_out) / 1e6
        return usd * (2 if "speed" in self.features else 1)

    def _drop_feature(self, e: BaseException) -> bool:
        """After a 400: switch off what the endpoint complained about. False = nothing left to drop."""
        if self.official:
            return False  # the official API supports all of them: a 400 there is a real error
        msg = str(getattr(e, "message", "") or e).lower()
        with self.lock:
            named = [f for f in self.features if any(w in msg for w in self.FEATURE_WORDS[f])]
            dropped = named or sorted(self.features)  # unclear complaint: fall back to the basics
            if not dropped:
                return False
            self.features -= set(dropped)
            self.notes.append(", ".join(dropped))
            return True

    def _switch_format(self, e: BaseException) -> bool:
        """Auto-detect: the endpoint seems to speak the other format. Switch once."""
        with self.lock:
            if self.detected or self._first is not None:
                return False
            self._first = (self.kind, e)
            self._setup(OPENAI if self.kind == ANTHROPIC else ANTHROPIC)
            return True

    def _give_up_switch(self, e: BaseException) -> None:
        """The other format failed too: go back and report the first error (it's the clearer one)."""
        kind, first = self._first
        with self.lock:
            self._setup(kind)
            self.detected = True
        raise first from e

    def ask(self, system: str, user: str, effort: str, json_reply: bool = False,
            schema: dict | None = None) -> str:
        while True:
            if self.cancel.is_set():
                raise Cancelled()
            features = set(self.features)
            try:
                if self.kind == ANTHROPIC:
                    reply = self._ask_claude(system, user, effort, json_reply, schema, features)
                else:
                    reply = self._ask_openai(system, user, json_reply, features)
                self.detected = True
                return reply
            except Exception as e:  # noqa: BLE001 - narrowed right below
                if status_of(e) == 400 and self._drop_feature(e):
                    continue
                if not self.detected and wrong_format(e):
                    if self._first is None and self._switch_format(e):
                        continue
                    if self._first is not None:
                        self._give_up_switch(e)
                if not self.detected and self._first is not None:
                    self.detected = True  # the switched format exists (e.g. a 401): keep it
                raise

    def _ask_claude(self, system, user, effort, json_reply, schema, features) -> str:
        block: dict = {"type": "text", "text": system}
        if "cache" in features:
            block["cache_control"] = {"type": "ephemeral"}
        kw: dict = {"model": self.model, "max_tokens": 32000, "system": [block],
                    "messages": [{"role": "user", "content": user}]}
        output_config: dict = {}
        if "effort" in features:
            output_config["effort"] = effort
        if json_reply and "format" in features:
            output_config["format"] = {"type": "json_schema", "schema": schema or SCHEMA}
        if output_config:
            kw["output_config"] = output_config
        if "fallbacks" in features:
            kw.update(betas=[FALLBACK_BETA], fallbacks="default")
        if "speed" in features:
            kw["speed"] = "fast"
        with self.client.beta.messages.stream(**kw) as stream:
            msg = stream.get_final_message()
        u = msg.usage
        with self.lock:
            self.served.add(msg.model)
            self.usage["input"] += u.input_tokens or 0
            self.usage["output"] += u.output_tokens or 0
            self.usage["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0
            self.usage["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
        if msg.stop_reason in ("refusal", "max_tokens"):
            raise ModelStop(msg.stop_reason)
        return "".join(b.text for b in msg.content if b.type == "text")

    def _ask_openai(self, system, user, json_reply, features) -> str:
        payload: dict = {"model": self.model,
                         "messages": [{"role": "system", "content": system},
                                      {"role": "user", "content": user}]}
        if json_reply and "format" in features:
            payload["response_format"] = {"type": "json_object"}
        if "max_tokens" in features:
            payload["max_tokens"] = 16000
        try:
            resp = self.client.chat(payload)
        except NotAnAPI as e:
            raise EndpointError(not_an_api(self.endpoint)) from e
        if not isinstance(resp, dict) or "choices" not in resp:
            raise EndpointError(not_an_api(self.endpoint))
        usage = resp.get("usage") or {}
        with self.lock:
            self.served.add(resp.get("model") or self.model)
            self.usage["input"] += usage.get("prompt_tokens") or 0
            self.usage["output"] += usage.get("completion_tokens") or 0
        if not resp["choices"]:
            raise ModelStop("empty reply")
        choice = resp["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ModelStop("max_tokens")
        content = (choice.get("message") or {}).get("content") or ""
        if isinstance(content, list):  # some servers return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return content

    def list_models(self) -> list[str]:
        """Model ids the endpoint offers (for the model picker)."""
        if self.kind == OPENAI:
            try:
                ids = self.client.models()
            except NotAnAPI as e:
                raise EndpointError(not_an_api(self.endpoint)) from e
        else:
            ids = [m.id for m in self.client.models.list()]
        auto = sorted(i for i in ids if i.lower().startswith("auto"))
        return auto + sorted(set(ids) - set(auto), key=str.lower)

    def check(self, log: Callable[[str], None] = print) -> None:
        """Before spending anything: make sure an OpenAI-compatible endpoint really is one and
        accepts the key (a wrong URL often serves a web page that only fails later, confusingly)."""
        if self.kind != OPENAI or self._checked:
            return
        try:
            ids = self.list_models()
        except Exception as e:  # noqa: BLE001 - sorted out below
            if status_of(e) in (401, 403) or is_connection_error(e):
                raise
            if not self.detected and self._switch_format(e):
                return  # maybe it speaks Claude's format; the first real call will tell
            raise e if isinstance(e, EndpointError) else EndpointError(not_an_api(self.endpoint)) from e
        self._checked = True
        if ids and self.model not in ids and not self.model.lower().startswith("auto"):
            log(f"  note: '{self.model}' isn't in this endpoint's model list - trying it anyway")

    def brief(self, cues: list[Cue], title: str | None = None) -> str:
        transcript = "\n".join(f"#{i} {c.text.replace(chr(10), ' / ')}" for i, c in enumerate(cues, 1))
        head = f"{title_hint(title)}\n\n" if title else ""
        return self.ask(BRIEF_PROMPT, f"{head}<transcript>\n{transcript}\n</transcript>", "medium").strip()

    def translate_batch(self, system: str, cues: list[Cue], start: int, end: int, skip: set[int]):
        """Returns ({cue index: translation}, [indexes that failed], last error)."""
        todo = [i for i in range(start, end) if i not in skip]
        done, err = {}, None
        for _ in range(3):
            if not todo:
                break
            try:
                reply = self.ask(system, batch_prompt(cues, start, end, todo), self.s.effort, True)
                data = parse_reply(reply)
                items = data["translations"] if isinstance(data, dict) else data
                for item in items:
                    i, text = int(item["id"]) - 1, clean(str(item["text"]))
                    if i in todo and text:
                        done[i] = text
            except Cancelled:
                raise
            except Exception as e:  # noqa: BLE001 - a bad batch must not sink the whole film
                if is_fatal(e):
                    raise
                err = e
            todo = [i for i in todo if i not in done]
        return done, todo, err


def batch_prompt(cues: list[Cue], start: int, end: int, todo: list[int]) -> str:
    def dump(indexes) -> str:
        return "\n".join(
            json.dumps({"id": i + 1, "text": cues[i].text}, ensure_ascii=False) for i in indexes
        )

    before = range(max(0, start - CONTEXT_CUES), start)
    after = range(end, min(len(cues), end + CONTEXT_CUES))
    parts = []
    if before:
        parts.append(f"<context_before>\n{dump(before)}\n</context_before>")
    parts.append(f"<translate>\n{dump(todo)}\n</translate>")
    if after:
        parts.append(f"<context_after>\n{dump(after)}\n</context_after>")
    parts.append(
        "Translate every cue inside <translate> into Vietnamese, one entry per id. The context "
        "blocks are only there so you understand the scene - don't translate them.\n"
        + JSON_REPLY_HINT
    )
    return "\n\n".join(parts)


# ---------------------------------------------------------------- movie title

RELEASE_JUNK = re.compile(
    r"\b(2160p|1080p|720p|480p|4k|uhd|hdr\d*|dv|web[- ]?dl|webrip|web|bluray|blu[- ]ray|brrip|bdrip|"
    r"hdrip|dvdrip|hdtv|x26[45]|h\.?26[45]|hevc|avc|aac\d*(\.\d)?|ddp?\d(\.\d)?|dts|atmos|10bit|"
    r"proper|repack|extended|unrated|remastered|imax|amzn|nf|dsnp|hmax|atvp|yify|yts(\.\w+)?|rarbg)\b",
    re.I)


def guess_title(path: Path) -> str:
    """'Obsession.2026.1080p.en.srt' -> 'Obsession (2026)', 'Together (2025)-en.srt' -> 'Together (2025)'."""
    stem = LANG_SUFFIX.sub("", path.stem) or path.stem
    years = [m for m in re.finditer(r"(?<!\d)(19[2-9]\d|20[0-4]\d)(?!\d)", stem) if m.start() > 0]
    year = years[-1] if years else None  # release names put the year last: "Blade.Runner.2049.2017"
    name = stem[: year.start()] if year else stem
    name = RELEASE_JUNK.split(name)[0]
    name = re.sub(r"[._]+", " ", name)
    name = re.sub(r"[\s\-\[\](){}]+$", "", name).strip(" -")
    name = re.sub(r"\s+", " ", name) or stem
    return f"{name} ({year.group(1)})" if year else name


def title_hint(title: str) -> str:
    return (f"Film title (taken from the file name - only a hint; if it doesn't match the "
            f"subtitles, ignore it): {title}")


# ---------------------------------------------------------------- resume cache

def cache_path(tr: Translator, src: Path, title: str | None) -> Path | None:
    """Where an unfinished run of this file (with these settings) keeps its progress."""
    if not tr.s.cache_dir:
        return None
    folder = Path(tr.s.cache_dir)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        cutoff = time.time() - CACHE_DAYS * 86400
        for old in folder.glob("*.json"):
            if old.stat().st_mtime < cutoff:
                old.unlink(missing_ok=True)
    except OSError:
        return None
    h = hashlib.sha256()
    for part in (src.read_bytes(), tr.s.model_id(ANTHROPIC), tr.s.endpoint or "", tr.s.translate_songs,
                 title or "", tr.s.limit, BRIEF_PROMPT, TRANSLATE_PROMPT):
        h.update(part if isinstance(part, bytes) else str(part).encode())
        h.update(b"\0")
    return folder / f"{h.hexdigest()[:20]}.json"


def load_cache(path: Path | None) -> tuple[str | None, dict[int, str]]:
    if not path or not path.exists():
        return None, {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("brief"), {int(k): v for k, v in data.get("done", {}).items()}
    except (OSError, ValueError, AttributeError):
        return None, {}


def save_cache(path: Path | None, brief: str | None, done: dict[int, str]) -> None:
    if not path:
        return
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps({"brief": brief, "done": done}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass  # the cache only saves time; never fail a translation over it


# ---------------------------------------------------------------- one file

NO_BRIEF = "No brief is available. Infer the characters and their relationships from context."


def make_brief(tr: Translator, cues: list[Cue], log: Callable[[str], None] = print,
               title: str | None = None) -> str:
    """The whole-film translation brief, or NO_BRIEF when the model can't write one."""
    try:
        return tr.brief(cues, title)
    except Cancelled:
        raise
    except Exception as e:  # noqa: BLE001 - e.g. a small-context model can't take the whole film
        # only a proper API refusal (input too long, model limits...) is worth carrying on after;
        # anything else means the endpoint itself is wrong
        if is_fatal(e) or not (status_of(e) or isinstance(e, ModelStop)):
            raise
        log(f"  couldn't write a brief ({friendly_error(e, tr)}) - translating without one")
        return NO_BRIEF


def system_prompt(brief: str, translate_songs: bool, title: str | None = None) -> str:
    prompt = TRANSLATE_PROMPT.format(song_rule=SONG_TRANSLATE if translate_songs else SONG_KEEP)
    head = f"{title_hint(title)}\n\n" if title else ""
    return f"{prompt}\n\n{head}<translation_brief>\n{brief}\n</translation_brief>"


def translate_file(
    tr: Translator,
    src: Path,
    dst: Path,
    log: Callable[[str], None] = print,
    progress: Callable[[int, int], None] | None = None,
    show_brief: bool = False,
    title: str | None = None,
) -> dict | None:
    """Translate one .srt file. Raises Cancelled if tr.cancel is set; fatal API errors propagate.
    Progress of an unfinished run is cached, so running it again picks up where it stopped."""
    s = tr.s
    all_cues = parse_srt(read_text(src))
    cues = [c for c in all_cues if not is_ad(c.text)][: s.limit or None]
    if not cues:
        log(f"{src.name}: no subtitle cues found, skipped")
        return None
    title = (title or "").strip() or None
    tr.reset_usage()
    t0 = time.time()
    skip = set() if s.translate_songs else {i for i, c in enumerate(cues) if is_song(c.text)}
    song_note = f", {len(skip)} song cues kept as-is" if skip else ""
    ads = len(all_cues) - len([c for c in all_cues if not is_ad(c.text)])
    song_note += f", {ads} ad cues removed" if ads else ""
    log(f"{src.name}: {len(cues)} cues{song_note}  [{tr.model}]" + (f"  - {title}" if title else ""))

    cpath = cache_path(tr, src, title)
    brief, done_before = load_cache(cpath)
    done_before = {i: t for i, t in done_before.items() if 0 <= i < len(cues)}
    if brief or done_before:
        log(f"  resuming an unfinished earlier run ({len(done_before)} cues already translated)")
    tr.check(log)
    if not brief:
        log("  reading the whole film to write a translation brief...")
        brief = make_brief(tr, cues, log, title)
        log(f"  brief ready ({time.time() - t0:.0f}s)")
        if brief != NO_BRIEF:
            save_cache(cpath, brief, done_before)
    if tr.auto:
        log(f"  API format: {tr.format_name}")
    if show_brief:
        log("\n" + brief + "\n")

    system = system_prompt(brief, s.translate_songs, title)
    out = [c.text for c in cues]
    for i, text in done_before.items():
        out[i] = text
    done_all = dict(done_before)
    already = skip | set(done_before)
    batches = [(a, b) for a, b in make_batches(cues, tr.batch)
               if any(i not in already for i in range(a, b))]
    log(f"  translating {len(batches)} batches, {tr.workers} at a time...")
    if progress:
        progress(0, len(batches))
    failed: list[int] = []
    last_err: BaseException | None = None
    pool = ThreadPoolExecutor(tr.workers)
    try:
        futures = {
            pool.submit(tr.translate_batch, system, cues, a, b, already): (a, b) for a, b in batches
        }
        seen: set = set()

        def keep_finished_and_stop():
            """On Cancel: keep every batch that already finished, so a re-run doesn't redo it."""
            for f in futures:
                if f.done() and f not in seen and not f.cancelled() and f.exception() is None:
                    done_all.update(f.result()[0])
            save_cache(cpath, brief, done_all)
            raise Cancelled()

        for k, fut in enumerate(as_completed(futures), 1):
            seen.add(fut)
            try:
                done, missing, err = fut.result()
            except Cancelled:
                keep_finished_and_stop()
            for i, text in done.items():
                out[i] = text
            done_all.update(done)
            save_cache(cpath, brief, done_all)
            if tr.cancel.is_set():
                keep_finished_and_stop()
            failed += missing
            last_err = err or last_err
            a, b = futures[fut]
            note = f"  !! {len(missing)} cues kept in English ({friendly_error(err, tr)})" if missing else ""
            log(f"  [{k:>2}/{len(batches)}] cues {a + 1}-{b}  {time.time() - t0:.0f}s{note}")
            if progress:
                progress(k, len(batches))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    if tr.notes:
        log(f"  note: this endpoint doesn't support {'; '.join(dict.fromkeys(tr.notes))} - "
            "continued without it")
    wanted = len(cues) - len(skip)
    if wanted and len(failed) > MAX_FAILED_SHARE * wanted:
        raise TranslationFailed(
            f"{src.name}: {len(failed)} of {wanted} cues could not be translated "
            f"({friendly_error(last_err, tr)}). Nothing was saved"
            + (f" - your existing {dst.name} is untouched" if dst.exists() else "")
            + ". The translated part is kept: run it again to continue.")
    dst.write_text(format_srt(cues, out), encoding="utf-8-sig", newline="\r\n")
    if cpath:
        cpath.unlink(missing_ok=True)
    u, usd = tr.usage, tr.cost()
    seconds = time.time() - t0
    log(f"  done in {seconds:.0f}s -> {dst}")
    log(f"  tokens: {u['input'] + u['cache_write'] + u['cache_read']:,} in "
        f"({u['cache_read']:,} cached), {u['output']:,} out"
        + (f", ~${usd:.2f}" if usd is not None else ""))
    if failed:
        log(f"  warning: {len(failed)} cues could not be translated and were left as-is: "
            + ", ".join(str(i + 1) for i in sorted(failed)[:20]))
    return {"output": dst, "failed": len(failed), "seconds": seconds, "cost": usd}


def friendly_error(e: BaseException | None, tr: Translator | None = None) -> str:
    if e is None:
        return "unknown error"
    if isinstance(e, (EndpointError, TranslationFailed)):
        return str(e)
    where = (tr.endpoint or "the Anthropic API") if tr else "the service"
    if isinstance(e, NotAnAPI):
        return not_an_api(where)
    model = tr.model if tr else "the model"
    status = status_of(e)
    detail = str(getattr(e, "message", "") or e)[:200]
    if status == 401:
        return (f"{where} rejected the API key / token. Check that it's complete and that it "
                "belongs to this endpoint (a gateway token needs the gateway's URL as Endpoint).")
    if status == 403:
        return f"{where} refused access ({detail})."
    if status == 404:
        return (f"{where} has no model '{model}' (or the Endpoint URL is wrong). Click Load "
                f"to see the models it offers. ({detail})")
    if status == 429:
        return f"{where} rate-limited the requests even after retries. Try again later. ({detail})"
    if status:
        return f"{where} error {status}: {detail}"
    if is_connection_error(e):
        return f"Could not reach {where}. Check the Endpoint URL, that the service is running, and your internet."
    if isinstance(e, TypeError) and "auth" in str(e).lower():
        return ("No API key found. Enter one, or for Claude set ANTHROPIC_API_KEY or run "
                "`ant auth login`.")
    if isinstance(e, ModelStop):
        return f"the model stopped early ({e})"
    if isinstance(e, ValueError):
        return f"unreadable reply ({str(e)[:80]})"
    return f"{type(e).__name__}: {str(e)[:200]}"


def default_cache_dir() -> Path:
    return Path(os.environ.get("APPDATA", Path.home())) / "SubTrans" / "cache"


# ---------------------------------------------------------------- CLI

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = Settings()
    ap = argparse.ArgumentParser(description="Translate .srt subtitles into natural Vietnamese.")
    ap.add_argument("files", nargs="+", type=Path, help=".srt file(s) to translate")
    ap.add_argument("-o", "--output", type=Path, help="output path (single input only; "
                    "default: <name>.vi.srt next to the input)")
    ap.add_argument("--endpoint", help="API address: empty = official Anthropic API, or a Claude "
                    "gateway, or any OpenAI-compatible service (freellmapi: http://localhost:31415/v1)")
    ap.add_argument("--api-key", help="API key or gateway token (default: from the environment)")
    ap.add_argument("--model", help=f"model id (default {DEFAULT_MODEL}; freellmapi: auto)")
    ap.add_argument("--format", choices=[AUTO, ANTHROPIC, OPENAI], default=AUTO,
                    help="API format (default: detected automatically)")
    ap.add_argument("--title", help="movie title as context (default: guessed from the file name)")
    ap.add_argument("--fast", action="store_true", help="Claude fast mode: quicker output, 2x price")
    ap.add_argument("--translate-songs", action="store_true",
                    help="translate song lyrics too (default: keep them in the original language)")
    ap.add_argument("--effort", default=d.effort, choices=["low", "medium", "high"],
                    help=f"Claude thinking effort per batch (default {d.effort})")
    ap.add_argument("--batch", type=int, help="cues per request (default 30 Claude / 20 others)")
    ap.add_argument("--workers", type=int, help="parallel requests (default 20 Claude / 4 others)")
    ap.add_argument("--no-resume", action="store_true", help="don't keep or reuse unfinished-run progress")
    ap.add_argument("--show-brief", action="store_true", help="print the translation brief")
    ap.add_argument("--limit", type=int, help="only translate the first N cues (for testing)")
    args = ap.parse_args()
    if args.output and len(args.files) > 1:
        ap.error("-o/--output only works with a single input file")
    if args.title and len(args.files) > 1:
        ap.error("--title only works with a single input file")

    settings = Settings(provider=args.format, endpoint=args.endpoint, api_key=args.api_key,
                        model=args.model, effort=args.effort, fast=args.fast, batch=args.batch,
                        workers=args.workers, translate_songs=args.translate_songs,
                        limit=args.limit, cache_dir=None if args.no_resume else default_cache_dir())
    tr = None
    try:
        tr = Translator(settings)
        for src in args.files:
            if not src.is_file():
                print(f"{src}: file not found, skipped")
                continue
            translate_file(tr, src, args.output or default_output(src), show_brief=args.show_brief,
                           title=args.title or guess_title(src))
    except KeyboardInterrupt:
        print("\ncancelled")
        os._exit(130)  # don't wait for in-flight HTTP requests
    except Exception as e:  # noqa: BLE001 - report API/config problems as one readable line
        if not (status_of(e) or is_connection_error(e) or isinstance(
                e, (TypeError, ValueError, RuntimeError, EndpointError, TranslationFailed, NotAnAPI))):
            raise
        sys.exit(friendly_error(e, tr))


if __name__ == "__main__":
    main()
