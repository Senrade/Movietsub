#!/usr/bin/env python3
"""movietsub - translate .srt subtitles into natural Vietnamese with free AI models, through any
OpenAI-compatible service: a local freellmapi (default), OpenRouter's free models, and so on.

    python movietsub.py "Movie.2026.1080p.en.srt"      -> Movie.2026.1080p.vi.srt  (freellmapi)
    python movietsub.py movie.srt --api-key KEY --model auto:smart
    python movietsub.py movie.srt --endpoint https://openrouter.ai/api/v1 --api-key KEY

Timings are copied from the source file untouched; only the text is translated. Song lyrics
(cues marked with ♪) are kept in the original language unless --translate-songs is given.
The movie title is guessed from the file name, and an unfinished run (cancelled, or stopped by
a free tier's daily limit) resumes where it stopped. Key: --api-key, or OPENROUTER_API_KEY /
OPENAI_API_KEY. For the window version run gui.py (or Movietsub.exe).
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

__version__ = "2.1.0"

# Free services that speak the OpenAI chat API (name, API address).
SERVICES = [
    ("freellmapi (desktop app)", "http://localhost:31415/v1"),
    ("freellmapi (server)", "http://localhost:3001/v1"),
    ("OpenRouter (free models)", "https://openrouter.ai/api/v1"),
]
DEFAULT_ENDPOINT = SERVICES[0][1]
CONTEXT_CUES = 16  # neighbouring cues shown (untranslated) on each side of a batch
SMALL_PIECE, SMALL_CONTEXT = 5, 4  # batch pieces and context after a "request too large"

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

# speaker/listener come before text on purpose: committing to who is talking to whom first
# keeps xưng hô consistent (they are not written to the file)
JSON_REPLY_HINT = (
    'Reply with only a JSON object, no other text: {"translations": [{"id": <id>, '
    '"speaker": "<who speaks>", "listener": "<to whom>", "text": "<Vietnamese subtitle>"}, ...]}'
)


def default_model(endpoint: str | None) -> str:
    """'' when the service has no sensible default (the user must pick one)."""
    url = (endpoint or DEFAULT_ENDPOINT).lower()
    if "openrouter.ai" in url:
        return "openrouter/free"  # OpenRouter's router over its free models
    if re.match(r"(https?://)?(localhost|127\.)", url):
        return "auto"  # freellmapi's routing
    return ""


@dataclass
class Settings:
    endpoint: str | None = None  # OpenAI-compatible API address (None: freellmapi desktop)
    api_key: str | None = None  # None: OPENROUTER_API_KEY / OPENAI_API_KEY from the environment
    model: str | None = None  # None: the service's default (freellmapi: auto)
    batch: int | None = None  # cues per request (None: 20; 40 on OpenRouter - 50 free requests/day)
    workers: int | None = None  # parallel requests (None: 4 - free tiers have tight rate limits)
    translate_songs: bool = False
    limit: int | None = None  # only the first N cues (testing)
    cache_dir: Path | str | None = None  # keep unfinished-run progress here (None: no resume)

    def model_id(self) -> str:
        return (self.model or "").strip() or default_model(self.endpoint)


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


# ---------------------------------------------------------------- quality guard

# Scripts a Vietnamese subtitle never needs. Free models (Qwen, DeepSeek, GLM...) sometimes
# slip into Chinese mid-sentence; others answer in Russian, Thai, Korean...
FOREIGN_SCRIPT = re.compile("[Ѐ-ӿ֐-ۿ฀-๿぀-ヿ"
                            "㐀-鿿가-힯豈-﫿]")
VI_MARKS = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.I)
WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")


def bad_translation(src: str, out: str) -> str | None:
    """Why a returned subtitle can't be used (None = fine): text in another script, or the
    English left untranslated - the two ways weak models fail without saying so."""
    if FOREIGN_SCRIPT.search(out) and not FOREIGN_SCRIPT.search(src):
        return "another language"
    plain = lambda t: WORD.findall(re.sub(r"<[^>]+>|\[[^\]]*\]", " ", t).lower())  # noqa: E731
    out_words = plain(out)
    src_words = set(plain(src))
    common = [w for w in WORD.findall(re.sub(r"<[^>]+>", " ", src)) if w[0].islower()]
    if (len(out_words) >= 3 and len(common) >= 2 and not VI_MARKS.search(out)
            and sum(w in src_words for w in out_words) >= 0.8 * len(out_words)):
        return "left in English"
    return None


# ---------------------------------------------------------------- errors

class ModelStop(Exception):
    """The model stopped without a usable answer (empty reply or output limit)."""


class Cancelled(Exception):
    pass


class EndpointError(Exception):
    """The endpoint answered, but not like an AI API (wrong URL, a web page...)."""


class TranslationFailed(Exception):
    """Too many cues failed: the output would be mostly untranslated, so it is not written."""


class BadOutput(Exception):
    """The model kept returning unusable subtitles (another language, or English left as is)."""


class APIError(Exception):
    """An HTTP error answer from the endpoint. `quota`: the service asked for a wait too long to
    sit out (a free tier's daily limit) - retrying the other batches is pointless."""

    def __init__(self, status_code: int, message: str, quota: bool = False):
        super().__init__(f"{status_code}: {message}")
        self.status_code, self.message, self.quota = status_code, message, quota


class SetupError(Exception):
    """Settings that can't work (e.g. no model chosen for a service without a default)."""


class ConnectionFailed(Exception):
    """The endpoint couldn't be reached, even after retries."""


class NotAnAPI(Exception):
    """The endpoint answered with something that isn't API JSON (usually a web page)."""


MAX_FAILED_SHARE = 0.3  # more failed cues than this and the file is not written at all
CACHE_DAYS = 30  # unfinished-run caches older than this are deleted


def status_of(e: BaseException) -> int | None:
    return getattr(e, "status_code", None)


def too_large(e: BaseException) -> bool:
    """The request is over the routed model's size limit (413, or a 400 about context length)."""
    status, msg = status_of(e), str(getattr(e, "message", "") or e).lower()
    return status == 413 or (status in (400, 422) and any(
        w in msg for w in ("context", "too long", "too large", "reduce the")))


def is_fatal(e: BaseException) -> bool:
    """Errors that no retry or skipped brief can fix: stop the whole run (progress is cached)."""
    return (status_of(e) in (401, 402, 403, 404) or isinstance(e, (ConnectionFailed, EndpointError))
            or getattr(e, "quota", False))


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
            f"API address, which usually ends in /v1 (freellmapi desktop: {DEFAULT_ENDPOINT}).")


def normalize_endpoint(url: str | None) -> str:
    url = (url or "").strip().rstrip("/") or DEFAULT_ENDPOINT
    if "://" not in url:
        url = ("http://" if url.startswith(("localhost", "127.")) else "https://") + url
    m = re.match(r"(https?://[^/]+)(/.*)?$", url)
    if not m:
        return url
    origin, path = m.group(1), m.group(2) or ""
    if re.search(r"/v1(/|$)", path):
        url = origin + path[: path.index("/v1") + 3]  # .../v1/chat/completions -> .../v1
    elif not path or re.match(r"https?://(localhost|127\.)", origin):
        # bare host, or a local app's page address pasted from its window
        # (e.g. freellmapi's http://localhost:31415/models/chat) -> its API root
        url = origin + "/v1"
    return url


def is_free(model: dict) -> bool:
    mid = str(model.get("id", ""))
    if mid.endswith(":free") or mid == "openrouter/free":
        return True
    p = model.get("pricing")
    try:
        return isinstance(p, dict) and float(p.get("prompt", 1)) == 0 and float(p.get("completion", 1)) == 0
    except (TypeError, ValueError):
        return False


def makes_text(model: dict) -> bool:
    out = (model.get("architecture") or {}).get("output_modalities")
    return not out or "text" in out  # e.g. OpenRouter also lists music and image models


class OpenAICompat:
    """Minimal client for OpenAI-compatible chat APIs (freellmapi, OpenRouter, LM Studio...),
    on Python's own HTTP library: no SDK to bundle, so the app stays small and starts fast."""

    def __init__(self, base_url: str, api_key: str | None, timeout: float = 600, max_retries: int = 4):
        self.base, self.timeout, self.max_retries = base_url.rstrip("/"), timeout, max_retries
        self.headers = {"content-type": "application/json", "accept": "application/json",
                        "user-agent": "Movietsub", "x-title": "Movietsub"}
        if api_key:
            self.headers["authorization"] = f"Bearer {api_key}"
        local = re.match(r"https?://(localhost|127\.)", self.base)
        # a local service must never go through a system proxy
        self.opener = urllib.request.build_opener(*([urllib.request.ProxyHandler({})] if local else []))

    def request(self, method: str, path: str, body: dict | None = None, params: dict | None = None):
        url = self.base + path + ("?" + urllib.parse.urlencode(params) if params else "")
        data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=data, method=method, headers=self.headers)
            try:
                with self.opener.open(req, timeout=self.timeout) as r:
                    status, headers, raw = r.status, r.headers, r.read()
            except urllib.error.HTTPError as e:
                status, headers, raw = e.code, e.headers, e.read()
            except (OSError, http.client.HTTPException) as e:  # unreachable, reset, timeout
                if attempt == self.max_retries:
                    reason = getattr(e, "reason", None) or e
                    raise ConnectionFailed(str(reason) or type(e).__name__) from e
                self._wait(attempt, None)
                continue
            retryable = status in (408, 409, 429) or status >= 500
            retry_after = headers.get("retry-after") if headers else None
            too_long = retryable and self._too_long(retry_after)
            if retryable and attempt < self.max_retries and not too_long:
                self._wait(attempt, retry_after)
                continue
            try:
                payload = json.loads(raw.decode("utf-8", errors="replace")) if raw else None
            except ValueError:
                payload = None
            if status >= 400:
                err = payload.get("error") if isinstance(payload, dict) else None
                msg = (err.get("message") if isinstance(err, dict) else err) or raw[:200].decode(
                    "utf-8", errors="replace")
                raise APIError(status, str(msg), quota=too_long)
            if payload is None:
                raise NotAnAPI((headers.get("content-type") if headers else None) or "no JSON")
            return payload

    @staticmethod
    def _too_long(retry_after: str | None) -> bool:
        """A wait over 2 minutes means a used-up quota (e.g. 50 free requests a day), not a burst."""
        try:
            return retry_after is not None and float(retry_after) > 120
        except ValueError:
            return False

    @staticmethod
    def _wait(attempt: int, retry_after: str | None) -> None:
        try:
            delay = float(retry_after) if retry_after else None
        except ValueError:
            delay = None
        time.sleep(delay if delay is not None else min(30.0, 2 ** attempt) * (0.5 + random.random()))

    def chat(self, payload: dict) -> dict:
        return self.request("POST", "/chat/completions", payload)

    def models(self) -> list[dict]:
        try:  # freellmapi: only the models that can be called right now
            data = self.request("GET", "/models", params={"available": "true"})
        except APIError as e:
            if e.status_code not in (400, 422):
                raise
            data = self.request("GET", "/models")
        items = data.get("data", []) if isinstance(data, dict) else data
        return [m for m in items if isinstance(m, dict) and "id" in m]


# ---------------------------------------------------------------- translator

class Translator:
    # Optional request fields. A service that rejects one gets it switched off and the
    # request is sent again.
    FEATURE_WORDS = {
        "format": ("format", "json_schema", "json_object", "response_format"),
        "max_tokens": ("max_tokens", "max_completion_tokens"),
    }

    def __init__(self, settings: Settings):
        s = self.s = settings
        self.endpoint = normalize_endpoint(s.endpoint)
        self.model = s.model_id()
        if not self.model:
            raise SetupError(f"Choose a model for {self.endpoint} (click Load models to see the "
                             "free ones).")
        self.openrouter = "openrouter.ai" in self.endpoint
        key = (s.api_key or "").strip() or os.environ.get(
            "OPENROUTER_API_KEY" if self.openrouter else "OPENAI_API_KEY")
        self.client = OpenAICompat(self.endpoint, key)
        self.features = set(self.FEATURE_WORDS)
        self.batch = s.batch or (40 if self.openrouter else 20)
        self.workers = s.workers or 4
        self._checked = False
        self.notes: list[str] = []  # features the endpoint turned out not to support
        self.served: set[str] = set()  # model ids that actually answered (shown in the log/eval)
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.reset_usage()

    def reset_usage(self) -> None:
        self.usage = {"input": 0, "output": 0}

    def _drop_feature(self, e: BaseException, used: set[str]) -> bool:
        """After a 400 (or OpenRouter's 404 'no endpoints ... requested parameters'): switch off
        what the service complained about. False = nothing left to drop."""
        msg = str(getattr(e, "message", "") or e).lower()
        if status_of(e) == 404 and "parameter" not in msg:
            return False
        with self.lock:
            if self.features != used:
                return True  # a parallel batch already switched something off: just resend
            named = [f for f in self.features if any(w in msg for w in self.FEATURE_WORDS[f])]
            dropped = named or sorted(self.features)  # unclear complaint: fall back to the basics
            if not dropped:
                return False
            self.features -= set(dropped)
            self.notes.append(", ".join(dropped))
            return True

    def ask(self, system: str, user: str, json_reply: bool = False, schema: dict | None = None) -> str:
        while True:
            if self.cancel.is_set():
                raise Cancelled()
            features = set(self.features)
            try:
                return self._ask(system, user, json_reply, features)
            except APIError as e:
                if too_large(e):
                    # some free tiers count the reserved output against a small request limit:
                    # stop reserving it before calling the request itself too big
                    with self.lock:
                        if "max_tokens" in features:
                            self.features.discard("max_tokens")
                            continue
                    raise
                if e.status_code in (400, 404, 422) and self._drop_feature(e, features):
                    continue
                raise

    def _ask(self, system, user, json_reply, features) -> str:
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
            raise ModelStop("output limit")
        content = (choice.get("message") or {}).get("content") or ""
        if isinstance(content, list):  # some servers return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return content

    def list_models(self) -> list[str]:
        """Model ids for the picker: the free ones, when the service shows prices (OpenRouter)."""
        try:
            items = [m for m in self.client.models() if makes_text(m)]
        except NotAnAPI as e:
            raise EndpointError(not_an_api(self.endpoint)) from e
        if any("pricing" in m for m in items):
            items = [m for m in items if is_free(m)]
        ids = [str(m["id"]) for m in items]
        first = sorted(i for i in ids if i.lower().startswith("auto") or i.lower().endswith("/free"))
        return first + sorted(set(ids) - set(first), key=str.lower)

    def check(self, log: Callable[[str], None] = print) -> None:
        """Before spending anything: make sure the endpoint really is an AI API and accepts the
        key (a wrong URL often serves a web page that only fails later, confusingly)."""
        if self._checked:
            return
        try:
            ids = self.list_models()
        except APIError as e:
            if e.status_code in (401, 403):
                raise
            ids = []  # some services have no model list: the first real call will tell
        except EndpointError:
            raise
        self._checked = True
        if ids and self.model not in ids and not self.model.lower().startswith("auto"):
            log(f"  note: '{self.model}' isn't in this service's free model list - trying it anyway")

    def brief(self, cues: list[Cue], title: str | None = None) -> str:
        transcript = "\n".join(f"#{i} {c.text.replace(chr(10), ' / ')}" for i, c in enumerate(cues, 1))
        head = f"{title_hint(title)}\n\n" if title else ""
        reply = self.ask(BRIEF_PROMPT, f"{head}<transcript>\n{transcript}\n</transcript>")
        return re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()

    def translate_batch(self, system: str, cues: list[Cue], start: int, end: int, skip: set[int]):
        """Returns ({cue index: translation}, [indexes that failed], last error)."""
        todo = [i for i in range(start, end) if i not in skip]
        done, err, small = {}, None, False
        for _ in range(3):
            if not todo:
                break
            # after a "request too large" (free tiers often cap request size far below the
            # model's context), go on in small pieces with less surrounding context
            pieces = [todo[k:k + SMALL_PIECE] for k in range(0, len(todo), SMALL_PIECE)] if small else [todo]
            for piece in pieces:
                a, b = (piece[0], piece[-1] + 1) if small else (start, end)
                try:
                    reply = self.ask(system, batch_prompt(cues, a, b, piece,
                                                          SMALL_CONTEXT if small else CONTEXT_CUES), True)
                    data = parse_reply(reply)
                    items = data["translations"] if isinstance(data, dict) else data
                    rejected = []
                    for item in items:
                        i, text = int(item["id"]) - 1, clean(str(item["text"]))
                        if i not in piece or not text:
                            continue
                        if problem := bad_translation(cues[i].text, text):
                            rejected.append(problem)
                        else:
                            done[i] = text
                    if rejected:  # asked again below, with only the missing cues
                        err = BadOutput(f"{len(rejected)} cues came back {rejected[0]}")
                except Cancelled:
                    raise
                except Exception as e:  # noqa: BLE001 - a bad batch must not sink the whole film
                    if is_fatal(e):
                        raise
                    err = e
                    if too_large(e) and not small:
                        small = True
                        break
            todo = [i for i in todo if i not in done]
        return done, todo, err


def batch_prompt(cues: list[Cue], start: int, end: int, todo: list[int],
                 context: int = CONTEXT_CUES) -> str:
    def dump(indexes) -> str:
        return "\n".join(
            json.dumps({"id": i + 1, "text": cues[i].text}, ensure_ascii=False) for i in indexes
        )

    before = range(max(0, start - context), start)
    after = range(end, min(len(cues), end + context))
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
    for part in (src.read_bytes(), tr.model, tr.endpoint, tr.s.translate_songs,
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
        brief = tr.brief(cues, title)
        if not brief:
            raise ModelStop("empty brief")
        return brief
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

        def keep_finished(stop: BaseException | None = None):
            """On Cancel or a fatal error: keep every batch that already finished, so a re-run
            doesn't redo it."""
            for f in futures:
                if f.done() and f not in seen and not f.cancelled() and f.exception() is None:
                    done_all.update(f.result()[0])
            save_cache(cpath, brief, done_all)
            if stop is not None:
                raise stop

        for k, fut in enumerate(as_completed(futures), 1):
            seen.add(fut)
            try:
                done, missing, err = fut.result()
            except Cancelled:
                keep_finished(Cancelled())
            except Exception as e:  # noqa: BLE001 - fatal (quota used up, auth...): stop here
                tr.cancel.set()
                keep_finished()
                raise e
            for i, text in done.items():
                out[i] = text
            done_all.update(done)
            save_cache(cpath, brief, done_all)
            if tr.cancel.is_set():
                keep_finished(Cancelled())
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
        log(f"  note: this service doesn't support {'; '.join(dict.fromkeys(tr.notes))} - "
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
    u = tr.usage
    seconds = time.time() - t0
    log(f"  done in {seconds:.0f}s -> {dst}")
    models = ", ".join(sorted(tr.served)) or tr.model
    log(f"  tokens: {u['input']:,} in, {u['output']:,} out  (answered by: {models})")
    if failed:
        log(f"  warning: {len(failed)} cues could not be translated and were left as-is: "
            + ", ".join(str(i + 1) for i in sorted(failed)[:20]))
    return {"output": dst, "failed": len(failed), "seconds": seconds}


def friendly_error(e: BaseException | None, tr: Translator | None = None) -> str:
    if e is None:
        return "unknown error"
    if isinstance(e, (EndpointError, TranslationFailed, SetupError)):
        return str(e)
    where = tr.endpoint if tr else "the service"
    if isinstance(e, NotAnAPI):
        return not_an_api(where)
    model = tr.model if tr else "the model"
    status = status_of(e)
    detail = str(getattr(e, "message", "") or e)[:200]
    if status == 401:
        return (f"{where} rejected the API key. Check that it's complete and that it belongs to "
                "this service (freellmapi: the unified key from its Keys page).")
    if status == 402:
        return (f"'{model}' isn't free on {where} (it asks for credits). Pick a free model - "
                f"click Load models. ({detail})")
    if status == 403:
        return f"{where} refused access ({detail})."
    if status == 404 and "data policy" in detail.lower():
        return ("OpenRouter's privacy settings block its free models. Allow them at "
                f"https://openrouter.ai/settings/privacy, then try again. ({detail})")
    if status == 404:
        return (f"{where} has no model '{model}' (or the Endpoint URL is wrong). Click Load "
                f"models to see the free ones it offers. ({detail})")
    if getattr(e, "quota", False):
        return (f"the free quota on {where} is used up for now ({detail}). Progress is saved: "
                "translate the same file again later (or with another model) to continue.")
    if status == 429:
        return f"{where} rate-limited the requests even after retries. Try again later. ({detail})"
    if status:
        return f"{where} error {status}: {detail}"
    if isinstance(e, ConnectionFailed):
        return (f"Could not reach {where}. Check the Endpoint URL, that the service is running "
                "(freellmapi: is the app open?), and your internet.")
    if isinstance(e, BadOutput):
        return f"the model's answer wasn't usable Vietnamese - {e}"
    if isinstance(e, ModelStop):
        return f"the model stopped early ({e})"
    if isinstance(e, ValueError):
        return f"unreadable reply ({str(e)[:80]})"
    return f"{type(e).__name__}: {str(e)[:200]}"


def default_cache_dir() -> Path:
    return Path(os.environ.get("APPDATA", Path.home())) / "Movietsub" / "cache"


# ---------------------------------------------------------------- CLI

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Translate .srt subtitles into natural Vietnamese "
                                 "with free AI models.")
    ap.add_argument("files", nargs="*", type=Path, help=".srt file(s) to translate")
    ap.add_argument("-o", "--output", type=Path, help="output path (single input only; "
                    "default: <name>.vi.srt next to the input)")
    ap.add_argument("--endpoint", help=f"OpenAI-compatible API address (default: freellmapi, "
                    f"{DEFAULT_ENDPOINT}; OpenRouter: https://openrouter.ai/api/v1)")
    ap.add_argument("--api-key", help="API key (default: OPENROUTER_API_KEY / OPENAI_API_KEY)")
    ap.add_argument("--model", help="model id (default: auto on freellmapi, openrouter/free on OpenRouter)")
    ap.add_argument("--title", help="movie title as context (default: guessed from the file name)")
    ap.add_argument("--translate-songs", action="store_true",
                    help="translate song lyrics too (default: keep them in the original language)")
    ap.add_argument("--batch", type=int, help="cues per request (default 20; 40 on OpenRouter)")
    ap.add_argument("--workers", type=int, help="parallel requests (default 4)")
    ap.add_argument("--no-resume", action="store_true", help="don't keep or reuse unfinished-run progress")
    ap.add_argument("--list-models", action="store_true", help="list the service's free models and exit")
    ap.add_argument("--show-brief", action="store_true", help="print the translation brief")
    ap.add_argument("--limit", type=int, help="only translate the first N cues (for testing)")
    args = ap.parse_args()
    if not args.files and not args.list_models:
        ap.error("give at least one .srt file")
    if args.output and len(args.files) > 1:
        ap.error("-o/--output only works with a single input file")
    if args.title and len(args.files) > 1:
        ap.error("--title only works with a single input file")

    settings = Settings(endpoint=args.endpoint, api_key=args.api_key, model=args.model,
                        batch=args.batch, workers=args.workers, translate_songs=args.translate_songs,
                        limit=args.limit, cache_dir=None if args.no_resume else default_cache_dir())
    tr = None
    try:
        tr = Translator(Settings(**{**settings.__dict__, "model": args.model or "-"})
                        if args.list_models else settings)
        if args.list_models:
            print("\n".join(tr.list_models()))
            return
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
        if not (status_of(e) or isinstance(e, (SetupError, ConnectionFailed, EndpointError,
                                               TranslationFailed, NotAnAPI))):
            raise
        sys.exit(friendly_error(e, tr))


if __name__ == "__main__":
    main()
