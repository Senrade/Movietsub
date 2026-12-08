"""Offline tests: no real API calls (the model is a fake, or a fake service on 127.0.0.1).
Run: python -m unittest discover -s tests"""
from __future__ import annotations

import contextlib
import json
import re
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import movietsub  # noqa: E402
from movietsub import (  # noqa: E402
    BRIEF_PROMPT, DEFAULT_ENDPOINT, APIError, Cancelled, Settings, Translator, default_output,
    format_srt, friendly_error, is_song, make_batches, parse_srt, read_text, translate_file,
)

SAMPLE = ROOT / "test" / "Obsession.2026.1080p.en.srt"
TOGETHER = ROOT / "test" / "Together (2025)-en.srt"


def fake_ask(calls: list | None = None, drop_once: set[int] | None = None, delay: float = 0,
             bad_once: dict[int, str] | None = None):
    """Stand-in for Translator.ask: the brief is a fixed string, cues come back as 'VỊ <text>'.
    `bad_once`: {cue id: reply} given the first time instead (e.g. English or Chinese)."""
    dropped: set[int] = set()

    def ask(self, system, user, json_reply=False, schema=None):
        if delay:
            time.sleep(delay)
        if self.cancel.is_set():
            raise Cancelled()
        if calls is not None:
            calls.append((system, user))
        if system == BRIEF_PROMPT:
            return "BRIEF"
        block = re.search(r"<translate>\n(.*?)\n</translate>", user, re.S).group(1)
        items = [json.loads(line) for line in block.splitlines()]
        out = []
        for it in items:
            if it["id"] in (drop_once or ()) and it["id"] not in dropped:
                dropped.add(it["id"])  # simulate the model forgetting a cue the first time
                continue
            if it["id"] in (bad_once or {}) and it["id"] not in dropped:
                dropped.add(it["id"])
                out.append({"id": it["id"], "text": bad_once[it["id"]]})
                continue
            out.append({"id": it["id"], "text": "VỊ " + it["text"]})
        return json.dumps({"translations": out}, ensure_ascii=False)

    return ask


@contextlib.contextmanager
def fake_model(*args, ask=None, **kw):
    """The fake model, and no endpoint check (it would contact the real local freellmapi)."""
    patch = mock.patch.object(Translator, "ask", ask) if ask is not None and not isinstance(ask, Exception) \
        else mock.patch.object(Translator, "ask", side_effect=ask) if ask is not None \
        else mock.patch.object(Translator, "ask", fake_ask(*args, **kw))
    with patch as m, mock.patch.object(Translator, "check"):
        yield m


def wait_for(root, cond, seconds=30):
    deadline = time.time() + seconds
    while not cond() and time.time() < deadline:
        root.update()
        time.sleep(0.02)


class ParseTests(unittest.TestCase):
    def test_sample_round_trip_is_lossless(self):
        raw = read_text(SAMPLE)
        cues = parse_srt(raw)
        self.assertEqual(len(cues), 1720)
        norm = lambda s: "\n".join(l.strip() for l in s.strip().splitlines())  # noqa: E731
        self.assertEqual(norm(format_srt(cues, [c.text for c in cues])), norm(raw))

    def test_messy_srt(self):
        text = (
            "1\r\n0:00:01.5 --> 0:00:02.25 X1:10 X2:20\r\nHello\r\n\r\nthere\r\n\r\n"
            "00:00:03,000 --> 00:00:04,000\r\nno index line\r\n\r\n\r\n"
            "3\r\n00:00:05,000 --> 00:00:06,000\r\n\r\n"  # empty cue is dropped
            "4\r\n00:00:07,000 --> 00:00:08,000\r\n- A\r\n- B\r\n"
        )
        cues = parse_srt(text)
        self.assertEqual([c.text for c in cues], ["Hello\nthere", "no index line", "- A\n- B"])
        self.assertEqual((cues[0].start, cues[0].end), ("00:00:01,500", "00:00:02,250"))
        self.assertEqual(cues[0].extra, " X1:10 X2:20")

    def test_encodings(self):
        body = "1\n00:00:01,000 --> 00:00:02,000\nCafé ♪\n"
        with tempfile.TemporaryDirectory() as d:
            for enc in ("utf-8", "utf-8-sig", "utf-16"):
                p = Path(d) / f"{enc}.srt"
                p.write_bytes(body.encode(enc))
                self.assertEqual(parse_srt(read_text(p))[0].text, "Café ♪", enc)
            p = Path(d) / "cp1252.srt"
            p.write_bytes(body.replace(" ♪", "").encode("cp1252"))
            self.assertEqual(parse_srt(read_text(p))[0].text, "Café")

    def test_output_names(self):
        self.assertEqual(default_output(Path("a/Movie.2026.1080p.en.srt")).name, "Movie.2026.1080p.vi.srt")
        self.assertEqual(default_output(Path("Movie.en.sdh.srt")).name, "Movie.vi.srt")
        self.assertEqual(default_output(Path("Movie.srt")).name, "Movie.vi.srt")
        self.assertEqual(default_output(Path("a/x.en.srt"), Path("out")), Path("out/x.vi.srt"))
        for name, want in [("Movie_EN.srt", "Movie.vi.srt"), ("Movie.eng.sdh.srt", "Movie.vi.srt"),
                           ("Movie (2025) - en.srt", "Movie (2025).vi.srt"), ("Heaven.srt", "Heaven.vi.srt"),
                           ("Movie.2026.WEB.srt", "Movie.2026.WEB.vi.srt"), ("en.srt", "en.vi.srt")]:
            self.assertEqual(default_output(Path(name)).name, want, name)

    def test_is_song(self):
        self.assertTrue(is_song("<i>♪ Kiss me ♪</i>"))
        self.assertTrue(is_song("<i>♪ You don't know love</i>\ntill you meet another one ♪"))
        self.assertFalse(is_song("- ♪ La la ♪\n- Stop singing!"))
        self.assertFalse(is_song("I love this song."))

    def test_batches_cover_everything_once(self):
        cues = parse_srt(read_text(SAMPLE))
        batches = make_batches(cues, 30)
        self.assertEqual(batches[0][0], 0)
        self.assertEqual(batches[-1][1], len(cues))
        for (a1, b1), (a2, _) in zip(batches, batches[1:]):
            self.assertEqual(b1, a2)
        self.assertTrue(all(b - a <= 55 for a, b in batches))
        self.assertGreaterEqual(batches[-1][1] - batches[-1][0], 15)  # no tiny tail batch

    def test_ads(self):
        cues = parse_srt(read_text(TOGETHER))
        self.assertEqual([c.text for c in cues if movietsub.is_ad(c.text)],
                         ["Downloaded from\nYTS.MX", "Official YIFY movies site:\nYTS.MX"])
        self.assertEqual(default_output(TOGETHER).name, "Together (2025).vi.srt")
        self.assertFalse(any(movietsub.is_ad(c.text) for c in parse_srt(read_text(SAMPLE))))

    def test_long_single_lines_are_split(self):
        c = movietsub.clean
        long = "Và khi nó kết thúc, cuộc đời tao cũng bị đình trệ."  # 51 chars, from a free model
        self.assertEqual(c(long), "Và khi nó kết thúc,\ncuộc đời tao cũng bị đình trệ.")
        self.assertTrue(all(len(line) <= 42 for line in c(long).split("\n")))
        self.assertEqual(c("Ngắn thôi."), "Ngắn thôi.")
        two = "Dòng một\nDòng hai rất dài nhưng đã có hai dòng rồi nên giữ nguyên"
        self.assertEqual(c(two), two)
        tagged = "<i>♪ Một câu hát rất dài có thẻ in nghiêng không được cắt ♪</i>"
        self.assertEqual(c(tagged), tagged)


class QualityGuardTests(unittest.TestCase):
    """Weak free models sometimes hand back the English, or slip into Chinese: such cues are
    asked for again instead of being written to the file."""

    def test_bad_translation(self):
        b = movietsub.bad_translation
        self.assertEqual(b("Where are you going tonight?", "Where are you going tonight?"), "left in English")
        self.assertEqual(b("<i>I said no way, man.</i>", "<i>I said no way, man.</i>"), "left in English")
        self.assertEqual(b("Where are you going?", "Anh đi 哪里 vậy?"), "another language")
        self.assertEqual(b("Get out!", "Убирайся!"), "another language")
        self.assertIsNone(b("Where are you going tonight?", "Tối nay anh đi đâu?"))
        self.assertIsNone(b("Tom, Sarah, Mike!", "Tom, Sarah, Mike!"))  # names stay names
        self.assertIsNone(b("OK.", "OK."))
        self.assertIsNone(b("Come on, Bobby, let's go to Bangkok", "Thôi nào Bobby, đi Bangkok"))
        self.assertIsNone(b("[speaking Mandarin] 你好", "[nói tiếng Quan Thoại] 你好"))

    def test_bad_cues_are_asked_again(self):
        tr = Translator(Settings(api_key="k"))
        cues = parse_srt(read_text(SAMPLE))
        calls = []
        bad = {2: cues[1].text, 3: "你是我唯一的人"}
        with fake_model(calls, bad_once=bad):
            done, missing, _ = tr.translate_batch("SYS", cues, 0, 10, set())
        self.assertEqual(missing, [])
        self.assertEqual(len(calls), 2)
        retry = calls[1][1].split("<translate>")[1].split("</translate>")[0]
        self.assertEqual(sorted(json.loads(l)["id"] for l in retry.strip().splitlines()), [2, 3])
        self.assertEqual(done[1], movietsub.clean("VỊ " + cues[1].text))

    def test_stubborn_english_counts_as_failed(self):
        tr = Translator(Settings(api_key="k"))
        cues = parse_srt(read_text(SAMPLE))

        def ask(self_, system, user, json_reply=False, schema=None):
            block = re.search(r"<translate>\n(.*?)\n</translate>", user, re.S).group(1)
            items = [json.loads(line) for line in block.splitlines()]
            return json.dumps({"translations": [{"id": it["id"], "text": it["text"]} for it in items]})
        with fake_model(ask=ask):
            done, missing, err = tr.translate_batch("SYS", cues, 0, 5, set())
        self.assertEqual(len(done) + len(missing), 5)
        self.assertGreaterEqual(len(missing), 3)
        self.assertIn("left in English", friendly_error(err))


class TranslatorTests(unittest.TestCase):
    def setUp(self):
        self.tr = Translator(Settings(api_key="test-key", workers=4))
        self.cues = parse_srt(read_text(SAMPLE))

    def test_defaults(self):
        self.assertEqual(self.tr.endpoint, DEFAULT_ENDPOINT)
        self.assertEqual((self.tr.model, self.tr.batch, self.tr.workers), ("auto", 20, 4))
        o = Translator(Settings(endpoint="https://openrouter.ai/api/v1/", api_key="k"))
        self.assertEqual((o.model, o.batch), ("openrouter/free", 40))  # 50 free requests a day
        with self.assertRaises(movietsub.SetupError) as cm:
            Translator(Settings(endpoint="https://api.example.com/v1"))  # no default model
        self.assertIn("Load models", friendly_error(cm.exception))

    def test_missing_ids_are_retried(self):
        calls = []
        with fake_model(calls, drop_once={3, 7}):
            done, missing, _ = self.tr.translate_batch("SYS", self.cues, 0, 10, set())
        self.assertEqual(missing, [])
        self.assertEqual(len(calls), 2)
        self.assertIn('"id": 3', calls[1][1])
        self.assertNotIn('"id": 4,', calls[1][1].split("<translate>")[1].split("</translate>")[0])
        self.assertEqual(done[2], "VỊ " + self.cues[2].text)

    def test_song_cues_are_never_sent(self):
        last = len(self.cues)
        with fake_model(ask=AssertionError("no call expected")):
            done, missing, _ = self.tr.translate_batch("SYS", self.cues, last - 10, last,
                                                       set(range(last - 10, last)))
        self.assertEqual((done, missing), ({}, []))

    def test_bad_json_gives_up_after_three_tries(self):
        with mock.patch.object(Translator, "ask", return_value="not json") as ask:
            done, missing, err = self.tr.translate_batch("SYS", self.cues, 0, 5, set())
        self.assertEqual(ask.call_count, 3)
        self.assertEqual(len(missing), 5)
        self.assertIsInstance(err, ValueError)

    def test_auth_and_payment_errors_are_not_retried(self):
        for status in (401, 402):
            with fake_model(ask=APIError(status, "boom")) as ask:
                with self.assertRaises(APIError):
                    self.tr.translate_batch("SYS", self.cues, 0, 5, set())
            self.assertEqual(ask.call_count, 1)

    def test_server_error_is_retried(self):
        side = [APIError(500, "boom"), fake_ask()]

        def ask(self_, *a, **k):
            f = side.pop(0)
            if isinstance(f, Exception):
                raise f
            return f(self_, *a, **k)
        with fake_model(ask=ask):
            done, missing, _ = self.tr.translate_batch("SYS", self.cues, 0, 5, set())
        self.assertEqual((len(done), missing), (5, []))

    def test_friendly_errors(self):
        self.assertIn("API key", friendly_error(APIError(401, "bad")))
        self.assertIn("isn't free", friendly_error(APIError(402, "credits")))
        self.assertIn("settings/privacy", friendly_error(APIError(404, "No endpoints found matching your data policy")))
        self.assertIn("Progress is saved", friendly_error(APIError(429, "limit", quota=True)))
        self.assertIn("internet", friendly_error(movietsub.ConnectionFailed("refused")))

    def test_parse_reply(self):
        p = movietsub.parse_reply
        self.assertEqual(p('{"a": 1}'), {"a": 1})
        self.assertEqual(p('<think>{"no": 1}</think> ok ```json\n{"a": 2}\n``` bye'), {"a": 2})
        self.assertEqual(p('[{"id": 1}]'), [{"id": 1}])
        with self.assertRaises(ValueError):
            p("I can't help with that.")


class TranslateFileTests(unittest.TestCase):
    def run_file(self, translate_songs=False, **ask_kwargs):
        tr = Translator(Settings(api_key="test-key", workers=8, translate_songs=translate_songs))
        logs = []
        with tempfile.TemporaryDirectory() as d, fake_model(**ask_kwargs):
            dst = Path(d) / "out.vi.srt"
            result = translate_file(tr, SAMPLE, dst, log=logs.append)
            raw = dst.read_bytes()
            out = parse_srt(read_text(dst))
        return result, raw, out, logs

    def test_full_file_keeps_timings_and_songs(self):
        result, raw, out, logs = self.run_file()
        src = parse_srt(read_text(SAMPLE))
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))  # UTF-8 BOM for picky players
        self.assertIn(b"\r\n", raw)
        self.assertEqual(len(out), len(src))
        self.assertEqual(result["failed"], 0)
        for a, b in zip(src, out):
            self.assertEqual((a.start, a.end), (b.start, b.end))
            if is_song(a.text):
                self.assertEqual(b.text, a.text)  # lyrics untouched
            else:
                self.assertEqual(b.text, movietsub.clean("VỊ " + a.text))
        self.assertTrue(any("32 song cues kept" in l for l in logs), logs[:2])

    def test_translate_songs_option(self):
        _, _, out, _ = self.run_file(translate_songs=True)
        self.assertEqual(out[-1].text, "VỊ <i>♪ Forever. ♪</i>")

    def test_song_rule_and_brief_in_prompt(self):
        calls = []
        with tempfile.TemporaryDirectory() as d, fake_model(calls):
            translate_file(Translator(Settings(api_key="k", limit=20)), SAMPLE, Path(d) / "o.srt",
                           log=lambda s: None)
        system = calls[1][0]
        self.assertIn(movietsub.SONG_KEEP, system)
        self.assertIn("<translation_brief>\nBRIEF\n</translation_brief>", system)

    def test_cancel(self):
        tr = Translator(Settings(api_key="k", workers=2))
        with tempfile.TemporaryDirectory() as d, fake_model(delay=0.05):
            threading.Timer(0.3, tr.cancel.set).start()
            dst = Path(d) / "o.srt"
            with self.assertRaises(Cancelled):
                translate_file(tr, SAMPLE, dst, log=lambda s: None)
            self.assertFalse(dst.exists())

    def test_ads_are_removed_from_output(self):
        with tempfile.TemporaryDirectory() as d, fake_model():
            dst = Path(d) / "t.vi.srt"
            translate_file(Translator(Settings(api_key="k")), TOGETHER, dst, log=lambda s: None)
            out = parse_srt(read_text(dst))
        src = parse_srt(read_text(TOGETHER))
        self.assertEqual(len(out), len(src) - 2)
        self.assertEqual(out[0].text, "VỊ Simon!")
        self.assertEqual(out[0].start, src[2].start)

    def test_brief_failure_is_not_fatal(self):
        real = fake_ask()

        def ask(self_, system, user, json_reply=False, schema=None):
            if system == BRIEF_PROMPT:  # e.g. a small-context free model
                raise APIError(400, "context length exceeded")
            return real(self_, system, user)
        with tempfile.TemporaryDirectory() as d, fake_model(ask=ask):
            logs = []
            result = translate_file(Translator(Settings(api_key="k", limit=10)), SAMPLE,
                                    Path(d) / "o.srt", log=logs.append)
        self.assertEqual(result["failed"], 0)
        self.assertTrue(any("translating without one" in l for l in logs))

    def test_mostly_failed_run_saves_nothing(self):
        tr = Translator(Settings(api_key="k", workers=4))
        with tempfile.TemporaryDirectory() as d, fake_model(ask=lambda *a, **k: "garbage"):
            dst = Path(d) / "Kohen.vi.srt"
            dst.write_text("GOOD TRANSLATION", encoding="utf-8")
            with self.assertRaises(movietsub.TranslationFailed) as cm:
                translate_file(tr, SAMPLE, dst, log=lambda s: None)
            self.assertEqual(dst.read_text(encoding="utf-8"), "GOOD TRANSLATION")
        self.assertIn("Nothing was saved", str(cm.exception))
        self.assertIn("untouched", str(cm.exception))

    def test_unexpected_brief_error_is_fatal(self):
        with tempfile.TemporaryDirectory() as d, fake_model(ask=RuntimeError("decompressing")):
            with self.assertRaises(RuntimeError):
                translate_file(Translator(Settings(api_key="k")), SAMPLE, Path(d) / "o.srt",
                               log=lambda s: None)
            self.assertFalse((Path(d) / "o.srt").exists())


class TitleTests(unittest.TestCase):
    def test_guess_title(self):
        g = lambda n: movietsub.guess_title(Path(n))  # noqa: E731
        self.assertEqual(g("Obsession.2026.1080p.en.srt"), "Obsession (2026)")
        self.assertEqual(g("Together (2025)-en.srt"), "Together (2025)")
        self.assertEqual(g("Kohen-en.srt"), "Kohen")
        self.assertEqual(g("The.Dark.Knight.2008.1080p.BluRay.x264-YIFY.en.srt"), "The Dark Knight (2008)")
        self.assertEqual(g("Blade.Runner.2049.2017.2160p.srt"), "Blade Runner 2049 (2017)")
        self.assertEqual(g("1917.2019.1080p.srt"), "1917 (2019)")
        self.assertEqual(g("Spirited Away (2001) [1080p].srt"), "Spirited Away (2001)")

    def test_title_reaches_brief_and_prompt_only_when_given(self):
        calls = []
        with tempfile.TemporaryDirectory() as d, fake_model(calls):
            translate_file(Translator(Settings(api_key="k", limit=20)), SAMPLE, Path(d) / "a.srt",
                           log=lambda s: None, title="Obsession (2026)")
            with_title = list(calls)
            calls.clear()
            translate_file(Translator(Settings(api_key="k", limit=20)), SAMPLE, Path(d) / "b.srt",
                           log=lambda s: None)
        self.assertIn("Obsession (2026)", with_title[0][1])  # brief request
        self.assertIn("Obsession (2026)", with_title[1][0])  # translation system prompt
        self.assertIn("only a hint", with_title[1][0])
        self.assertFalse(any("Film title" in s or "Film title" in u for s, u in calls))


class ResumeTests(unittest.TestCase):
    def test_cancelled_run_resumes_without_redoing_work(self):
        with tempfile.TemporaryDirectory() as d:
            cache, dst = Path(d) / "cache", Path(d) / "o.vi.srt"
            settings = Settings(api_key="k", workers=1, limit=300, cache_dir=cache)
            # run 1: Cancel is pressed during the 3rd batch (brief + 2 batches finished)
            calls1, real = [], fake_ask()
            tr1 = Translator(settings)

            def ask1(self_, system, user, json_reply=False, schema=None):
                calls1.append(system)
                if len(calls1) == 4:
                    tr1.cancel.set()
                return real(self_, system, user)
            with fake_model(ask=ask1), self.assertRaises(Cancelled):
                translate_file(tr1, SAMPLE, dst, log=lambda s: None)
            self.assertFalse(dst.exists())
            self.assertEqual(len(list(cache.glob("*.json"))), 1)
            # run 2: same file and settings - no new brief, only the remaining batches
            calls2, logs = [], []
            with fake_model(calls2):
                result = translate_file(Translator(settings), SAMPLE, dst, log=logs.append)
            n_batches = len(make_batches(parse_srt(read_text(SAMPLE))[:300], 20))
            self.assertFalse(any(s == BRIEF_PROMPT for s, _ in calls2))
            self.assertEqual(len(calls2), n_batches - 2)  # both finished batches were kept
            self.assertTrue(any("resuming" in l for l in logs))
            self.assertEqual(result["failed"], 0)
            out = parse_srt(read_text(dst))
            self.assertTrue(all(o.text.startswith("VỊ ") or is_song(o.text) for o in out))
            self.assertFalse(list(cache.glob("*.json")))  # finished: cache removed

    def test_different_title_or_model_does_not_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            t1 = Translator(Settings(api_key="k", cache_dir=d))
            a = movietsub.cache_path(t1, SAMPLE, "A")
            self.assertNotEqual(a, movietsub.cache_path(t1, SAMPLE, "B"))
            self.assertNotEqual(a, movietsub.cache_path(Translator(Settings(api_key="k", cache_dir=d, model="m")), SAMPLE, "A"))
            self.assertIsNone(movietsub.cache_path(Translator(Settings(api_key="k")), SAMPLE, "A"))


# ------------------------------------------------------------------ fake service over real HTTP

class FakeService:
    """A local HTTP server that acts like freellmapi or OpenRouter (/v1/chat/completions,
    /v1/models). `reject`: request fields answered with HTTP 400; `quota_after`: after that many
    chat calls every call gets a 429 asking to wait a day (a used-up free tier)."""

    def __init__(self, reject=(), wrap_reply=False, token="secret-token", web_pages=False,
                 fail_first=0, retry_after="0", quota_after=None, priced=False, no_params_404=(),
                 max_cues=None, max_tokens_limit=None):
        self.reject, self.wrap_reply, self.token = set(reject), wrap_reply, token
        self.web_pages = web_pages  # like freellmapi: every non-API path serves the web UI (HTTP 200)
        self.fail_first, self.retry_after = fail_first, retry_after  # first N chat calls get a 429
        self.quota_after, self.priced = quota_after, priced
        self.no_params_404 = set(no_params_404)  # OpenRouter: 404 when no free endpoint takes a field
        self.max_cues = max_cues  # requests with more cues than this get 413 (a small free tier)
        self.max_tokens_limit = max_tokens_limit  # 413 when more output than this is reserved
        self.chats = 0
        self.requests: list[tuple[str, dict, dict]] = []  # (path, headers, body)
        svc = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send_json(self, code, obj, headers=()):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                for k, v in headers:
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def web_page(self):
                if svc.web_pages and not self.path.startswith("/v1"):
                    data = b"<!doctype html><html><body>FreeLLMAPI</body></html>"
                    self.send_response(200)
                    self.send_header("content-type", "text/html")
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return True
                return False

            def authorized(self):
                return self.headers.get("authorization") == f"Bearer {svc.token}"

            def do_GET(self):
                svc.requests.append((self.path, dict(self.headers), {}))
                if self.web_page():
                    return
                if not self.authorized():
                    return self.send_json(401, {"error": {"message": "bad token"}})
                if self.path.startswith("/v1/models"):
                    if svc.priced:  # OpenRouter-style list with prices and output types
                        free, paid = {"prompt": "0", "completion": "0"}, {"prompt": "0.000002", "completion": "0.00001"}
                        text, music = {"output_modalities": ["text"]}, {"output_modalities": ["audio"]}
                        data = [{"id": "big/model", "pricing": paid, "architecture": text},
                                {"id": "google/gemma-4-31b-it:free", "pricing": free, "architecture": text},
                                {"id": "openrouter/free", "pricing": free, "architecture": text},
                                {"id": "google/lyria-3-pro-preview", "pricing": free, "architecture": music}]
                    else:
                        data = [{"id": m, "object": "model"} for m in ("gemini-2.5-flash", "auto", "llama-3.3-70b")]
                    return self.send_json(200, {"object": "list", "data": data})
                self.send_json(404, {"error": {"message": "nope"}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                svc.requests.append((self.path, dict(self.headers), body))
                if self.web_page():
                    return
                if not self.authorized():
                    return self.send_json(401, {"error": {"message": "bad token"}})
                if self.path != "/v1/chat/completions":
                    return self.send_json(404, {"error": {"message": "unknown path"}})
                for field in svc.reject:
                    if field in body:
                        return self.send_json(400, {"error": {"message": f"{field}: Extra inputs are not permitted"}})
                for field in svc.no_params_404:
                    if field in body:
                        return self.send_json(404, {"error": {"message": "No endpoints found that can handle the requested parameters."}})
                if svc.fail_first > 0:
                    svc.fail_first -= 1
                    return self.send_json(429, {"error": {"message": "slow down"}}, [("retry-after", svc.retry_after)])
                user = body["messages"][-1]["content"]
                if svc.max_tokens_limit and body.get("max_tokens", 0) > svc.max_tokens_limit:
                    return self.send_json(413, {"error": {"message": "The request is too large for every routed candidate. Retrying will not help."}})
                if svc.max_cues and user.count('{"id"') > svc.max_cues:
                    return self.send_json(413, {"error": {"message": "The request is too large for every routed candidate. Retrying will not help."}})
                if svc.quota_after is not None and svc.chats >= svc.quota_after:
                    return self.send_json(429, {"error": {"message": "free-models-per-day limit reached"}},
                                          [("retry-after", "86400")])
                svc.chats += 1
                msgs = body["messages"]
                text = svc.answer(msgs[0]["content"], msgs[-1]["content"])
                self.send_json(200, {"id": "c1", "object": "chat.completion", "created": 0,
                                     "model": body["model"] + "-served", "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": text}}],
                                     "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, system: str, user: str) -> str:
        if "lead subtitler" in system:
            return "BRIEF"
        block = re.search(r"<translate>\n(.*?)\n</translate>", user, re.S).group(1)
        items = [json.loads(line) for line in block.splitlines()]
        reply = json.dumps({"translations": [
            {"id": it["id"], "speaker": "A", "listener": "B", "text": "VỊ " + it["text"]} for it in items]},
            ensure_ascii=False)
        if self.wrap_reply:  # what many free models do despite being asked for bare JSON
            reply = f"<think>hmm, who is talking...</think>\nSure! Here you go:\n```json\n{reply}\n```"
        return reply

    def bodies(self, path="/v1/chat/completions"):
        return [b for p, _, b in self.requests if p == path]

    def close(self):
        self.server.shutdown()


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.services = []
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        for s in self.services:
            s.close()
        self.tmp.cleanup()

    def service(self, **kw) -> FakeService:
        svc = FakeService(**kw)
        self.services.append(svc)
        return svc

    def test_freellmapi_like_service(self):
        svc = self.service(reject={"response_format"}, wrap_reply=True)
        tr = Translator(Settings(endpoint=svc.url, api_key="secret-token", workers=4))
        self.assertEqual(tr.endpoint, svc.url + "/v1")  # /v1 added
        self.assertEqual(tr.model, "auto")
        self.assertEqual(tr.list_models()[0], "auto")  # auto routing listed first
        logs = []
        result = translate_file(tr, SAMPLE, self.d / "o.srt", log=logs.append)
        out = parse_srt(read_text(self.d / "o.srt"))
        self.assertEqual(result["failed"], 0, logs[-5:])
        self.assertEqual(out[1].text, "VỊ You're the only\nperson that I've ever...")  # 46 chars: split
        self.assertTrue(is_song(out[-1].text))  # songs still kept
        self.assertEqual(svc.bodies()[-1]["model"], "auto")
        self.assertNotIn("response_format", svc.bodies()[-1])
        self.assertTrue(any("doesn't support format" in l for l in logs))
        self.assertTrue(any("answered by: auto-served" in l for l in logs))

    def test_openrouter_free_models_and_parameter_404(self):
        svc = self.service(priced=True, no_params_404={"response_format"})
        tr = Translator(Settings(endpoint=svc.url + "/v1", api_key="secret-token", model="openrouter/free",
                                 limit=40))
        self.assertEqual(tr.list_models(), ["openrouter/free", "google/gemma-4-31b-it:free"])
        result = translate_file(tr, SAMPLE, self.d / "o.srt", log=lambda s: None)
        self.assertEqual(result["failed"], 0)
        self.assertNotIn("response_format", svc.bodies()[-1])  # dropped after the 404

    def test_wrong_key(self):
        svc = self.service()
        tr = Translator(Settings(endpoint=svc.url, api_key="wrong"))
        with self.assertRaises(APIError) as cm:
            translate_file(tr, SAMPLE, self.d / "o.srt", log=lambda s: None)
        self.assertIn("rejected the API key", friendly_error(cm.exception, tr))
        self.assertFalse(svc.bodies())  # caught by the check, before any chat call

    def test_used_up_quota_stops_and_resumes_later(self):
        svc = self.service(quota_after=3)  # brief + 2 batches, then the day's free requests are gone
        settings = Settings(endpoint=svc.url, api_key="secret-token", workers=1, limit=200,
                            cache_dir=self.d / "cache")
        tr = Translator(settings)
        t = time.time()
        with self.assertRaises(APIError) as cm:
            translate_file(tr, SAMPLE, self.d / "o.srt", log=lambda s: None)
        self.assertLess(time.time() - t, 10)  # no waiting out a day, no hammering every batch
        self.assertTrue(cm.exception.quota)
        self.assertIn("Progress is saved", friendly_error(cm.exception, tr))
        time.sleep(0.5)  # let the request already in flight when the limit hit come back
        sent = len(svc.bodies())
        self.assertLessEqual(sent, 5)  # at most the next queued batch also hit the limit
        svc.quota_after = None  # the next day
        logs = []
        result = translate_file(Translator(settings), SAMPLE, self.d / "o.srt", log=logs.append)
        self.assertEqual(result["failed"], 0)
        self.assertIn("  resuming an unfinished earlier run (40 cues already translated)", logs)
        self.assertEqual(len(svc.bodies()) - sent, len(make_batches(parse_srt(read_text(SAMPLE))[:200], 20)) - 2)

    def test_too_large_requests_go_on_in_small_pieces(self):
        svc = self.service(max_cues=20)  # 20 to translate + 32 context cues is too much
        tr = Translator(Settings(endpoint=svc.url, api_key="secret-token", limit=60))
        logs = []
        result = translate_file(tr, SAMPLE, self.d / "o.srt", log=logs.append)
        self.assertEqual(result["failed"], 0, logs)
        self.assertTrue(all(o.text.startswith("VỊ ") or is_song(o.text)
                            for o in parse_srt(read_text(self.d / "o.srt"))))
        self.assertTrue(any(b.get("response_format") for b in svc.bodies()[-3:]))  # no feature dropped

    def test_too_large_because_of_reserved_output(self):
        svc = self.service(max_tokens_limit=8000)  # like Groq's free tier behind freellmapi
        tr = Translator(Settings(endpoint=svc.url, api_key="secret-token", limit=60))
        result = translate_file(tr, SAMPLE, self.d / "o.srt", log=lambda s: None)
        self.assertEqual(result["failed"], 0)
        self.assertNotIn("max_tokens", svc.bodies()[-1])
        self.assertIn("response_format", svc.bodies()[-1])  # only the culprit is dropped
        self.assertLessEqual(len(svc.bodies()), 1 + 3 + 2)  # brief, 3 batches, 2 rejected tries at most

    def test_rate_limit_is_retried(self):
        svc = self.service(fail_first=2, retry_after="0")
        c = movietsub.OpenAICompat(svc.url + "/v1", "secret-token")
        r = c.chat({"model": "auto", "messages": [{"role": "system", "content": "lead subtitler"},
                                                  {"role": "user", "content": "x"}]})
        self.assertEqual(r["choices"][0]["message"]["content"], "BRIEF")
        self.assertEqual(len(svc.bodies()), 3)

    def test_web_page_and_errors(self):
        svc = self.service(web_pages=True)
        with self.assertRaises(movietsub.NotAnAPI):
            movietsub.OpenAICompat(svc.url + "/models/chat", "secret-token").models()
        with self.assertRaises(APIError) as cm:
            movietsub.OpenAICompat(svc.url + "/v1", "wrong").models()
        self.assertEqual(cm.exception.status_code, 401)
        self.assertIn("bad token", cm.exception.message)

    def test_unreachable(self):
        c = movietsub.OpenAICompat("http://127.0.0.1:9/v1", "k", timeout=2, max_retries=0)
        with self.assertRaises(movietsub.ConnectionFailed):
            c.models()

    def test_endpoint_normalization(self):
        n = movietsub.normalize_endpoint
        self.assertEqual(n(None), DEFAULT_ENDPOINT)
        self.assertEqual(n("http://localhost:31415/models/chat"), "http://localhost:31415/v1")
        self.assertEqual(n("localhost:31415"), "http://localhost:31415/v1")
        self.assertEqual(n("http://127.0.0.1:3001/v1/chat/completions"), "http://127.0.0.1:3001/v1")
        self.assertEqual(n("https://openrouter.ai/api/v1/"), "https://openrouter.ai/api/v1")
        self.assertEqual(n("openrouter.ai/api/v1"), "https://openrouter.ai/api/v1")
        self.assertEqual(n("https://llm.example.com/custom"), "https://llm.example.com/custom")

    def test_users_page_address_just_works(self):
        """The freellmapi mix-up: its page address (/models/chat) entered as the Endpoint."""
        svc = self.service(web_pages=True)
        tr = Translator(Settings(endpoint=svc.url + "/models/chat", api_key="secret-token", limit=50))
        self.assertEqual(translate_file(tr, SAMPLE, self.d / "o.srt", log=lambda s: None)["failed"], 0)

    def test_remote_web_page_stops_before_translating(self):
        svc = self.service(web_pages=True)
        tr = Translator(Settings(endpoint=svc.url, api_key="secret-token"))
        tr.endpoint = svc.url + "/models/chat"  # as if a remote URL couldn't be fixed up
        tr.client = movietsub.OpenAICompat(tr.endpoint, "secret-token", max_retries=0)
        dst = self.d / "Kohen.vi.srt"
        dst.write_text("GOOD TRANSLATION", encoding="utf-8")
        with self.assertRaises(movietsub.EndpointError) as cm:
            translate_file(tr, SAMPLE, dst, log=lambda s: None)
        self.assertEqual(dst.read_text(encoding="utf-8"), "GOOD TRANSLATION")
        self.assertIn("/v1", friendly_error(cm.exception))
        self.assertFalse(svc.bodies("/models/chat/chat/completions"))  # stopped before any chat call


# ------------------------------------------------------------------ the window

class GuiTests(unittest.TestCase):
    """Drives the real window (no mainloop)."""

    def setUp(self):
        import gui
        self.gui = gui
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.patches = [mock.patch.object(gui, "CONFIG", self.d / "cfg" / "config.json"),
                        mock.patch.object(gui.messagebox, "showerror")]
        self.showerror = [p.start() for p in self.patches][1]
        self.root = gui.TkinterDnD.Tk()

    def tearDown(self):
        self.root.destroy()
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def app(self, files=(), limit=None):
        return self.gui.App(self.root, list(files), autostart=False, exit_when_done=False, limit=limit)

    def film(self, name="Film.en.srt") -> Path:
        src = self.d / name
        src.write_bytes(SAMPLE.read_bytes())
        return src

    def test_window_end_to_end(self):
        src = self.film()
        with fake_model():
            app = self.app([src, src, self.d / "nope.txt"])
            self.assertEqual(app.files, [src])  # de-duplicated, non-.srt ignored
            self.assertEqual((app.endpoint.get(), app.model.get()), (DEFAULT_ENDPOINT, "auto"))
            app.api_key.set("test-key")
            app.start()
            self.assertEqual(str(app.btn_go["state"]), "disabled")
            wait_for(self.root, lambda: not app.running)
        self.assertEqual(app.status["text"], "Done - 1 file translated")
        self.assertEqual(str(app.btn_open["state"]), "normal")
        self.showerror.assert_not_called()
        self.assertEqual(len(parse_srt(read_text(self.d / "Film.vi.srt"))), 1720)
        cfg = json.loads(self.gui.CONFIG.read_text())
        self.assertEqual(cfg["endpoint"], DEFAULT_ENDPOINT)
        self.assertEqual(cfg["connections"][DEFAULT_ENDPOINT]["api_key"], "test-key")
        self.assertFalse(list((self.d / "cfg" / "cache").glob("*.json")))  # done: no leftovers

    def test_window_shows_api_errors(self):
        with fake_model(ask=APIError(401, "bad token")):
            app = self.app([SAMPLE], limit=5)
            app.api_key.set("bad-key")
            app.start()
            wait_for(self.root, lambda: not app.running, 10)
        self.assertEqual(app.status["text"], "Failed")
        self.showerror.assert_called_once()
        self.assertIn("API key", self.showerror.call_args[0][1])
        self.assertEqual(str(app.btn_go["state"]), "normal")

    def test_window_reports_failure_not_done(self):
        src = self.film("Kohen-en.srt")
        (self.d / "Kohen.vi.srt").write_text("GOOD", encoding="utf-8")
        with fake_model(ask=lambda *a, **k: "garbage"):
            app = self.app([src], limit=60)
            app.start()
            wait_for(self.root, lambda: not app.running, 20)
        self.assertEqual(app.status["text"], "Failed")
        self.assertIn("Nothing was saved", self.showerror.call_args[0][1])
        self.assertEqual((self.d / "Kohen.vi.srt").read_text(encoding="utf-8"), "GOOD")

    def test_window_connections_and_model_loading(self):
        svc = FakeService(wrap_reply=True)
        try:
            app = self.app([self.film()], limit=40)
            self.assertIn("https://openrouter.ai/api/v1", app.endpoint_box["values"])  # presets
            app.endpoint.set("https://openrouter.ai/api/v1")
            app.switch_endpoint()
            self.assertEqual(app.model.get(), "openrouter/free")
            app.api_key.set("openrouter-key")
            # a new endpoint never inherits another endpoint's key
            app.endpoint.set(svc.url.replace("http://", ""))  # no scheme, no /v1: both fixed up
            app.switch_endpoint()
            self.assertEqual(app.api_key.get(), "")
            self.assertEqual(app.model.get(), "auto")  # local service: freellmapi-style default
            app.api_key.set("secret-token")
            app.load_models()
            wait_for(self.root, lambda: "llama-3.3-70b" in app.model_box["values"], 10)
            self.assertEqual(list(app.model_box["values"]), ["auto", "gemini-2.5-flash", "llama-3.3-70b"])
            self.assertIn("3 free models available", app.log_box.get("1.0", "end"))
            app.model.set("gemini-2.5-flash")
            app.start()
            wait_for(self.root, lambda: not app.running)
            self.showerror.assert_not_called()
            self.assertEqual(app.status["text"], "Done - 1 file translated")
            self.assertEqual(svc.bodies()[-1]["model"], "gemini-2.5-flash")
            self.assertEqual(parse_srt(read_text(self.d / "Film.vi.srt"))[0].text, "VỊ Ever since we...")
            # picking OpenRouter again restores its own key
            app.endpoint.set("https://openrouter.ai/api/v1")
            app.switch_endpoint()
            self.assertEqual(app.api_key.get(), "openrouter-key")
            app.remember()
            cfg = json.loads(self.gui.CONFIG.read_text())
            local = svc.url.replace("http://", "")
            self.assertEqual(cfg["connections"][local]["model"], "gemini-2.5-flash")
            self.assertEqual(cfg["connections"][local]["api_key"], "secret-token")
            self.assertEqual(cfg["connections"]["https://openrouter.ai/api/v1"]["api_key"], "openrouter-key")
            self.assertEqual(cfg["endpoint"], "https://openrouter.ai/api/v1")
        finally:
            svc.close()

    def test_window_title_editing(self):
        calls = []
        src = self.film("Obsession.2026.1080p.en.srt")
        with fake_model(calls), mock.patch.object(self.gui.simpledialog, "askstring",
                                                  return_value="Obsession (2026 film)"):
            app = self.app([src], limit=30)
            self.assertEqual(app.titles[src], "Obsession (2026)")  # guessed from the name
            self.assertIn("Obsession (2026)", app.listbox.get(0))
            app.edit_title(index=0)
            self.assertIn("Obsession (2026 film)", app.listbox.get(0))
            app.start()
            wait_for(self.root, lambda: not app.running, 20)
        self.assertEqual(app.status["text"], "Done - 1 file translated")
        self.assertIn("Obsession (2026 film)", calls[0][1])

    def test_feedback(self):
        app = self.app()
        app.log("Film.en.srt: 40 cues  [auto]")
        app.log("  !! 3 cues kept in English (error 413)")
        app.api_key.set("sk-secret-key")
        with mock.patch.object(self.gui.webbrowser, "open") as browser:
            app.open_feedback()
            win = app.feedback_window
            text = next(w for w in win.winfo_children()[0].winfo_children() if isinstance(w, self.gui.tk.Text))
            text.insert("1.0", "Line 12 uses 'bạn' between a married couple.")
            go = [w for w in win.winfo_children()[0].winfo_children()[-1].winfo_children()
                  if w.cget("text") == "Open on GitHub"][0]
            go.invoke()
        url = browser.call_args[0][0]
        from urllib.parse import parse_qs, urlparse
        q = parse_qs(urlparse(url).query)
        self.assertTrue(url.startswith("https://github.com/Senrade/Movietsub/issues/new?"))
        self.assertEqual(q["title"][0], "[Bad translation] Line 12 uses 'bạn' between a married couple.")
        self.assertIn("3 cues kept in English", q["body"][0])
        self.assertIn(f"Movietsub {movietsub.__version__}", q["body"][0])
        self.assertNotIn("sk-secret-key", url)

    def test_feedback_url_stays_short(self):
        title, body = self.gui.feedback_report("Something doesn't work", "It broke", "", "auto",
                                               "\n".join(f"line {i} " + "x" * 200 for i in range(100)))
        self.assertEqual(body.count("line "), self.gui.LOG_LINES)
        url = self.gui.issue_url(title, body)
        self.assertLessEqual(len(url), 7100)
        self.assertIn("log%20shortened", url)

    def test_drop_paths(self):
        sl = self.root.tk.splitlist
        dp = self.gui.drop_paths
        # File Explorer: Tcl list, names with spaces wrapped in braces
        self.assertEqual(dp("{C:/a b/Together (2025)-en.srt} C:/x/y.srt", True, sl),
                         [Path("C:/a b/Together (2025)-en.srt"), Path("C:/x/y.srt")])
        # VS Code / browsers: file URIs as text
        uri = "file:///c%3A/Users/Senrade/Sub%20Translation/test/Together%20%282025%29-en.srt"
        self.assertEqual(dp(uri + "\r\nfile:///C:/z.srt", False, sl),
                         [Path(r"c:\Users\Senrade\Sub Translation\test\Together (2025)-en.srt"),
                          Path("C:/z.srt")])
        self.assertEqual(dp('"C:\\a b\\c d.srt"', False, sl), [Path("C:/a b/c d.srt")])
        self.assertEqual(dp("file://server/share/x.srt", False, sl), [Path("//server/share/x.srt")])

    def test_window_drop_and_folder_rules(self):
        class Ev:
            def __init__(self, data, type_):
                self.data, self.type, self.action = data, type_, "copy"

        folder = self.d / "My Films (2025)"
        folder.mkdir()
        for n in ("A-en.srt", "A.vi.srt", "notes.txt"):
            (folder / n).write_text("1\n00:00:01,000 --> 00:00:02,000\nHi\n", encoding="utf-8")
        app = self.app()
        self.assertTrue(app.placeholder.winfo_manager())  # empty-list hint is shown
        app.on_drop(Ev("{%s}" % folder.as_posix(), "DND_Files"))  # whole folder
        self.assertEqual([f.name for f in app.files], ["A-en.srt"])  # .vi.srt skipped
        self.assertFalse(app.placeholder.winfo_manager())
        app.on_drop(Ev("{%s}" % (folder / "notes.txt").as_posix(), "DND_Files"))
        uri = "file:///" + (folder / "A.vi.srt").as_posix().replace(" ", "%20").replace("(", "%28")
        app.on_drop(Ev(uri, "DND_Text"))  # an explicit .vi.srt drop is allowed
        self.assertEqual([f.name for f in app.files], ["A-en.srt", "A.vi.srt"])
        self.assertIn("not an .srt subtitle file: notes.txt", app.log_box.get("1.0", "end"))
        self.assertEqual(app.last_dir, str(folder))
        app.remember()
        self.assertEqual(json.loads(self.gui.CONFIG.read_text())["last_dir"], str(folder))


class LightweightTests(unittest.TestCase):
    def test_no_sdk_at_all(self):
        import subprocess
        code = ("import sys; sys.path.insert(0, r'%s'); import gui, movietsub; "
                "print(any(m.split('.')[0] in ('anthropic', 'openai', 'httpx', 'httpx2', 'requests') "
                "for m in sys.modules))" % ROOT)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout.strip(), "False", out.stderr)

    def test_settings_of_the_old_app_name_are_carried_over(self):
        import gui
        with tempfile.TemporaryDirectory() as d:
            old = Path(d) / "SubTrans" / "config.json"
            old.parent.mkdir()
            old.write_text(json.dumps({"endpoint": "x", "connections": {"x": {"api_key": "k"}}}), encoding="utf-8")
            with mock.patch.object(gui, "CONFIG", Path(d) / "Movietsub" / "config.json"):
                self.assertEqual(gui.load_config()["connections"]["x"]["api_key"], "k")
                gui.save_config({"endpoint": "y"})
                self.assertEqual(gui.load_config(), {"endpoint": "y"})  # the new one wins from then on

    def test_old_config_is_carried_over_without_paid_connections(self):
        import gui
        old = {"provider": "openai", "profiles": {
            "anthropic": {"endpoint": "https://gw.example", "api_key": "gw-token", "model": "claude-opus-5-5"},
            "openai": {"endpoint": "http://localhost:31415/models/chat", "api_key": "free-key", "model": "auto:smart"}}}
        conns, current = gui.connections_from(old)
        self.assertEqual(current, "http://localhost:31415/models/chat")
        self.assertEqual(list(conns), ["http://localhost:31415/models/chat"])
        self.assertEqual(conns[current]["model"], "auto:smart")
        newer = {"endpoint": "", "connections": {"": {"api_key": "sk-ant"}, "https://gw.example": {
            "model": "claude-opus-5-5"}, "https://openrouter.ai/api/v1": {"api_key": "or"}}}
        conns, current = gui.connections_from(newer)
        self.assertEqual((list(conns), current), (["https://openrouter.ai/api/v1"], DEFAULT_ENDPOINT))


if __name__ == "__main__":
    unittest.main()
