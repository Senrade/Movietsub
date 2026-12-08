"""Offline tests: no API calls (Claude is replaced by a fake). Run: python -m unittest -v"""
from __future__ import annotations

import json
import re
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import anthropic  # noqa: E402
import httpx2  # noqa: E402

import subtrans  # noqa: E402
from subtrans import (  # noqa: E402
    BRIEF_PROMPT, Cancelled, Settings, Translator, default_output, format_srt, friendly_error,
    is_song, make_batches, parse_srt, read_text, translate_file,
)

SAMPLE = ROOT / "test" / "Obsession.2026.1080p.en.srt"


def fake_ask(calls: list | None = None, drop_once: set[int] | None = None, delay: float = 0):
    """Stand-in for Translator.ask: the brief is a fixed string, cues come back as 'VI <text>'."""
    dropped: set[int] = set()

    def ask(self, system, user, effort, schema=None):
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
            if drop_once and it["id"] in drop_once and it["id"] not in dropped:
                dropped.add(it["id"])  # simulate the model forgetting a cue the first time
                continue
            out.append({"id": it["id"], "text": "VI " + it["text"]})
        return json.dumps({"translations": out})

    return ask


def api_error(cls, status):
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx2.Response(status, request=req), body=None)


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


class TranslatorTests(unittest.TestCase):
    def setUp(self):
        self.tr = Translator(Settings(api_key="test-key", workers=4))
        self.cues = parse_srt(read_text(SAMPLE))

    def test_missing_ids_are_retried(self):
        calls = []
        with mock.patch.object(Translator, "ask", fake_ask(calls, drop_once={3, 7})):
            done, missing, _ = self.tr.translate_batch("SYS", self.cues, 0, 10, set())
        self.assertEqual(missing, [])
        self.assertEqual(len(calls), 2)
        self.assertIn('"id": 3', calls[1][1])
        self.assertNotIn('"id": 4,', calls[1][1].split("<translate>")[1].split("</translate>")[0])
        self.assertEqual(done[2], "VI " + self.cues[2].text)

    def test_song_cues_are_never_sent(self):
        last = len(self.cues)
        with mock.patch.object(Translator, "ask", side_effect=AssertionError("no call expected")):
            done, missing, _ = self.tr.translate_batch("SYS", self.cues, last - 10, last,
                                                       set(range(last - 10, last)))
        self.assertEqual((done, missing), ({}, []))

    def test_bad_json_gives_up_after_three_tries(self):
        with mock.patch.object(Translator, "ask", return_value="not json") as ask:
            done, missing, err = self.tr.translate_batch("SYS", self.cues, 0, 5, set())
        self.assertEqual(ask.call_count, 3)
        self.assertEqual(len(missing), 5)
        self.assertIsInstance(err, ValueError)

    def test_auth_error_is_not_retried(self):
        with mock.patch.object(Translator, "ask", side_effect=api_error(anthropic.AuthenticationError, 401)) as ask:
            with self.assertRaises(anthropic.AuthenticationError):
                self.tr.translate_batch("SYS", self.cues, 0, 5, set())
        self.assertEqual(ask.call_count, 1)

    def test_server_error_is_retried(self):
        side = [api_error(anthropic.InternalServerError, 500), fake_ask()]
        def ask(self_, *a, **k):
            f = side.pop(0)
            if isinstance(f, Exception):
                raise f
            return f(self_, *a, **k)
        with mock.patch.object(Translator, "ask", ask):
            done, missing, _ = self.tr.translate_batch("SYS", self.cues, 0, 5, set())
        self.assertEqual((len(done), missing), (5, []))

    def test_friendly_errors(self):
        self.assertIn("API key", friendly_error(api_error(anthropic.AuthenticationError, 401)))
        self.assertIn("internet", friendly_error(anthropic.APIConnectionError(
            request=httpx2.Request("POST", "https://x.y"))))


class TranslateFileTests(unittest.TestCase):
    def run_file(self, translate_songs=False, **ask_kwargs):
        tr = Translator(Settings(api_key="test-key", workers=8, translate_songs=translate_songs))
        logs = []
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(Translator, "ask", fake_ask(**ask_kwargs)):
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
                self.assertEqual(b.text, subtrans.clean("VI " + a.text))
        self.assertTrue(any("32 song cues kept" in l for l in logs), logs[:2])

    def test_translate_songs_option(self):
        _, _, out, _ = self.run_file(translate_songs=True)
        self.assertEqual(out[-1].text, "VI <i>♪ Forever. ♪</i>")

    def test_song_rule_in_prompt(self):
        calls = []
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(Translator, "ask", fake_ask(calls)):
            translate_file(Translator(Settings(api_key="k", limit=20)), SAMPLE, Path(d) / "o.srt",
                           log=lambda s: None)
        system = calls[1][0]
        self.assertIn(subtrans.SONG_KEEP, system)
        self.assertIn("<translation_brief>\nBRIEF\n</translation_brief>", system)

    def test_cancel(self):
        tr = Translator(Settings(api_key="k", workers=2))
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(Translator, "ask", fake_ask(delay=0.05)):
            threading.Timer(0.3, tr.cancel.set).start()
            dst = Path(d) / "o.srt"
            with self.assertRaises(Cancelled):
                translate_file(tr, SAMPLE, dst, log=lambda s: None)
            self.assertFalse(dst.exists())


class GuiTests(unittest.TestCase):
    """Drives the real window (no mainloop) with the fake model."""

    def test_window_end_to_end(self):
        import gui

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(gui, "CONFIG", Path(d) / "cfg" / "config.json"), \
                mock.patch.object(Translator, "ask", fake_ask()), \
                mock.patch.object(gui.messagebox, "showerror") as showerror:
            src = Path(d) / "Film.en.srt"
            src.write_bytes(SAMPLE.read_bytes())
            root = gui.TkinterDnD.Tk()
            try:
                app = gui.App(root, [src, src, Path(d) / "nope.txt"], autostart=False,
                              exit_when_done=False, limit=None)
                self.assertEqual(app.files, [src])  # de-duplicated, non-.srt ignored
                app.api_key.set("test-key")
                app.start()
                self.assertEqual(str(app.btn_go["state"]), "disabled")
                deadline = time.time() + 30
                while app.running and time.time() < deadline:
                    root.update()
                    time.sleep(0.02)
                self.assertFalse(app.running)
                self.assertEqual(app.status["text"], "Done - 1 file translated")
                self.assertEqual(str(app.btn_open["state"]), "normal")
                showerror.assert_not_called()
                out = parse_srt(read_text(Path(d) / "Film.vi.srt"))
                self.assertEqual(len(out), 1720)
                cfg = json.loads(gui.CONFIG.read_text())
                self.assertEqual(cfg["endpoint"], "")
                self.assertEqual(cfg["connections"][""]["api_key"], "test-key")
                self.assertFalse(list((Path(d) / "cfg" / "cache").glob("*.json")))  # done: no leftovers
            finally:
                root.destroy()

    def test_window_shows_api_errors(self):
        import gui

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(gui, "CONFIG", Path(d) / "config.json"), \
                mock.patch.object(Translator, "ask", side_effect=api_error(anthropic.AuthenticationError, 401)), \
                mock.patch.object(gui.messagebox, "showerror") as showerror:
            root = gui.TkinterDnD.Tk()
            try:
                app = gui.App(root, [SAMPLE], autostart=False, exit_when_done=False, limit=5)
                app.api_key.set("bad-key")
                app.start()
                deadline = time.time() + 10
                while app.running and time.time() < deadline:
                    root.update()
                    time.sleep(0.02)
                self.assertEqual(app.status["text"], "Failed")
                showerror.assert_called_once()
                self.assertIn("API key", showerror.call_args[0][1])
                self.assertEqual(str(app.btn_go["state"]), "normal")
            finally:
                root.destroy()


TOGETHER = ROOT / "test" / "Together (2025)-en.srt"


class RealWorldFileTests(unittest.TestCase):
    """Cases found while testing with 'Together (2025)-en.srt' and real drag-and-drop."""

    def test_together_ads_and_name(self):
        cues = parse_srt(read_text(TOGETHER))
        self.assertEqual([c.text for c in cues if subtrans.is_ad(c.text)],
                         ["Downloaded from\nYTS.MX", "Official YIFY movies site:\nYTS.MX"])
        self.assertEqual(default_output(TOGETHER).name, "Together (2025).vi.srt")
        self.assertFalse(any(subtrans.is_ad(c.text) for c in parse_srt(read_text(SAMPLE))))

    def test_ads_are_removed_from_output(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(Translator, "ask", fake_ask()):
            dst = Path(d) / "t.vi.srt"
            translate_file(Translator(Settings(api_key="k")), TOGETHER, dst, log=lambda s: None)
            out = parse_srt(read_text(dst))
        src = parse_srt(read_text(TOGETHER))
        self.assertEqual(len(out), len(src) - 2)
        self.assertEqual(out[0].text, "VI Simon!")
        self.assertEqual(out[0].start, src[2].start)

    def test_more_output_names(self):
        for name, want in [("Movie_EN.srt", "Movie.vi.srt"), ("Movie.eng.sdh.srt", "Movie.vi.srt"),
                           ("Movie (2025) - en.srt", "Movie (2025).vi.srt"), ("Heaven.srt", "Heaven.vi.srt"),
                           ("Movie.2026.WEB.srt", "Movie.2026.WEB.vi.srt"), ("en.srt", "en.vi.srt")]:
            self.assertEqual(default_output(Path(name)).name, want, name)

    def test_drop_paths(self):
        import gui
        root = gui.TkinterDnD.Tk()
        try:
            sl = root.tk.splitlist
            # File Explorer: Tcl list, names with spaces wrapped in braces
            got = gui.drop_paths("{C:/a b/Together (2025)-en.srt} C:/x/y.srt", True, sl)
            self.assertEqual(got, [Path("C:/a b/Together (2025)-en.srt"), Path("C:/x/y.srt")])
            # VS Code / browsers: file URIs as text
            uri = "file:///c%3A/Users/Senrade/Sub%20Translation/test/Together%20%282025%29-en.srt"
            self.assertEqual(gui.drop_paths(uri + "\r\nfile:///C:/z.srt", False, sl),
                             [Path(r"c:\Users\Senrade\Sub Translation\test\Together (2025)-en.srt"),
                              Path("C:/z.srt")])
            # plain path text with spaces stays one path
            self.assertEqual(gui.drop_paths('"C:\\a b\\c d.srt"', False, sl), [Path("C:/a b/c d.srt")])
            self.assertEqual(gui.drop_paths("file://server/share/x.srt", False, sl),
                             [Path("//server/share/x.srt")])
        finally:
            root.destroy()

    def test_window_drop_and_folder_rules(self):
        import gui

        class Ev:
            def __init__(self, data, type_):
                self.data, self.type, self.action = data, type_, "copy"

        with tempfile.TemporaryDirectory() as d, mock.patch.object(gui, "CONFIG", Path(d) / "c.json"):
            folder = Path(d) / "My Films (2025)"
            folder.mkdir()
            for n in ("A-en.srt", "A.vi.srt", "notes.txt"):
                (folder / n).write_text("1\n00:00:01,000 --> 00:00:02,000\nHi\n", encoding="utf-8")
            root = gui.TkinterDnD.Tk()
            try:
                app = gui.App(root, [], autostart=False, exit_when_done=False, limit=None)
                self.assertTrue(app.placeholder.winfo_manager())  # empty-list hint is shown
                app.on_drop(Ev("{%s}" % folder.as_posix(), "DND_Files"))  # whole folder
                self.assertEqual([f.name for f in app.files], ["A-en.srt"])  # .vi.srt skipped
                self.assertFalse(app.placeholder.winfo_manager())
                app.on_drop(Ev("{%s}" % (folder / "notes.txt").as_posix(), "DND_Files"))
                uri = "file:///" + (folder / "A.vi.srt").as_posix().replace(" ", "%20").replace("(", "%28")
                app.on_drop(Ev(uri, "DND_Text"))  # an explicit .vi.srt drop is allowed
                self.assertEqual([f.name for f in app.files], ["A-en.srt", "A.vi.srt"])
                log = app.log_box.get("1.0", "end")
                self.assertIn("not an .srt subtitle file: notes.txt", log)
                self.assertEqual(app.last_dir, str(folder))
                app.remember()
                self.assertEqual(json.loads(gui.CONFIG.read_text())["last_dir"], str(folder))
            finally:
                root.destroy()


# ------------------------------------------------------------------ fake services over real HTTP

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402


class FakeService:
    """One local HTTP server that impersonates both a Claude gateway (/v1/messages, streamed)
    and an OpenAI-compatible proxy like freellmapi (/v1/chat/completions, /v1/models).
    `reject` lists request fields it answers with HTTP 400 (like a gateway that doesn't know them)."""

    def __init__(self, reject=(), wrap_reply=False, token="secret-token", web_pages=False,
                 formats=("anthropic", "openai"), fail_first=0, retry_after="0"):
        self.reject, self.wrap_reply, self.token = set(reject), wrap_reply, token
        self.web_pages = web_pages  # like freellmapi: every non-API path serves the web UI (HTTP 200)
        self.formats = set(formats)  # which API formats it speaks (the other route answers 404)
        self.fail_first, self.retry_after = fail_first, retry_after  # first N chat calls get a 429
        self.requests: list[tuple[str, dict, dict]] = []  # (path, headers, body)
        svc = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send_json(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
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
                h = {k.lower(): v for k, v in self.headers.items()}
                return h.get("authorization") == f"Bearer {svc.token}" or h.get("x-api-key") == svc.token

            def do_GET(self):
                svc.requests.append((self.path, dict(self.headers), {}))
                if self.web_page():
                    return
                if not self.authorized():
                    return self.send_json(401, {"type": "error", "error": {"type": "authentication_error", "message": "bad token"}})
                if self.path.startswith("/v1/models"):
                    return self.send_json(200, {"object": "list", "data": [
                        {"id": m, "object": "model", "created": 0, "owned_by": "x", "type": "model",
                         "display_name": m, "created_at": "2026-01-01T00:00:00Z"}
                        for m in ("gemini-2.5-flash", "auto", "llama-3.3-70b")]})
                self.send_json(404, {"error": {"message": "nope"}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                svc.requests.append((self.path, dict(self.headers), body))
                if self.web_page():
                    return
                if not self.authorized():
                    return self.send_json(401, {"type": "error", "error": {"type": "authentication_error", "message": "bad token"}})
                for field in svc.reject:
                    if field in body:
                        return self.send_json(400, {"type": "error", "error": {
                            "type": "invalid_request_error", "message": f"{field}: Extra inputs are not permitted"}})
                fmt = {"/v1/messages": "anthropic", "/v1/chat/completions": "openai"}.get(self.path)
                if fmt and fmt not in svc.formats:
                    return self.send_json(404, {"error": {"message": f"no route {self.path}"}})
                if fmt == "openai" and svc.fail_first > 0:
                    svc.fail_first -= 1
                    data = json.dumps({"error": {"message": "slow down", "code": "rate_limited"}}).encode()
                    self.send_response(429)
                    self.send_header("content-type", "application/json")
                    self.send_header("retry-after", svc.retry_after)
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if self.path == "/v1/messages":
                    system = " ".join(b["text"] for b in body["system"]) if isinstance(body["system"], list) else body["system"]
                    return self.stream_claude(svc.answer(system, body["messages"][-1]["content"]))
                if self.path == "/v1/chat/completions":
                    msgs = body["messages"]
                    text = svc.answer(msgs[0]["content"], msgs[-1]["content"])
                    return self.send_json(200, {"id": "c1", "object": "chat.completion", "created": 0,
                                                "model": body["model"], "choices": [{"index": 0, "finish_reason": "stop",
                                                "message": {"role": "assistant", "content": text}}],
                                                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})
                self.send_json(404, {"error": {"message": "unknown path"}})

            def stream_claude(self, text):
                events = [
                    ("message_start", {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",
                     "model": "m", "content": [], "stop_reason": None, "stop_sequence": None,
                     "usage": {"input_tokens": 10, "output_tokens": 1}}}),
                    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                     "usage": {"output_tokens": 5}}),
                    ("message_stop", {"type": "message_stop"}),
                ]
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for name, data in events:
                    self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, system: str, user: str) -> str:
        if "lead subtitler" in system:
            return "BRIEF"
        block = re.search(r"<translate>\n(.*?)\n</translate>", user, re.S).group(1)
        items = [json.loads(line) for line in block.splitlines()]
        reply = json.dumps({"translations": [
            {"id": it["id"], "speaker": "A", "listener": "B", "text": "VI " + it["text"]} for it in items]},
            ensure_ascii=False)
        if self.wrap_reply:  # what many free models do despite being asked for bare JSON
            reply = f"<think>hmm, who is talking...</think>\nSure! Here you go:\n```json\n{reply}\n```"
        return reply

    def bodies(self, path):
        return [b for p, _, b in self.requests if p == path]

    def close(self):
        self.server.shutdown()


class ProviderTests(unittest.TestCase):
    def test_claude_gateway_token_and_unsupported_features(self):
        svc = FakeService(reject={"output_config"})
        try:
            tr = Translator(Settings(endpoint=svc.url + "/v1/", api_key="secret-token", workers=4))
            self.assertEqual(tr.endpoint, svc.url)  # trailing /v1 removed for the Anthropic SDK
            with tempfile.TemporaryDirectory() as d:
                dst = Path(d) / "o.srt"
                logs = []
                result = translate_file(tr, SAMPLE, dst, log=logs.append)
                out = parse_srt(read_text(dst))
            self.assertEqual(result["failed"], 0)
            self.assertEqual(out[0].text, "VI Ever since we...")
            path, headers, _ = svc.requests[0]
            h = {k.lower(): v for k, v in headers.items()}
            self.assertEqual(h["authorization"], "Bearer secret-token")  # gateway token, both ways
            self.assertEqual(h["x-api-key"], "secret-token")
            later = svc.bodies("/v1/messages")[-1]
            self.assertNotIn("output_config", later)  # switched off after the first 400
            self.assertTrue(any("doesn't support" in l and "format" in l for l in logs), logs[-6:])
            self.assertIsNone(result["cost"])  # no price estimate for gateways
        finally:
            svc.close()

    def test_claude_gateway_rejects_wrong_token(self):
        svc = FakeService()
        try:
            tr = Translator(Settings(endpoint=svc.url, api_key="wrong"))
            with tempfile.TemporaryDirectory() as d, self.assertRaises(anthropic.AuthenticationError) as cm:
                translate_file(tr, SAMPLE, Path(d) / "o.srt", log=lambda s: None)
            msg = friendly_error(cm.exception, tr)
            self.assertIn(svc.url, msg)
            self.assertIn("token", msg)
        finally:
            svc.close()

    def test_official_api_never_drops_features(self):
        tr = Translator(Settings(api_key="k"))
        self.assertTrue(tr.official)
        self.assertEqual(str(tr.client.base_url).rstrip("/"), "https://api.anthropic.com")
        self.assertFalse(tr._drop_feature(Exception("output_config not supported")))

    def test_openai_compatible_like_freellmapi(self):
        svc = FakeService(reject={"response_format"}, wrap_reply=True)
        try:
            s = Settings(provider="openai", endpoint=svc.url, api_key="secret-token", workers=4, batch=20)
            tr = Translator(s)
            self.assertEqual(tr.endpoint, svc.url + "/v1")  # /v1 added
            self.assertEqual(tr.model, "auto")
            self.assertEqual(tr.list_models()[0], "auto")  # auto routing listed first
            with tempfile.TemporaryDirectory() as d:
                dst = Path(d) / "o.srt"
                logs = []
                result = translate_file(tr, SAMPLE, dst, log=logs.append)
                out = parse_srt(read_text(dst))
            self.assertEqual(result["failed"], 0, logs[-5:])
            self.assertEqual(out[1].text, "VI You're the only\nperson that I've ever...")  # 46 chars: split
            self.assertTrue(is_song(out[-1].text))  # songs still kept
            bodies = svc.bodies("/v1/chat/completions")
            self.assertEqual(bodies[-1]["model"], "auto")
            self.assertNotIn("response_format", bodies[-1])
            self.assertTrue(any("doesn't support format" in l for l in logs))
        finally:
            svc.close()

    def test_openai_needs_endpoint(self):
        with self.assertRaises(ValueError):
            Translator(Settings(provider="openai", api_key="k"))

    def test_parse_reply(self):
        p = subtrans.parse_reply
        self.assertEqual(p('{"a": 1}'), {"a": 1})
        self.assertEqual(p('<think>{"no": 1}</think> ok ```json\n{"a": 2}\n``` bye'), {"a": 2})
        self.assertEqual(p('[{"id": 1}]'), [{"id": 1}])
        with self.assertRaises(ValueError):
            p("I can't help with that.")

    def test_brief_failure_is_not_fatal(self):
        tr = Translator(Settings(api_key="k", limit=10))
        calls = {"n": 0}
        real = fake_ask()

        def ask(self_, system, user, effort, json_reply=False):
            calls["n"] += 1
            if system == BRIEF_PROMPT:  # e.g. a small-context free model
                raise api_error(anthropic.BadRequestError, 400)
            return real(self_, system, user, effort)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(Translator, "ask", ask):
            logs = []
            result = translate_file(tr, SAMPLE, Path(d) / "o.srt", log=logs.append)
        self.assertEqual(result["failed"], 0)
        self.assertTrue(any("translating without one" in l for l in logs))

    def test_window_connections_and_model_loading(self):
        import gui

        svc = FakeService(wrap_reply=True, formats=("openai",))  # like freellmapi
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(gui, "CONFIG", Path(d) / "c.json"), \
                mock.patch.object(gui.messagebox, "showerror") as showerror:
            src = Path(d) / "Film.en.srt"
            src.write_bytes(SAMPLE.read_bytes())
            root = gui.TkinterDnD.Tk()
            try:
                app = gui.App(root, [src], autostart=False, exit_when_done=False, limit=40)
                self.assertEqual(str(app.fast_check["state"]), "normal")  # official API: fast mode ok
                app.endpoint.set("https://my-gateway.example")
                app.switch_endpoint()
                app.api_key.set("gateway-token")
                # a new endpoint never inherits another endpoint's key
                app.endpoint.set(svc.url.replace("http://", ""))  # no scheme, no /v1: both fixed up
                app.switch_endpoint()
                self.assertEqual(app.api_key.get(), "")
                self.assertEqual(app.model.get(), "auto")  # local service: freellmapi-style default
                self.assertEqual(str(app.fast_check["state"]), "disabled")
                app.api_key.set("secret-token")
                app.load_models()
                deadline = time.time() + 10
                while "llama-3.3-70b" not in app.model_box["values"] and time.time() < deadline:
                    root.update()
                    time.sleep(0.02)
                self.assertEqual(list(app.model_box["values"]), ["auto", "gemini-2.5-flash", "llama-3.3-70b"])
                self.assertIn("3 models available", app.log_box.get("1.0", "end"))
                app.model.set("gemini-2.5-flash")
                app.start()
                deadline = time.time() + 30
                while app.running and time.time() < deadline:
                    root.update()
                    time.sleep(0.02)
                showerror.assert_not_called()
                self.assertEqual(app.status["text"], "Done - 1 file translated")
                self.assertEqual(svc.bodies("/v1/chat/completions")[-1]["model"], "gemini-2.5-flash")
                self.assertEqual(parse_srt(read_text(Path(d) / "Film.vi.srt"))[0].text, "VI Ever since we...")
                self.assertIn("API format: OpenAI-compatible", app.log_box.get("1.0", "end"))
                self.assertFalse(svc.bodies("/v1/messages"))  # model 'gemini...': no Claude-format attempt
                # picking the gateway again restores its own key
                app.endpoint.set("https://my-gateway.example")
                app.switch_endpoint()
                self.assertEqual(app.api_key.get(), "gateway-token")
                self.assertIn("https://my-gateway.example", app.endpoint_box["values"])
                app.remember()
                cfg = json.loads(gui.CONFIG.read_text())
                local = svc.url.replace("http://", "")
                self.assertEqual(cfg["connections"][local]["model"], "gemini-2.5-flash")
                self.assertEqual(cfg["connections"][local]["api_key"], "secret-token")
                self.assertEqual(cfg["connections"]["https://my-gateway.example"]["api_key"], "gateway-token")
                self.assertEqual(cfg["endpoint"], "https://my-gateway.example")
            finally:
                root.destroy()
                svc.close()


class LineSplitTests(unittest.TestCase):
    def test_long_single_lines_are_split(self):
        c = subtrans.clean
        long = "Và khi nó kết thúc, cuộc đời tao cũng bị đình trệ."  # 51 chars, from a free model
        self.assertEqual(c(long), "Và khi nó kết thúc,\ncuộc đời tao cũng bị đình trệ.")
        self.assertTrue(all(len(line) <= 42 for line in c(long).split("\n")))
        self.assertEqual(c("Ngắn thôi."), "Ngắn thôi.")
        two = "Dòng một\nDòng hai rất dài nhưng đã có hai dòng rồi nên giữ nguyên"
        self.assertEqual(c(two), two)
        tagged = "<i>♪ Một câu hát rất dài có thẻ in nghiêng không được cắt ♪</i>"
        self.assertEqual(c(tagged), tagged)


class WrongEndpointTests(unittest.TestCase):
    """The freellmapi mix-up: a page address (http://localhost:31415/models/chat) entered as the
    Endpoint made the old version report 'Done' and overwrite a good translation with English."""

    def test_endpoint_normalization(self):
        n = subtrans.normalize_endpoint
        self.assertEqual(n("openai", "http://localhost:31415/models/chat"), "http://localhost:31415/v1")
        self.assertEqual(n("openai", "localhost:31415"), "http://localhost:31415/v1")
        self.assertEqual(n("openai", "http://127.0.0.1:3001/v1/chat/completions"), "http://127.0.0.1:3001/v1")
        self.assertEqual(n("openai", "https://openrouter.ai/api/v1/"), "https://openrouter.ai/api/v1")
        self.assertEqual(n("openai", "https://api.groq.com/openai/v1"), "https://api.groq.com/openai/v1")
        self.assertEqual(n("openai", "https://llm.example.com/custom"), "https://llm.example.com/custom")
        self.assertEqual(n("anthropic", "https://gw.example.com/v1/"), "https://gw.example.com")

    def test_users_page_address_now_just_works(self):
        svc = FakeService(web_pages=True)
        try:
            tr = Translator(Settings(provider="openai", endpoint=svc.url + "/models/chat",
                                     api_key="secret-token", workers=4, limit=50))
            with tempfile.TemporaryDirectory() as d:
                result = translate_file(tr, SAMPLE, Path(d) / "o.srt", log=lambda s: None)
            self.assertEqual(result["failed"], 0)
        finally:
            svc.close()

    def test_remote_web_page_stops_before_translating(self):
        svc = FakeService(web_pages=True)
        try:
            tr = Translator(Settings(provider="openai", endpoint=svc.url, api_key="secret-token"))
            tr.endpoint = svc.url + "/models/chat"  # as if a remote URL couldn't be fixed up
            tr.client = subtrans.OpenAICompat(tr.endpoint, "secret-token", max_retries=0)
            with tempfile.TemporaryDirectory() as d:
                dst = Path(d) / "Kohen.vi.srt"
                dst.write_text("GOOD CLAUDE TRANSLATION", encoding="utf-8")
                with self.assertRaises(subtrans.EndpointError) as cm:
                    translate_file(tr, SAMPLE, dst, log=lambda s: None)
                self.assertEqual(dst.read_text(encoding="utf-8"), "GOOD CLAUDE TRANSLATION")
            self.assertIn("/v1", friendly_error(cm.exception))
            self.assertFalse(svc.bodies("/models/chat/chat/completions"))  # stopped before any chat call
        finally:
            svc.close()

    def test_mostly_failed_run_saves_nothing(self):
        tr = Translator(Settings(api_key="k", workers=4))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(Translator, "ask", return_value="garbage"):
            dst = Path(d) / "Kohen.vi.srt"
            dst.write_text("GOOD CLAUDE TRANSLATION", encoding="utf-8")
            with self.assertRaises(subtrans.TranslationFailed) as cm:
                translate_file(tr, SAMPLE, dst, log=lambda s: None)
            self.assertEqual(dst.read_text(encoding="utf-8"), "GOOD CLAUDE TRANSLATION")
        self.assertIn("Nothing was saved", str(cm.exception))
        self.assertIn("untouched", str(cm.exception))

    def test_unexpected_brief_error_is_fatal(self):
        tr = Translator(Settings(api_key="k"))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(
                Translator, "ask", side_effect=RuntimeError("Error -3 while decompressing data")):
            with self.assertRaises(RuntimeError):
                translate_file(tr, SAMPLE, Path(d) / "o.srt", log=lambda s: None)
            self.assertFalse((Path(d) / "o.srt").exists())

    def test_window_reports_failure_not_done(self):
        import gui

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(gui, "CONFIG", Path(d) / "c.json"), \
                mock.patch.object(Translator, "ask", return_value="garbage"), \
                mock.patch.object(gui.messagebox, "showerror") as showerror:
            src = Path(d) / "Kohen-en.srt"
            src.write_bytes(SAMPLE.read_bytes())
            (Path(d) / "Kohen.vi.srt").write_text("GOOD", encoding="utf-8")
            root = gui.TkinterDnD.Tk()
            try:
                app = gui.App(root, [src], autostart=False, exit_when_done=False, limit=60)
                app.api_key.set("k")
                app.start()
                deadline = time.time() + 20
                while app.running and time.time() < deadline:
                    root.update()
                    time.sleep(0.02)
                self.assertEqual(app.status["text"], "Failed")
                self.assertIn("Nothing was saved", showerror.call_args[0][1])
                self.assertEqual((Path(d) / "Kohen.vi.srt").read_text(encoding="utf-8"), "GOOD")
            finally:
                root.destroy()


class AutoFormatTests(unittest.TestCase):
    """One form for every service: the API format is guessed, then confirmed by the endpoint."""

    def run_on(self, svc, model, **kw):
        tr = Translator(Settings(endpoint=svc.url + "/v1", api_key="secret-token", model=model,
                                 limit=40, **kw))
        logs = []
        with tempfile.TemporaryDirectory() as d:
            result = translate_file(tr, SAMPLE, Path(d) / "o.srt", log=logs.append)
            out = parse_srt(read_text(Path(d) / "o.srt"))
        return tr, result, out, logs

    def test_freellmapi_style_server_and_model(self):
        svc = FakeService(formats=("openai",))
        try:
            tr, result, out, logs = self.run_on(svc, "auto")
            self.assertEqual((tr.kind, result["failed"]), ("openai", 0))
            self.assertFalse(svc.bodies("/v1/messages"))  # guessed right: no wasted attempt
            self.assertIn("  API format: OpenAI-compatible", logs)
        finally:
            svc.close()

    def test_claude_model_on_openai_only_server_switches(self):
        svc = FakeService(formats=("openai",))
        try:
            tr, result, out, logs = self.run_on(svc, "claude-sonnet-5-5")
            self.assertEqual((tr.kind, result["failed"]), ("openai", 0))
            self.assertEqual(len(svc.bodies("/v1/messages")), 1)  # tried Claude's format once
            self.assertEqual(out[0].text, "VI Ever since we...")
        finally:
            svc.close()

    def test_other_model_on_claude_only_gateway_switches(self):
        svc = FakeService(formats=("anthropic",))
        try:
            tr, result, out, logs = self.run_on(svc, "gemini-2.5-flash")
            self.assertEqual((tr.kind, result["failed"]), ("anthropic", 0))
            self.assertEqual(svc.bodies("/v1/messages")[-1]["model"], "gemini-2.5-flash")
        finally:
            svc.close()

    def test_neither_format_reports_the_first_error(self):
        svc = FakeService(formats=())
        try:
            with self.assertRaises(anthropic.NotFoundError):  # Claude format was tried first
                self.run_on(svc, "claude-opus-5-5")
        finally:
            svc.close()

    def test_forced_format_never_switches(self):
        svc = FakeService(formats=("openai",))
        try:
            with self.assertRaises(anthropic.NotFoundError):
                self.run_on(svc, "claude-opus-5-5", provider="anthropic")
        finally:
            svc.close()

    def test_guess_format(self):
        g = subtrans.guess_format
        self.assertEqual(g(None, None), "anthropic")
        self.assertEqual(g("https://api.anthropic.com", "x"), "anthropic")
        self.assertEqual(g("https://gw.example.com", "claude-opus-5-5"), "anthropic")
        self.assertEqual(g("http://localhost:31415/v1", "auto:smart"), "openai")


class OpenAICompatTests(unittest.TestCase):
    def test_rate_limit_is_retried(self):
        svc = FakeService(formats=("openai",), fail_first=2, retry_after="0")
        try:
            c = subtrans.OpenAICompat(svc.url + "/v1", "secret-token")
            r = c.chat({"model": "auto", "messages": [{"role": "system", "content": "lead subtitler"},
                                                      {"role": "user", "content": "x"}]})
            self.assertEqual(r["choices"][0]["message"]["content"], "BRIEF")
            self.assertEqual(len(svc.bodies("/v1/chat/completions")), 3)
        finally:
            svc.close()

    def test_long_retry_after_is_not_waited_out(self):
        svc = FakeService(formats=("openai",), fail_first=5, retry_after="86400")  # quota used up
        try:
            c = subtrans.OpenAICompat(svc.url + "/v1", "secret-token")
            t = time.time()
            with self.assertRaises(subtrans.APIError) as cm:
                c.chat({"model": "auto", "messages": []})
            self.assertLess(time.time() - t, 5)
            self.assertEqual(cm.exception.status_code, 429)
            self.assertIn("slow down", str(cm.exception))
        finally:
            svc.close()

    def test_web_page_and_errors(self):
        svc = FakeService(web_pages=True)
        try:
            with self.assertRaises(subtrans.NotAnAPI):
                subtrans.OpenAICompat(svc.url + "/models/chat", "secret-token").models()
            with self.assertRaises(subtrans.APIError) as cm:
                subtrans.OpenAICompat(svc.url + "/v1", "wrong").models()
            self.assertEqual(cm.exception.status_code, 401)
            self.assertIn("bad token", cm.exception.message)
        finally:
            svc.close()

    def test_unreachable(self):
        c = subtrans.OpenAICompat("http://127.0.0.1:9/v1", "k", timeout=2, max_retries=0)
        with self.assertRaises(subtrans.ConnectionFailed):
            c.models()


class TitleTests(unittest.TestCase):
    def test_guess_title(self):
        g = lambda n: subtrans.guess_title(Path(n))  # noqa: E731
        self.assertEqual(g("Obsession.2026.1080p.en.srt"), "Obsession (2026)")
        self.assertEqual(g("Together (2025)-en.srt"), "Together (2025)")
        self.assertEqual(g("Kohen-en.srt"), "Kohen")
        self.assertEqual(g("The.Dark.Knight.2008.1080p.BluRay.x264-YIFY.en.srt"), "The Dark Knight (2008)")
        self.assertEqual(g("Blade.Runner.2049.2017.2160p.srt"), "Blade Runner 2049 (2017)")
        self.assertEqual(g("1917.2019.1080p.srt"), "1917 (2019)")
        self.assertEqual(g("Spirited Away (2001) [1080p].srt"), "Spirited Away (2001)")

    def test_title_reaches_brief_and_prompt_only_when_given(self):
        calls = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(Translator, "ask", fake_ask(calls)):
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

            def ask1(self_, system, user, effort, json_reply=False, schema=None):
                calls1.append(system)
                if len(calls1) == 4:
                    tr1.cancel.set()
                return real(self_, system, user, effort)
            with mock.patch.object(Translator, "ask", ask1), self.assertRaises(Cancelled):
                translate_file(tr1, SAMPLE, dst, log=lambda s: None)
            self.assertFalse(dst.exists())
            self.assertEqual(len(list(cache.glob("*.json"))), 1)
            # run 2: same file and settings - no new brief, only the remaining batches
            calls2, logs = [], []
            with mock.patch.object(Translator, "ask", fake_ask(calls2)):
                result = translate_file(Translator(settings), SAMPLE, dst, log=logs.append)
            n_batches = len(make_batches(parse_srt(read_text(SAMPLE))[:300], 30))
            self.assertFalse(any(s == BRIEF_PROMPT for s, _ in calls2))
            self.assertEqual(len(calls2), n_batches - 2)  # both finished batches were kept
            self.assertTrue(any("resuming" in l for l in logs))
            self.assertEqual(result["failed"], 0)
            out = parse_srt(read_text(dst))
            self.assertTrue(all(o.text.startswith("VI ") or is_song(o.text) for o in out))
            self.assertFalse(list(cache.glob("*.json")))  # finished: cache removed

    def test_different_title_or_model_does_not_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            s1 = Settings(api_key="k", cache_dir=d)
            t1 = Translator(s1)
            a = subtrans.cache_path(t1, SAMPLE, "A")
            self.assertNotEqual(a, subtrans.cache_path(t1, SAMPLE, "B"))
            self.assertNotEqual(a, subtrans.cache_path(Translator(Settings(api_key="k", cache_dir=d, model="m")), SAMPLE, "A"))
            self.assertIsNone(subtrans.cache_path(Translator(Settings(api_key="k")), SAMPLE, "A"))


class LightweightTests(unittest.TestCase):
    def test_no_sdk_loaded_until_needed(self):
        import subprocess
        code = ("import sys; sys.path.insert(0, r'%s'); import gui, subtrans; "
                "print('anthropic' in sys.modules, 'openai' in sys.modules)" % ROOT)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout.strip(), "False False", out.stderr)

    def test_old_config_is_carried_over(self):
        import gui
        old = {"provider": "openai", "profiles": {
            "anthropic": {"endpoint": "https://gw.example", "api_key": "gw-token", "model": "claude-opus-5-5"},
            "openai": {"endpoint": "http://localhost:31415/models/chat", "api_key": "free-key", "model": "auto:smart"}}}
        conns, current = gui.connections_from(old)
        self.assertEqual(current, "http://localhost:31415/models/chat")
        self.assertEqual(conns["https://gw.example"]["api_key"], "gw-token")
        self.assertEqual(conns["http://localhost:31415/models/chat"]["model"], "auto:smart")

    def test_window_title_editing(self):
        import gui
        calls = []
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(gui, "CONFIG", Path(d) / "c.json"), \
                mock.patch.object(Translator, "ask", fake_ask(calls)), \
                mock.patch.object(gui.simpledialog, "askstring", return_value="Obsession (2026 film)"):
            src = Path(d) / "Obsession.2026.1080p.en.srt"
            src.write_bytes(SAMPLE.read_bytes())
            root = gui.TkinterDnD.Tk()
            try:
                app = gui.App(root, [src], autostart=False, exit_when_done=False, limit=30)
                self.assertEqual(app.titles[src], "Obsession (2026)")  # guessed from the name
                self.assertIn("Obsession (2026)", app.listbox.get(0))
                app.edit_title(index=0)
                self.assertIn("Obsession (2026 film)", app.listbox.get(0))
                app.api_key.set("k")
                app.start()
                deadline = time.time() + 20
                while app.running and time.time() < deadline:
                    root.update()
                    time.sleep(0.02)
                self.assertEqual(app.status["text"], "Done - 1 file translated")
                self.assertIn("Obsession (2026 film)", calls[0][1])
            finally:
                root.destroy()


if __name__ == "__main__":
    unittest.main()
