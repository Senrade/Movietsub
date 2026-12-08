"""SubTrans - window version of subtrans.py (drag .srt files in, get Vietnamese .srt files out).

    python gui.py [files...]      files given on the command line (or dropped on the .exe)
                                  are added to the list and translated right away
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from tkinter.scrolledtext import ScrolledText
from urllib.parse import unquote, urlparse

from tkinterdnd2 import DND_FILES, DND_TEXT, TkinterDnD

import subtrans as S
from subtrans import (AUTO, DEFAULT_MODEL, Cancelled, Settings, Translator, default_output,
                      friendly_error, guess_title, translate_file)

APP = "SubTrans"
CONFIG = Path(os.environ.get("APPDATA", Path.home())) / APP / "config.json"
QUALITY = {"Standard (fastest)": "low", "Better": "medium", "Best (slowest)": "high"}
PRESET_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "auto", "auto:smart"]


def load_config() -> dict:
    try:
        return json.loads(CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_config(cfg: dict) -> None:
    try:
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def connections_from(cfg: dict) -> tuple[dict, str]:
    """Saved connections keyed by endpoint ("" = official Anthropic API), and the current one.
    Converts the per-service settings of earlier versions."""
    if "connections" in cfg:
        return dict(cfg["connections"]), cfg.get("endpoint", "")
    conns: dict = {}
    for kind, prof in (cfg.get("profiles") or {}).items():
        ep = (prof.get("endpoint") or "").strip()
        conns[ep] = {k: prof[k] for k in ("api_key", "model", "models") if prof.get(k)}
    if cfg.get("api_key") and "" not in conns:
        conns[""] = {"api_key": cfg["api_key"]}
    current = ((cfg.get("profiles") or {}).get(cfg.get("provider"), {}).get("endpoint") or "").strip()
    return conns, current


def default_model_for(endpoint: str) -> str:
    return "auto" if re.match(r"(https?://)?(localhost|127\.)", endpoint) else DEFAULT_MODEL


def drop_paths(data: str, is_file_list: bool, splitlist) -> list[Path]:
    """Paths from a drop. Explorer sends a Tcl list of paths; editors such as VS Code send text:
    file:// URIs or plain paths, one per line."""
    if is_file_list:
        parts = list(splitlist(data))
    else:
        parts = [line.strip().strip('"') for line in data.replace("\0", "\n").splitlines()]
    paths = []
    for part in parts:
        if not part:
            continue
        if part.lower().startswith("file:"):
            u = urlparse(part)
            path = unquote(u.path)
            if re.match(r"^/[A-Za-z]:", path):
                path = path[1:]
            part = (f"//{u.netloc}{path}" if u.netloc and u.netloc != "localhost" else path)
        paths.append(Path(part))
    return paths


def start_folder(cfg: dict) -> str:
    for candidate in (cfg.get("last_dir"), Path.home() / "Downloads", Path.home()):
        if candidate and Path(candidate).is_dir():
            return str(candidate)
    return ""


class App:
    def __init__(self, root: tk.Tk, files: list[Path], autostart: bool, exit_when_done: bool,
                 limit: int | None):
        self.root, self.exit_when_done, self.limit = root, exit_when_done, limit
        self.files: list[Path] = []
        self.titles: dict[Path, str] = {}
        self.running = False
        self.translator: Translator | None = None
        self.q: queue.Queue = queue.Queue()
        self.last_output_dir: Path | None = None
        self.exit_code = 0
        cfg = load_config()
        self.last_dir = start_folder(cfg)
        self.connections, current = connections_from(cfg)

        root.title(f"{APP} - Vietnamese subtitles")
        root.geometry(cfg.get("geometry", "800x860"))
        root.minsize(680, 760)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        style = ttk.Style()
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 15))
        style.configure("Hint.TLabel", foreground="#666")
        style.configure("Go.TButton", font=("Segoe UI Semibold", 10), padding=(18, 6))

        main = ttk.Frame(root, padding=14)
        main.pack(fill="both", expand=True)

        ttk.Label(main, text=APP, style="Title.TLabel").pack(anchor="w")
        ttk.Label(main, text="Translate .srt subtitles into natural Vietnamese. Timings stay exactly "
                  "as in the original.", style="Hint.TLabel").pack(anchor="w", pady=(0, 10))

        # --- file list (drop target is the whole window)
        files_box = ttk.LabelFrame(main, text=" Subtitle files - drop .srt files or folders here "
                                   "(double-click a file to edit its movie title) ", padding=8)
        files_box.pack(fill="x")
        self.listbox = tk.Listbox(files_box, height=5, selectmode="extended", activestyle="none",
                                  borderwidth=1, relief="solid", highlightthickness=0,
                                  font=("Segoe UI", 10))
        self.listbox.pack(fill="both", expand=True)
        self.listbox.bind("<Double-Button-1>", self.edit_title)
        self.placeholder = tk.Label(self.listbox,
                                    text="Drag .srt files or folders here\nor click Add files...",
                                    fg="#888", bg="white", font=("Segoe UI", 11), cursor="hand2")
        self.placeholder.bind("<Button-1>", lambda e: self.pick_files())
        row = ttk.Frame(files_box)
        row.pack(fill="x", pady=(8, 0))
        self.btn_add = ttk.Button(row, text="Add files...", command=self.pick_files)
        self.btn_add.pack(side="left")
        self.btn_remove = ttk.Button(row, text="Remove", command=self.remove_selected)
        self.btn_remove.pack(side="left", padx=6)
        self.btn_clear = ttk.Button(row, text="Clear", command=self.clear_files)
        self.btn_clear.pack(side="left")
        self.empty_hint = ttk.Label(row, text="", style="Hint.TLabel")
        self.empty_hint.pack(side="right")

        # --- connection: just endpoint, key and model; the API format is detected
        con = ttk.LabelFrame(main, text=" AI service ", padding=8)
        con.pack(fill="x", pady=(10, 0))
        con.columnconfigure(1, weight=1)

        ttk.Label(con, text="Endpoint").grid(row=0, column=0, sticky="w", padx=(0, 10))
        self.endpoint = tk.StringVar(value=current)
        self.endpoint_box = ttk.Combobox(con, textvariable=self.endpoint)  # editable, remembers endpoints
        self.endpoint_box.grid(row=0, column=1, sticky="ew")
        for ev in ("<<ComboboxSelected>>", "<FocusOut>", "<Return>"):
            self.endpoint_box.bind(ev, lambda e: self.switch_endpoint())
        ttk.Label(con, style="Hint.TLabel", wraplength=600, justify="left",
                  text="Empty = the official Anthropic API. Or a Claude gateway, or any OpenAI-compatible "
                       "service (freellmapi desktop: http://localhost:31415/v1). The format is detected "
                       "automatically.").grid(row=1, column=1, sticky="w")

        ttk.Label(con, text="API key / token").grid(row=2, column=0, sticky="w", padx=(0, 10), pady=(6, 0))
        k_row = ttk.Frame(con)
        k_row.grid(row=2, column=1, sticky="ew", pady=(6, 0))
        k_row.columnconfigure(0, weight=1)
        self.api_key = tk.StringVar()
        self.key_entry = ttk.Entry(k_row, textvariable=self.api_key, show="•")
        self.key_entry.grid(row=0, column=0, sticky="ew")
        self.show_key = tk.BooleanVar(value=False)
        ttk.Checkbutton(k_row, text="Show", variable=self.show_key,
                        command=lambda: self.key_entry.config(show="" if self.show_key.get() else "•")
                        ).grid(row=0, column=1, padx=(6, 0))
        ttk.Label(con, style="Hint.TLabel", wraplength=600, justify="left",
                  text="Saved on this PC, for this endpoint only. Empty with the Anthropic API = "
                       "ANTHROPIC_API_KEY / ant auth login.").grid(row=3, column=1, sticky="w")

        ttk.Label(con, text="Model").grid(row=4, column=0, sticky="w", padx=(0, 10), pady=(6, 0))
        m_row = ttk.Frame(con)
        m_row.grid(row=4, column=1, sticky="ew", pady=(6, 0))
        m_row.columnconfigure(0, weight=1)
        self.model = tk.StringVar()
        self.model_box = ttk.Combobox(m_row, textvariable=self.model)  # editable: any model id
        self.model_box.grid(row=0, column=0, sticky="ew")
        self.btn_models = ttk.Button(m_row, text="Load models", command=self.load_models)
        self.btn_models.grid(row=0, column=1, padx=(6, 0))

        # --- options
        opts = ttk.LabelFrame(main, text=" Options ", padding=8)
        opts.pack(fill="x", pady=(10, 0))
        opts.columnconfigure(1, weight=1)

        ttk.Label(opts, text="Quality").grid(row=0, column=0, sticky="w", padx=(0, 10))
        self.quality = tk.StringVar(value=cfg.get("quality", "Standard (fastest)"))
        if self.quality.get() not in QUALITY:
            self.quality.set("Standard (fastest)")
        q_row = ttk.Frame(opts)
        q_row.grid(row=0, column=1, sticky="w")
        ttk.Combobox(q_row, textvariable=self.quality, values=list(QUALITY), state="readonly",
                     width=20).pack(side="left")
        self.fast = tk.BooleanVar(value=cfg.get("fast", False))
        self.fast_check = ttk.Checkbutton(q_row, text="Fast mode (Anthropic API, 2x price)",
                                          variable=self.fast)
        self.fast_check.pack(side="left", padx=(14, 0))
        self.songs = tk.BooleanVar(value=cfg.get("translate_songs", False))
        ttk.Checkbutton(q_row, text="Translate song lyrics", variable=self.songs).pack(
            side="left", padx=(14, 0))

        ttk.Label(opts, text="Save to").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=(8, 0))
        self.outdir = tk.StringVar(value=cfg.get("output_dir", ""))
        o_row = ttk.Frame(opts)
        o_row.grid(row=1, column=1, sticky="ew", pady=(8, 0))
        o_row.columnconfigure(0, weight=1)
        self.outdir_label = ttk.Label(o_row, anchor="w")
        self.outdir_label.grid(row=0, column=0, sticky="ew")
        ttk.Button(o_row, text="Change...", command=self.pick_outdir).grid(row=0, column=1, padx=6)
        ttk.Button(o_row, text="Same as source", command=lambda: self.set_outdir("")).grid(
            row=0, column=2)
        self.set_outdir(self.outdir.get())

        # --- run controls
        run = ttk.Frame(main)
        run.pack(fill="x", pady=(12, 0))
        self.btn_go = ttk.Button(run, text="Translate", style="Go.TButton", command=self.start)
        self.btn_go.pack(side="left")
        self.btn_cancel = ttk.Button(run, text="Cancel", command=self.cancel, state="disabled")
        self.btn_cancel.pack(side="left", padx=6)
        self.btn_open = ttk.Button(run, text="Open output folder", command=self.open_output,
                                   state="disabled")
        self.btn_open.pack(side="left")
        self.status = ttk.Label(run, text="Ready", style="Hint.TLabel")
        self.status.pack(side="right")
        self.bar = ttk.Progressbar(main, mode="determinate", maximum=1000)
        self.bar.pack(fill="x", pady=(8, 0))

        self.log_box = ScrolledText(main, height=7, font=("Consolas", 9), state="disabled",
                                    borderwidth=1, relief="solid", wrap="word")
        self.log_box.pack(fill="both", expand=True, pady=(8, 0))

        root.drop_target_register(DND_FILES, DND_TEXT)
        root.dnd_bind("<<DropEnter>>", self.on_drag_enter)
        root.dnd_bind("<<DropPosition>>", lambda e: e.action)
        root.dnd_bind("<<DropLeave>>", self.on_drag_leave)
        root.dnd_bind("<<Drop>>", self.on_drop)

        self.cur_endpoint = None
        self.show_connection(current)
        self.add_files(files)
        self.refresh_hint()
        # the window is up: load the Claude SDK in the background (takes a few seconds)
        threading.Thread(target=S.sdk, daemon=True).start()
        if autostart and self.files:
            root.after(300, self.start)

    # ------------------------------------------------------------ file list
    def row_text(self, f: Path) -> str:
        title = self.titles.get(f) or "(no title)"
        return f"  {f.name}      →  {title}"

    def add_files(self, paths) -> int:
        """Add .srt files (folders are scanned). Anything skipped is explained in the log."""
        added = 0
        for p in map(Path, paths):
            if p.is_dir():
                # skip subtitles that are already our Vietnamese output
                found = [f for f in sorted(p.glob("*.srt"), key=lambda f: f.name.lower())
                         if not f.name.lower().endswith(".vi.srt")]
                if not found:
                    self.log(f"No .srt files to add in folder {p}")
            else:
                found = [p]
            for f in found:
                if not f.is_file():
                    self.log(f"Not added - file not found: {f}")
                elif f.suffix.lower() != ".srt":
                    self.log(f"Not added - not an .srt subtitle file: {f.name}")
                elif f not in self.files:
                    self.files.append(f)
                    self.titles[f] = guess_title(f)
                    self.listbox.insert("end", self.row_text(f))
                    self.last_dir = str(f.parent)
                    added += 1
        self.refresh_hint()
        return added

    def edit_title(self, event=None, index: int | None = None) -> None:
        if self.running or not self.files:
            return
        i = index if index is not None else self.listbox.nearest(event.y)
        f = self.files[i]
        value = simpledialog.askstring(
            APP, f"Movie title for {f.name}\n(gives the AI context - leave empty for none):",
            initialvalue=self.titles.get(f, ""), parent=self.root)
        if value is not None:
            self.titles[f] = value.strip()
            self.listbox.delete(i)
            self.listbox.insert(i, self.row_text(f))

    def on_drag_enter(self, event):
        self.listbox.config(bg="#e6f0ff")
        self.placeholder.config(bg="#e6f0ff")
        return event.action

    def on_drag_leave(self, event=None):
        self.listbox.config(bg="white")
        self.placeholder.config(bg="white")
        return getattr(event, "action", None)

    def on_drop(self, event):
        self.on_drag_leave()
        if self.running:
            self.log("Busy translating - wait for it to finish (or Cancel) before adding files.")
            return event.action
        is_files = "text" not in str(getattr(event, "type", "")).lower()
        try:
            paths = drop_paths(event.data, is_files, self.root.tk.splitlist)
        except tk.TclError:
            paths = drop_paths(event.data, False, None)
        if not paths:
            self.log("Nothing usable was dropped - drop .srt files or folders from File Explorer.")
        self.add_files(paths)
        return event.action

    def pick_files(self) -> None:
        if self.running:
            return
        self.add_files(filedialog.askopenfilenames(
            parent=self.root, title="Choose subtitle files", initialdir=self.last_dir or None,
            filetypes=[("Subtitle files", "*.srt"), ("All files", "*.*")]))

    def remove_selected(self) -> None:
        for i in reversed(self.listbox.curselection()):
            self.listbox.delete(i)
            self.titles.pop(self.files[i], None)
            del self.files[i]
        self.refresh_hint()

    def clear_files(self) -> None:
        self.listbox.delete(0, "end")
        self.files.clear()
        self.titles.clear()
        self.refresh_hint()

    def refresh_hint(self) -> None:
        n = len(self.files)
        if n:
            self.placeholder.place_forget()
        else:
            self.placeholder.place(relx=0.5, rely=0.5, anchor="center")
        self.empty_hint.config(text="No files yet" if not n else f"{n} file{'s' * (n != 1)}")

    def set_outdir(self, path: str) -> None:
        self.outdir.set(path)
        self.outdir_label.config(text=path or "Same folder as each subtitle file")

    def pick_outdir(self) -> None:
        path = filedialog.askdirectory(title="Save translated subtitles to")
        if path:
            self.set_outdir(path)

    # ------------------------------------------------------------ connection
    def show_connection(self, endpoint: str) -> None:
        """Show the saved key and model of `endpoint` (a new endpoint starts with an empty key, so
        a key is never sent to a service it wasn't entered for)."""
        self.cur_endpoint = endpoint
        conn = self.connections.get(endpoint, {})
        self.endpoint.set(endpoint)
        self.api_key.set(conn.get("api_key", ""))
        self.model.set(conn.get("model") or default_model_for(endpoint))
        self.model_box.config(values=conn.get("models") or PRESET_MODELS)
        self.endpoint_box.config(values=sorted(e for e in self.connections if e))
        self.fast_check.config(state="normal" if not endpoint else "disabled")

    def save_connection(self) -> None:
        if self.cur_endpoint is None:
            return
        conn = self.connections.setdefault(self.cur_endpoint, {})
        conn.update(api_key=self.api_key.get().strip(), model=self.model.get().strip())

    def switch_endpoint(self) -> None:
        new = self.endpoint.get().strip()
        if new == self.cur_endpoint:
            return
        self.save_connection()
        self.show_connection(new)

    def load_models(self) -> None:
        """Ask the endpoint which models it offers (in the background) and fill the model list."""
        self.switch_endpoint()
        self.save_connection()
        try:
            tr = Translator(self.settings())
        except Exception as e:  # noqa: BLE001 - e.g. no credentials
            self.log(f"Can't load models: {friendly_error(e)}")
            return
        self.btn_models.config(state="disabled")
        self.status.config(text="Loading models...")
        endpoint = self.cur_endpoint
        box: queue.Queue = queue.Queue(maxsize=1)

        def fetch():  # background thread: must not touch Tk, hands the result over via `box`
            try:
                try:
                    ids = tr.list_models()
                except Exception as e:  # noqa: BLE001 - maybe it speaks the other API format
                    if not S.wrong_format(e) or not tr._switch_format(e):
                        raise
                    ids = tr.list_models()
                box.put(("ok", ids))
            except Exception as e:  # noqa: BLE001 - shown in the log
                box.put(("error", friendly_error(e, tr)))

        def check():
            try:
                kind, data = box.get_nowait()
            except queue.Empty:
                self.root.after(100, check)
                return
            self.models_loaded(endpoint, kind, data)

        threading.Thread(target=fetch, daemon=True).start()
        self.root.after(100, check)

    def models_loaded(self, endpoint: str, kind: str, data) -> None:
        self.btn_models.config(state="disabled" if self.running else "normal")
        self.status.config(text="Ready" if not self.running else self.status["text"])
        if kind == "error":
            self.log(f"Can't load models: {data}")
            return
        self.connections.setdefault(endpoint, {})["models"] = data
        if endpoint == self.cur_endpoint:
            self.model_box.config(values=data)
            if data and self.model.get() not in data:
                self.model.set(data[0])
        self.log(f"{len(data)} models available - pick one in the Model list.")

    # ------------------------------------------------------------ running
    def settings(self) -> Settings:
        endpoint = self.endpoint.get().strip()
        return Settings(provider=AUTO, endpoint=endpoint or None,
                        api_key=self.api_key.get().strip() or None,
                        model=self.model.get().strip() or None,
                        effort=QUALITY[self.quality.get()], fast=self.fast.get() and not endpoint,
                        translate_songs=self.songs.get(), limit=self.limit,
                        cache_dir=CONFIG.parent / "cache")

    def remember(self) -> None:
        self.switch_endpoint()
        self.save_connection()
        save_config({"endpoint": self.cur_endpoint or "", "connections": self.connections,
                     "quality": self.quality.get(), "fast": self.fast.get(),
                     "translate_songs": self.songs.get(), "output_dir": self.outdir.get(),
                     "geometry": self.root.geometry(), "last_dir": self.last_dir})

    def start(self) -> None:
        if self.running:
            return
        if not self.files:
            messagebox.showinfo(APP, "Add at least one .srt file first.")
            return
        self.remember()
        self.running = True
        self.set_busy(True)
        self.log_clear()
        self.q = queue.Queue()
        try:
            self.translator = Translator(self.settings())
        except Exception as e:  # e.g. invalid client options
            self.finish(error=friendly_error(e))
            return
        self.log(f"Using {self.translator.endpoint or 'the Anthropic API'} - model {self.translator.model}")
        outdir = Path(self.outdir.get()) if self.outdir.get() else None
        jobs = [(f, self.titles.get(f) or None) for f in self.files]
        threading.Thread(target=self.work, args=(self.translator, jobs, outdir, self.q),
                         daemon=True).start()
        self.poll()

    @staticmethod
    def work(tr: Translator, jobs: list[tuple[Path, str | None]], outdir: Path | None,
             q: queue.Queue) -> None:
        """Runs in a background thread; talks to the UI only through the queue."""
        log = lambda text: q.put(("log", text))  # noqa: E731
        ok = 0
        try:
            for n, (src, title) in enumerate(jobs):
                q.put(("file", (n, len(jobs), src.name)))
                if not src.is_file():
                    log(f"{src}: file not found, skipped")
                    continue
                dst = default_output(src, outdir)
                result = translate_file(tr, src, dst, log=log, title=title,
                                        progress=lambda k, total, n=n: q.put(("progress", (n, k, total))))
                if result:
                    ok += 1
                    q.put(("output", dst.parent))
            q.put(("done", ok))
        except Cancelled:
            q.put(("cancelled", None))
        except Exception as e:  # anything from the API or the file system ends the run
            q.put(("error", friendly_error(e, tr)))

    def poll(self) -> None:
        q = self.q
        try:
            while True:
                kind, data = q.get_nowait()
                if kind == "log":
                    self.log(data)
                elif kind == "file":
                    n, nfiles, name = data
                    self.status.config(text=f"File {n + 1}/{nfiles}: reading film, writing brief...")
                    self.bar.config(mode="indeterminate")
                    self.bar.start(12)
                elif kind == "progress":
                    n, k, total = data
                    if str(self.bar["mode"]) == "indeterminate":
                        self.bar.stop()
                        self.bar.config(mode="determinate")
                    self.bar["value"] = 1000 * (n + k / max(total, 1)) / len(self.files)
                    self.status.config(text=f"File {n + 1}/{len(self.files)}: "
                                            f"translating {k}/{total} batches")
                elif kind == "output":
                    self.last_output_dir = data
                elif kind == "done":
                    self.finish(done=data)
                    return
                elif kind == "cancelled":
                    self.finish(cancelled=True)
                    return
                elif kind == "error":
                    self.finish(error=data)
                    return
        except queue.Empty:
            pass
        if self.running and q is self.q:
            self.root.after(100, self.poll)

    def cancel(self) -> None:
        if self.translator:
            self.translator.cancel.set()  # the old thread stops at its next request and is ignored
        self.finish(cancelled=True)

    def finish(self, done: int | None = None, cancelled: bool = False, error: str | None = None):
        if not self.running:
            return
        self.running = False
        self.q = queue.Queue()  # detach from the worker's queue
        self.bar.stop()
        self.bar.config(mode="determinate")
        self.set_busy(False)
        if self.last_output_dir:
            self.btn_open.config(state="normal")
        if error:
            self.exit_code = 1
            self.bar["value"] = 0
            self.status.config(text="Failed")
            self.log(f"ERROR: {error}")
            if not self.exit_when_done:
                messagebox.showerror(APP, error)
        elif cancelled:
            self.exit_code = 2
            self.bar["value"] = 0
            self.status.config(text="Cancelled")
            self.log("Cancelled. Finished parts are kept - translate again to continue.")
        else:
            self.bar["value"] = 1000
            self.status.config(text=f"Done - {done} file{'s' * (done != 1)} translated")
        if self.exit_when_done:
            self.root.after(1500, self.on_close)

    def set_busy(self, busy: bool) -> None:
        state = "disabled" if busy else "normal"
        for b in (self.btn_go, self.btn_add, self.btn_remove, self.btn_clear, self.btn_models):
            b.config(state=state)
        self.btn_cancel.config(state="normal" if busy else "disabled")
        if busy:
            self.btn_open.config(state="disabled")
            self.last_output_dir = None

    def open_output(self) -> None:
        if self.last_output_dir:
            os.startfile(self.last_output_dir)

    def log(self, text: str) -> None:
        self.log_box.config(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.config(state="disabled")

    def log_clear(self) -> None:
        self.log_box.config(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.config(state="disabled")

    def on_close(self) -> None:
        self.remember()
        self.root.destroy()
        os._exit(self.exit_code)  # don't wait for in-flight API requests


def main() -> None:
    ap = argparse.ArgumentParser(prog=APP)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--exit-when-done", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--limit", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    try:  # crisp text on high-DPI screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    root = TkinterDnD.Tk()
    App(root, args.files, autostart=bool(args.files), exit_when_done=args.exit_when_done,
        limit=args.limit)
    root.mainloop()


if __name__ == "__main__":
    main()
