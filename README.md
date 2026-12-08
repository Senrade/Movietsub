# SubTrans

Translates `.srt` subtitles into natural Vietnamese with Claude (Opus 5.5 by default). It can also use a Claude gateway, or any OpenAI-compatible service such as a local freellmapi. Timings are copied from the source untouched, so the result stays in sync with any release the original subtitle matches. Song lyrics (cues marked with ♪) stay in their original language unless you tick **Translate song lyrics**. Release-site adverts such as "Downloaded from YTS.MX" are removed.

## App

Run `dist/SubTrans.exe`. You can also drop `.srt` files onto the exe, which starts translating right away.

- Drag `.srt` files or whole folders into the window from File Explorer or VS Code, or use **Add files...**. Folder drops skip `.vi.srt` files that are already translated. Anything that can't be added is explained in the log.
- Pick a **Translation service**. Each service remembers its own endpoint, key and model in `%APPDATA%\SubTrans\config.json`.

  | Service | Endpoint | API key / token | Model |
  |---|---|---|---|
  | Claude, official API | leave empty | Anthropic Console key (`sk-ant-api…`), or empty to use `ANTHROPIC_API_KEY` / `ant auth login` | `claude-opus-5-5` (or Sonnet / Haiku 5.5) |
  | Claude gateway | the gateway URL (what `ANTHROPIC_BASE_URL` is set to) | the gateway's auth token, sent as both `Authorization: Bearer` and `x-api-key` | whatever the gateway serves |
  | OpenAI-compatible: freellmapi | desktop app: `http://localhost:31415/v1`, server version: `http://localhost:3001/v1` | the unified key from freellmapi's Keys page | `auto`, or a specific model |

  Click **Load models** to list what the endpoint offers. If a gateway or proxy doesn't support one of Claude's newer request options (effort, structured output, refusal fallback), the app switches that option off and retries, and says so in the log.
- **Translate**. Each output is saved next to the source file, or in the folder you choose under **Save to**. Language tags are swapped for `.vi`, so `Movie.en.srt` and `Movie (2025)-en.srt` become `Movie.vi.srt` and `Movie (2025).vi.srt`.
- **Quality** sets how much the model thinks per batch. **Standard** is fast and already good.
- **Fast mode** speeds up output at twice the price.
- The movie title is guessed from the file name (`Obsession.2026.1080p.en.srt` → *Obsession (2026)*) and sent as context. Double-click a file in the list to correct it.
- **Resume:** if a run is interrupted (cancel, crash, network loss), its finished batches are kept in `%APPDATA%\SubTrans\cache`, and translating the same file again picks up where it stopped. The cache is deleted when the file finishes; leftovers older than 30 days are pruned.
- If more than 30% of the cues fail, the output is not written (an existing `.vi.srt` is never overwritten by a broken run). Fewer failures keep the English line for those cues and list them in the log.
- Lines longer than 42 characters are split over two lines.

With Claude Opus 5.5 on the official API, a full feature film takes about 1.5–2 minutes and costs about $1.50–2.50 (the log shows an estimate). Free models behind freellmapi cost nothing, but they run 4 requests at a time to respect free-tier limits, and their Vietnamese is usually noticeably weaker than Claude's. If a model's context is too small for the whole-film brief, the app skips the brief and translates without it.

## Command line

```
pip install -r requirements.txt
python subtrans.py "Movie.2026.1080p.en.srt"         # writes Movie.2026.1080p.vi.srt
python subtrans.py a.srt b.srt --fast --translate-songs
python subtrans.py movie.srt --endpoint https://my-gateway.example --api-key TOKEN
python subtrans.py movie.srt --endpoint http://localhost:31415/v1 --api-key KEY --model auto
```

`translate.bat` is a drag-and-drop shortcut for the command-line version.

Options: `--endpoint URL`, `--api-key`, `--model`, `--format auto|anthropic|openai` (API format; auto-detected by default), `--title "Name (Year)"` (movie title given to the model as context; guessed from the file name by default), `--effort low|medium|high`, `--batch N`, `--workers N`, `--no-resume`, `--show-brief`, `--limit N` (translate only the first N cues, for testing), `-o PATH` (single input only).

## How it works

1. Claude reads the whole film once and writes a translation brief. The brief covers the characters, the Vietnamese pronouns (xưng hô) each pair uses and when they change, fixed renderings for names and catchphrases, and the callbacks to keep consistent.
2. The cues are translated in parallel batches of about 30 (20 at a time). Every batch follows the brief and sees the 16 cues on either side as context. For each cue, the model first names the speaker and the listener and only then writes the translation. Subtitles carry no speaker names, and committing to who is talking stops anh/em from flipping mid-scene. Cues the model misses are retried.

## Quality evaluation

`tests/eval/scenes.json` lists 21 hard scenes (pronoun shifts, wordplay, slang, songs, …) from the films in `test/`, each with notes on what a good translation does; `tests/eval/scenes.md` is the readable version. The film subtitles themselves are not in the repo, so put your own copies in `test/` to run it.

```
python tests/eval/run_eval.py --variant baseline          # translate all scenes with the app's saved connection
python tests/eval/run_eval.py --variant v1                # after a change
python tests/eval/run_eval.py --review v1                 # side-by-side review.md: v1 vs baseline
python tests/eval/run_eval.py --variant v1 --judge MODEL  # plus a blind A/B judge on the same connection
```

With freellmapi this costs nothing; a paid connection or judge model costs money. Results go to `.claude/hillclimb/`.

## Tests and build

```
python -m unittest discover -s tests          # offline, no API calls
python -m venv .build && .build\Scripts\pip install -r requirements.txt pyinstaller
.build\Scripts\python -m PyInstaller --onefile --windowed --name SubTrans gui.py
```

Build from a clean venv. Otherwise PyInstaller bundles every large package in your global Python, such as torch.
