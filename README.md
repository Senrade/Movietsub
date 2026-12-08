# Movietsub

Translates `.srt` subtitles into natural Vietnamese using **free** AI models. It works with any OpenAI-compatible service. The two it's set up for are freellmapi running on your PC (the default) and [OpenRouter](https://openrouter.ai)'s free models. With those, translating costs nothing. Windows app plus a command-line version. (Called SubTrans before 2.1. Its settings are carried over automatically.)

## Quick start

1. Download `Movietsub.exe` from the [Releases](../../releases) page. Nothing to install.
2. Start freellmapi, or get a free OpenRouter key at openrouter.ai/keys.
3. Open Movietsub. Leave the endpoint as it is for freellmapi, or pick `https://openrouter.ai/api/v1`. Paste your key.
4. Drop `.srt` files into the window and click **Translate**. `Movie.en.srt` becomes `Movie.vi.srt` in the same folder.

Free models are weaker than paid ones, so the app does a lot of the work for them:

- It writes a whole-film brief first: characters, who uses which Vietnamese pronouns (xưng hô) with whom, and fixed names and terms. Every batch then follows the same brief.
- For each line, the model has to say who is speaking and to whom before it translates.
- Every returned line is checked. A line left in English or written in another script (free models sometimes slip into Chinese) is sent back to be translated again.

Timings are copied from the source untouched, so the result stays in sync with any release the original matches. Song lyrics (cues marked with ♪) stay in their original language unless you tick **Translate song lyrics**. Release-site adverts such as "Downloaded from YTS.MX" are removed.

## App

You can also drop `.srt` files straight onto `Movietsub.exe`, which starts translating right away.

- Drag `.srt` files or whole folders into the window from File Explorer or VS Code, or use **Add files...**. Folder drops skip `.vi.srt` files that are already translated.
- Set up the **AI service**. Each endpoint remembers its own key and model in `%APPDATA%\Movietsub\config.json`.

  | Service | Endpoint | API key | Model |
  |---|---|---|---|
  | freellmapi desktop app (default) | `http://localhost:31415/v1` | the unified key from freellmapi's Keys page | `auto` or `auto:smart` (freellmapi picks a working free model) |
  | freellmapi server | `http://localhost:3001/v1` | same | same |
  | OpenRouter | `https://openrouter.ai/api/v1` | a free key from openrouter.ai/keys | `openrouter/free` (OpenRouter picks a free model), or any model whose name ends in `:free` |

  Any other OpenAI-compatible service also works (LM Studio, Ollama's `/v1`, …). Click **Load models** to list what the endpoint offers. When the service shows prices, as OpenRouter does, only the free models are listed.
- Double-click a file to correct its movie title. The title is guessed from the file name (`Obsession.2026.1080p.en.srt` → *Obsession (2026)*) and given to the model as context.
- **Translate**. Each output is saved next to the source file, or in the folder you choose under **Save to**. `Movie.en.srt` becomes `Movie.vi.srt`.
- **Send feedback...** (bottom of the window) is for reporting a line that reads badly, a bug or an idea. It opens a pre-filled GitHub issue that you check and submit yourself, or copies the report to the clipboard. The report can include the last run's log, which never contains your API key. Nothing is sent from the app.

### Free-tier limits, and resuming

Free tiers limit how many requests you can make, so the app sends 4 at a time and retries when told to slow down. A feature film takes roughly 10–20 minutes on freellmapi. The time depends mostly on how fast the free providers behind it answer.

- **OpenRouter**'s free models allowed 50 requests a day at the time of writing (1000 if you have ever bought $10 of credits), and at most 20 a minute. On OpenRouter the app therefore sends 40 cues per request instead of 20, so a typical film needs about 40 requests. To use free models, OpenRouter's [privacy settings](https://openrouter.ai/settings/privacy) must allow free endpoints. The app tells you if they don't.
- **When a daily quota runs out**, the app stops at once instead of failing every remaining batch. Finished batches are kept in `%APPDATA%\Movietsub\cache`. Translate the same file again later, and it picks up where it stopped. The cache is deleted once the file is done, and anything left over for 30 days is removed. Cancel works the same way.
- **If more than 30% of the lines fail**, nothing is written, and an existing `.vi.srt` is never overwritten by a broken run. With fewer failures, the failed lines keep the English text and are listed in the log.
- Lines longer than 42 characters are split over two lines.

## Command line

```
pip install -r requirements.txt
python movietsub.py "Movie.2026.1080p.en.srt" --api-key KEY      # freellmapi desktop, model auto
python movietsub.py movie.srt --api-key KEY --model auto:smart
python movietsub.py movie.srt --endpoint https://openrouter.ai/api/v1 --api-key KEY
python movietsub.py --list-models --endpoint https://openrouter.ai/api/v1 --api-key KEY
```

`translate.bat` is a drag-and-drop shortcut for the command-line version. The key can also come from `OPENROUTER_API_KEY` or `OPENAI_API_KEY`.

Options: `--endpoint URL`, `--api-key`, `--model`, `--title "Name (Year)"` (guessed from the file name by default), `--translate-songs`, `--batch N`, `--workers N`, `--no-resume`, `--list-models`, `--show-brief`, `--limit N` (translate only the first N cues, for testing), `-o PATH` (single input only).

## How it works

1. The model reads the whole film once and writes a translation brief. The brief covers the characters, the xưng hô each pair uses and when it changes, fixed renderings for names and catchphrases, and the callbacks to keep consistent. If a model's context is too small for the whole film, the app translates without a brief.
2. The cues are translated in parallel batches of 20 (40 on OpenRouter). Every batch follows the brief and sees the 16 cues on either side as context. For each cue, the model first names the speaker and the listener and only then writes the translation. Subtitles carry no speaker names, and committing to who is talking stops anh/em from flipping mid-scene.
3. Each line that comes back is checked. Missing lines, lines left in English and lines in another script are asked for again, up to 3 tries per batch.

## Quality evaluation

`tests/eval/scenes.json` lists 21 hard scenes from the films in `test/` (pronoun shifts, wordplay, slang, songs, …), each with notes on what a good translation does. `tests/eval/scenes.md` is the readable version. The film subtitles aren't in the repo, so put your own copies in `test/` to run it.

```
python tests/eval/run_eval.py --variant baseline          # translate all scenes with the app's saved connection
python tests/eval/run_eval.py --variant v1                # after a change
python tests/eval/run_eval.py --review v1                 # side-by-side review.md: v1 vs baseline
python tests/eval/run_eval.py --variant v1 --judge MODEL  # plus a blind A/B judge on the same connection
```

Results go to `.claude/hillclimb/`.

## Tests and build

```
python -m unittest discover -s tests          # offline: fake model and fake local services
python -m venv .build && .build\Scripts\pip install -r requirements.txt pyinstaller
.build\Scripts\python -m PyInstaller --onefile --windowed --name Movietsub gui.py
```

Build from a clean venv. Otherwise PyInstaller bundles every large package in your global Python, such as torch.
