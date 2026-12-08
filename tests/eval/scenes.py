"""Quality-eval scene set: load the hard scenes and render them for review.

    python tests/eval/scenes.py            # writes tests/eval/scenes.md (the list you sign off)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from movietsub import is_ad, is_song, parse_srt, read_text  # noqa: E402

HERE = Path(__file__).resolve().parent


def load():
    """(films: {key: [Cue]}, scenes: [dict]) with cue numbers checked against the films."""
    data = json.loads((HERE / "scenes.json").read_text(encoding="utf-8"))
    films = {k: [c for c in parse_srt(read_text(ROOT / p)) if not is_ad(c.text)]
             for k, p in data["films"].items()}
    for s in data["scenes"]:
        a, b = s["cues"]
        n = len(films[s["film"]])
        if not (1 <= a <= b <= n):
            raise ValueError(f"scene {s['id']}: cues {a}-{b} outside 1-{n}")
    return films, data["scenes"]


def titles() -> dict:
    """Each film's title as the app guesses it from the file name (sent to the AI as context)."""
    from movietsub import guess_title  # noqa: PLC0415
    data = json.loads((HERE / "scenes.json").read_text(encoding="utf-8"))
    return {k: guess_title(ROOT / p) for k, p in data["films"].items()}


def render() -> str:
    films, scenes = load()
    total = sum(s["cues"][1] - s["cues"][0] + 1 for s in scenes)
    out = ["# Quality-eval scenes", "",
           f"{len(scenes)} scenes, {total} cues. Each is translated with the real pipeline "
           "(whole-film brief + surrounding cues as context) and graded on its own.", "",
           "| id | film | cues | scene | tags |", "|---|---|---|---|---|"]
    for s in scenes:
        a, b = s["cues"]
        out.append(f"| {s['id']} | {s['film']} | {a}-{b} ({b - a + 1}) | {s['title']} | {', '.join(s['tags'])} |")
    for s in scenes:
        a, b = s["cues"]
        cues = films[s["film"]][a - 1:b]
        out += ["", f"## {s['id']} - {s['title']}", "",
                f"**Why it's hard:** {s['hard']}", "", "**A good translation:**"]
        out += [f"- {g}" for g in s["good"]]
        out += ["", "````text"]
        out += [f"{a + i:>4}{' ♪' if is_song(c.text) else '  '} {c.text.replace(chr(10), ' / ')}"
                for i, c in enumerate(cues)]
        out += ["````"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (HERE / "scenes.md").write_text(render(), encoding="utf-8")
    films, scenes = load()
    print(f"wrote tests/eval/scenes.md: {len(scenes)} scenes")
