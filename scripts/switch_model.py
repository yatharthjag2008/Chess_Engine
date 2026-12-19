"""Put a newly trained model on the website: every measurement its dial and rating estimate need, then the site files.

Usage:
    python scripts/switch_model.py checkpoints/colab_128x10_500k/best_model.pt          # run, or continue, every step
    python scripts/switch_model.py checkpoints/colab_128x10_500k/best_model.pt --plan   # only show the steps and what is done

First check the new model is better: python scripts/compare_models.py laptop_64x6 colab_128x10_500k

The steps (laptop times for a 128x10 model; each is skipped once its result exists, so stop with Ctrl+C whenever and
run the same command again to carry on):

1. scripts/accuracy_match.py --save: Stockfish judges the moves real players made and the moves the model would
   make, on validation positions (~1 hour).
2. scripts/fit_guard.py: the carefulness and blunder guard per rating, so the bot errs as often as real players
   (~1 minute).
3. scripts/evaluate_rating_estimation.py: how sure the "estimate my rating" feature should be with this model
   (~2-4 hours the first time; each finished split is kept).
4. scripts/calibrate_dial.py: the dial measured in games against Stockfish, about 1,200 of them (~3-5 hours; every
   finished game is kept).
5. The site files, all quick: site/data/dial.json, bot.model in configs/default.yaml (the local app, the Lichess bot
   and the scripts follow it too), site/model/ (scripts/build_site.py --export), site/data/rating.json
   (scripts/build_rating_prior.py), the site tests' reference numbers (scripts/site_reference.py), then the site's
   tests.

Then look at the site (step 5 assembled it in _site/: python -m http.server -d _site 8001, open
http://localhost:8001) and commit and push: GitHub Pages publishes it. To go back, git restore those files.

The measurements use this computer's dataset (data/processed/...). If the new model was trained on other games,
some of those positions may be ones it trained on; compare_models.py's leak check says how many.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
SITE_TESTS = ["tests/test_site.py", "tests/test_web_export.py", "tests/test_dial.py", "tests/test_rating_prior.py"]


@dataclass(frozen=True)
class Paths:
    """Where each step of one model's switch keeps its results."""

    model: Path            # the model file (absolute)
    shown: str             # as written in the config: relative to the project root when inside it
    name: str              # reports/elo/<name>_..., reports/rating/<name>/ (as evaluate.py names a model)
    work: Path             # reports/switch/<run>/: the config these steps run with
    accuracy: Path         # reports/accuracy/<run>/
    rating: Path           # reports/rating/<name>/
    calibration: Path      # reports/elo/<name>_calibration/

    @property
    def config(self) -> Path:
        return self.work / "config.yaml"

    @property
    def positions(self) -> Path:
        return self.accuracy / "positions_val.jsonl.gz"

    @property
    def fitted(self) -> Path:
        return self.accuracy / "fitted_dial.json"

    @property
    def dial(self) -> Path:
        return self.calibration / "dial.json"


def paths_for(model: Path, root: Path = ROOT) -> Paths:
    from chess_engine.eval.evaluate import model_name

    model = model.resolve()
    try:
        shown = model.relative_to(root.resolve()).as_posix()
    except ValueError:
        shown = model.as_posix()
    name = model_name(model)
    reports = root / "reports"
    return Paths(model=model, shown=shown, name=name, work=reports / "switch" / model.parent.name,
                 accuracy=reports / "accuracy" / model.parent.name, rating=reports / "rating" / name,
                 calibration=reports / "elo" / f"{name}_calibration")


def shown(path: Path) -> str:
    """A path as the reader would type it: relative to the project root when inside it."""
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def newer(path: Path, *than: Path) -> bool:
    """``path`` exists and was written after every one of ``than`` that exists."""
    if not path.is_file():
        return False
    return all(path.stat().st_mtime >= t.stat().st_mtime for t in than if t.is_file())


def accuracy_done(p: Paths) -> bool:
    results = p.accuracy / "results.json"
    if not (p.positions.is_file() and results.is_file()):
        return False
    made_with = json.loads(results.read_text(encoding="utf-8")).get("model", "")
    return Path(made_with).resolve() == p.model and newer(p.positions, p.model)


@dataclass(frozen=True)
class Step:
    title: str
    script: str
    args: tuple[str, ...]
    done: Callable[[Paths], bool]
    result: Callable[[Paths], Path]


STEPS = [
    Step("Mistakes per move, judged by Stockfish", "accuracy_match.py", ("--save",), accuracy_done,
         lambda p: p.positions),
    Step("The blunder guard fitted per rating", "fit_guard.py", (),
         lambda p: accuracy_done(p) and newer(p.fitted, p.positions), lambda p: p.fitted),
    Step("The rating estimate's temper", "evaluate_rating_estimation.py", (),
         lambda p: newer(p.rating / "results.json", p.model), lambda p: p.rating / "results.json"),
    Step("The dial, measured in games", "calibrate_dial.py", (),
         lambda p: newer(p.dial, p.fitted) and newer(p.fitted, p.positions), lambda p: p.dial),
]


def step_args(step: Step, p: Paths) -> list[str]:
    args = ["--config", str(p.config), *step.args]
    if step.script == "calibrate_dial.py":
        args += ["--dial", str(p.dial)]
    return args


def write_config(p: Paths) -> None:
    """The settings every step runs with: the defaults, with this model as the bot's."""
    p.work.mkdir(parents=True, exist_ok=True)
    text = ("# Written by scripts/switch_model.py: configs/default.yaml with this model as the bot's.\n"
            f"bot:\n  model: {p.shown}\n")
    if not p.config.is_file() or p.config.read_text(encoding="utf-8") != text:
        p.config.write_text(text, encoding="utf-8")


BOT_MODEL = re.compile(r"^(bot:[^\n]*\n(?:[ \t]+[^\n]*\n|[ \t]*\n)*?[ \t]+model:[ \t]*)(\S+)", re.MULTILINE)


def set_bot_model(config_text: str, model: str) -> str:
    """configs/default.yaml with ``bot.model`` set to ``model``, everything else (comments too) unchanged."""
    if not BOT_MODEL.search(config_text):
        raise ValueError("no bot.model line found in the config")
    return BOT_MODEL.sub(lambda m: m.group(1) + model, config_text, count=1)


def run(script: str, args: list[str], write: Callable[[str], None]) -> int:
    command = [sys.executable, str(ROOT / "scripts" / script), *args]
    write("$ python " + " ".join([f"scripts/{script}", *args]))
    sys.stdout.flush()                       # before the step's own output
    try:
        return subprocess.run(command, cwd=ROOT).returncode
    except KeyboardInterrupt:
        return 130


def publish(p: Paths, write: Callable[[str], None], run_tests: bool = True) -> int:
    """Step 5: the site files for this model, then the site's tests."""
    shutil.copyfile(p.dial, ROOT / "site" / "data" / "dial.json")
    write(f"site/data/dial.json <- {shown(p.dial)}")
    text = DEFAULT_CONFIG.read_text(encoding="utf-8")
    updated = set_bot_model(text, p.shown)
    if updated != text:
        DEFAULT_CONFIG.write_text(updated, encoding="utf-8")
    write(f"configs/default.yaml: bot.model is {p.shown}")
    for script, args in (("build_site.py", ["--export"]), ("build_rating_prior.py", []), ("site_reference.py", [])):
        code = run(script, args, write)
        if code:
            return code
    if not run_tests:
        return 0
    write("$ python -m pytest " + " ".join(SITE_TESTS))
    sys.stdout.flush()
    return subprocess.run([sys.executable, "-m", "pytest", "-q", *SITE_TESTS], cwd=ROOT).returncode


def show_plan(p: Paths, write: Callable[[str], None]) -> None:
    write(f"Switching the website to {p.shown} ({p.name}):")
    for i, step in enumerate(STEPS, 1):
        state = "done" if step.done(p) else "to do"
        write(f"  {i}. {step.title:<42} {state:<6} {shown(step.result(p))}")
    write(f"  5. {'The site files and their tests':<42} {'to do':<6} (quick; runs once 1-4 are done)")


def main(argv: list[str] | None = None, write: Callable[[str], None] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog="See the top of scripts/switch_model.py for the steps.")
    parser.add_argument("model", help="the new model file, e.g. checkpoints/colab_128x10_500k/best_model.pt")
    parser.add_argument("--plan", action="store_true", help="only show the steps and which are done")
    parser.add_argument("--no-tests", action="store_true", help="skip the site's tests at the end")
    args = parser.parse_args(argv)

    model = Path(args.model)
    if not model.is_absolute():
        model = (Path.cwd() / model) if (Path.cwd() / model).is_file() else ROOT / model
    if not model.is_file():
        print(f"error: no model file at {args.model}", file=sys.stderr)
        return 1
    p = paths_for(model)
    show_plan(p, write)
    if args.plan:
        return 0

    from chess_engine.model.inference import ModelFileError, load_model

    try:
        loaded = load_model(p.model)
    except ModelFileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    c = loaded.model.config
    write(f"Model: {c.channels} channels x {c.residual_blocks} blocks, "
          f"{sum(t.numel() for t in loaded.model.parameters()):,} numbers")
    del loaded
    write_config(p)

    start = time.perf_counter()
    for i, step in enumerate(STEPS, 1):
        if step.done(p):
            continue
        write(f"\n== Step {i} of 5: {step.title} ({time.perf_counter() - start:.0f} s so far)")
        code = run(step.script, step_args(step, p), write)
        if code or not step.done(p):
            stopped = code in (130, -2, 3221225786)          # Ctrl+C (on Windows, STATUS_CONTROL_C_EXIT)
            write(f"\nStep {i} {'was stopped' if stopped else f'did not finish (exit code {code})'}. "
                  "Run the same command again to carry on from it.")
            return code or 1
    write(f"\n== Step 5 of 5: the site files ({time.perf_counter() - start:.0f} s so far)")
    code = publish(p, write, run_tests=not args.no_tests)
    if code:
        write(f"\nStep 5 did not finish (exit code {code}); the files above have changed. Fix it and run the same "
              "command again, or put the old site back with: git restore site configs/default.yaml")
        return code
    write("\nDone. Look at the site: python -m http.server -d _site 8001, then open http://localhost:8001"
          "\nThen commit and push (git add -A, git commit, git push): GitHub Pages "
          "publishes it in a few minutes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
