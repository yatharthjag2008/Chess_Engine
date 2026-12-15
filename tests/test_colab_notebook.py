"""The Colab training notebook (notebooks/colab_train.ipynb) stays in step with the scripts and config it runs."""

import ast
import json
import re
from pathlib import Path

from chess_engine.config import load_config

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "colab_train.ipynb"


def code_cells() -> list[str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def test_every_code_cell_is_python():
    cells = code_cells()
    assert len(cells) >= 6
    for source in cells:
        ast.parse(source)          # plain Python, no shell magics, so a cell's failure stops "Run all"


def test_every_script_and_option_it_runs_exists():
    text = "\n".join(code_cells())
    calls = re.findall(r"python scripts/(\w+)\.py([^\"\n]*)", text)
    assert {name for name, _ in calls} >= {"prepare_games", "build_dataset", "train", "plot_training", "evaluate"}
    for name, rest in calls:
        script = (ROOT / "scripts" / f"{name}.py").read_text(encoding="utf-8")
        for option in re.findall(r"--[a-z][a-z-]*", rest):
            assert f'"{option}"' in script, f"scripts/{name}.py has no {option} option"


def test_stop_and_cpu_runtime_are_handled():
    text = "\n".join(code_cells())
    # Stop reaches a command only through run(): its own process group, under bash (sh dies on Ctrl+C and
    # hides the command's exit code, so a clean stop of training would look like a failure).
    assert "start_new_session=True" in text and 'executable="/bin/bash"' in text
    assert "os.killpg(proc.pid" in text and "_render_traceback_" in text
    # No GPU is not an error: the dataset can be built on a CPU runtime.
    assert "raise RuntimeError(\"No GPU" not in text and "elif not GPU:" in text
    # Progress bars stay on during the long build, printed every 2 minutes.
    assert "--no-progress" not in text and 'TQDM_MININTERVAL="120"' in text


def test_the_colab_config_streams_a_bigger_model_on_a_gpu():
    cfg = load_config(ROOT / "configs" / "colab.yaml")
    assert cfg.training.device == "cuda" and cfg.training.in_memory is False
    assert (cfg.model.channels, cfg.model.residual_blocks) == (128, 10)
    assert cfg.data.sample.enabled and cfg.data.sample.max_games == 500_000
    assert "configs/colab.yaml" in "\n".join(code_cells())


def test_checkpoints_fit_on_a_nearly_full_drive():
    # Checkpoints replaced on Google Drive go to its Trash and still count: few of them, and the notebook checks the
    # free space before training, warns while training, and says so when it has to start a run again.
    cfg = load_config(ROOT / "configs" / "colab.yaml")
    assert cfg.training.checkpoint_every_steps >= 5000 and cfg.training.keep_checkpoints <= 2
    text = "\n".join(code_cells())
    assert "shutil.disk_usage(DRIVE_DIR)" in text and "watch=watch_drive" in text
    assert "training starts again from step 0" in text
