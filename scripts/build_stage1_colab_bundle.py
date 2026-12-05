"""Build the Stage 1 Colab source ZIP, including the pinned team experiment."""
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
TEAM_COMMIT = "c4ecc5d994dc25e522c3b376b5ab4dc39defc4ad"
TEAM_RUN = "results/stage1/v1_r5_off_mixup/run.json"
TEAM_REPORT_COMMIT = "f51844bdd16be95b8eaf57c40c3a7fa5267603af"
TEAM_TRAINER = "src/v2a_offscreen/training/train.py"


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def main() -> None:
    scripts = (
        "download_labels", "download_split", "evaluate_stage1_test", "extract_dacvae_pe_core",
        "fit_offscreen_mlp", "predict_team_stage1_test", "run_dacvae_experiment", "run_team_r5_experiment", "train",
    )
    team_paths = git("ls-tree", "-r", "--name-only", TEAM_COMMIT, "src/v2a_offscreen").decode().splitlines()
    team_paths.append("configs/data/vggsound.yaml")
    split_files = ["data/splits/" + name for name in ("train.txt", "val.txt", "test.txt", "exclude.csv")]
    files = [
        "pyproject.toml", "configs/data/vggsound.yaml", "configs/model/v1_av.yaml", *split_files,
        *(f"scripts/{name}.py" for name in scripts),
        *(str(path.relative_to(ROOT)) for path in (ROOT / "src/v2a_offscreen").rglob("*.py")),
    ]
    output = ROOT / "outputs/colab/v2a_stage1_colab.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(ROOT / path, path)
        for path in sorted([*team_paths, *split_files]):
            source = git("show", f"{TEAM_COMMIT}:{path}")
            if path == TEAM_TRAINER:
                original = b'    amp = device.type == "cuda"\n'
                if source.count(original) != 1:
                    raise ValueError("Could not locate the pinned trainer's BF16 switch.")
                source = source.replace(
                    original,
                    b'    amp = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)\n'
                    b'    cfg["training_precision"] = "bf16-autocast" if amp else "fp32"\n'
                    b'    log(f"Training precision: {cfg[\'training_precision\']}")\n',
                )
                loop = b'    for epoch in range(1, tc["epochs"] + 1):\n'
                if source.count(loop) != 1:
                    raise ValueError("Could not locate the pinned trainer's epoch loop.")
                source = source.replace(loop, b'    for epoch in range(1, tc.get("max_epochs", tc["epochs"]) + 1):\n')
            archive.writestr(f"team_r5/{path}", source)
        archive.writestr("team_r5/run.json", git("show", f"{TEAM_REPORT_COMMIT}:{TEAM_RUN}"))
    with ZipFile(temporary) as archive:
        if bad_file := archive.testzip():
            raise OSError(f"Corrupt archive member: {bad_file}")
    temporary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
