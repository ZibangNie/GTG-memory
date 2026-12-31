"""Split and output policy shared by training and standalone evaluation."""

from datetime import datetime
from pathlib import Path


def split_ids(config, is_eval):
    """Open only the split files required for the requested operation."""
    task = Path(config["root_data_dir"]) / config["dataset_name"]

    def read(key):
        path = task / (config[key + "_split"] + ".txt")
        lines = path.read_text(encoding="utf-8").splitlines()
        ids = [line.strip() for line in lines if line.strip()]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"Empty split or duplicate video IDs in {path}")
        return ids

    if is_eval:
        return {"test": read("test")}

    if config["test_split"] in (config["train_split"], config["val_split"]):
        raise ValueError("The test split cannot be used for training or validation")
    train = read("train")
    if config["naming"] == "CaptainCook4D" and config["train_split"] == config["val_split"]:
        # Historical CaptainCook4D configs only supply training and test files.
        # Use a stable, video-level holdout independent of filesystem order.
        val = sorted(train)[::5]
        held_out = set(val)
        train = [video for video in train if video not in held_out]
        if not train:
            raise ValueError("Need at least two videos for a validation holdout")
    else:
        val = read("val")
        if set(train).intersection(val):
            raise ValueError("Training and validation video IDs overlap")
    return {"train": train, "val": val}


def scoring_labels(naming, actiontype2idx):
    """Keep the error-class denominator fixed without inspecting any video labels."""
    exclusions = {"Normal"}
    if naming == "CaptainCook4D":
        exclusions.add("Other")
    ignored = sorted(name for name, index in actiontype2idx.items()
                     if name in exclusions or int(index) == 0)
    if len(ignored) == len(actiontype2idx):
        raise ValueError("No error classes in actiontype2idx.json")
    return ignored


def evaluation_split(is_training):
    return "val" if is_training else "test"


def create_run_directory(parent, tag, explicit_name=None):
    """Reserve a new run directory. Never reuse a checkpoint or evaluation folder."""
    name = explicit_name or f"{tag}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if name in (".", "..") or Path(name).name != name:
        raise ValueError("Use a directory name inside the task directory")
    output = Path(parent) / name
    output.mkdir(parents=True, exist_ok=False)
    return output


def prepare_run(task_dir, args):
    """Accept legacy programmatic callers which supply only dir and eval."""
    checkpoint = None
    if args.eval:
        checkpoint = task_dir / (getattr(args, "load_dir", None) or args.dir) / "best_checkpoint.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    tag = "eval" if args.eval else args.dir
    return checkpoint, create_run_directory(task_dir, tag, getattr(args, "save_dir", None))


def validation_directory(run_dir, epoch):
    path = Path(run_dir) / "validation" / f"epoch_{epoch:04d}"
    path.mkdir(parents=True, exist_ok=False)
    return path
