"""Resolve CoGen data folders from local paths or Kaggle dataset links."""

import importlib
import os
from pathlib import Path
import re
from urllib.parse import urlparse


COMPLETION_FILES = (
    "count.json", "content_feature.pt", "description_feature.pt", "item_cf_feature.pt", "bi_train.txt",
    "bi_valid_input.txt", "bi_valid_gt.txt", "bi_test_input.txt", "bi_test_gt.txt",
)
GENERATION_FILES = (
    "count.json", "bi_full.txt", "user_bundle_train.txt",
    "user_bundle_test.txt", "user_cf_feature.pt",
)


def add_dataset_arguments(parser, default_data_path):
    parser.add_argument(
        "--data_path", "--data-path", default=default_data_path,
        help="dataset folder, parent folder, or Kaggle dataset URL",
    )
    parser.add_argument(
        "--dataset_url", "--dataset-url", default=None,
        help="Kaggle dataset URL or owner/dataset handle; automatically locates CoGen files",
    )


def parse_kaggle_handle(source):
    """Accept dataset page URLs (including version URLs) or KaggleHub handles."""
    source = source.strip()
    if "://" in source:
        url = urlparse(source)
        if url.scheme != "https" or url.netloc.lower() not in ("kaggle.com", "www.kaggle.com"):
            raise ValueError("Expected an https://www.kaggle.com/datasets/owner/dataset URL.")
        parts = url.path.strip("/").split("/")
        if not parts or parts.pop(0) != "datasets":
            raise ValueError("Use a Kaggle dataset URL, not a competition or notebook URL.")
        source = "/".join(parts)
    source = source.rstrip("/")
    if not re.fullmatch(r"[\w-]+/[\w-]+(?:/versions/[1-9][0-9]*)?", source, flags=re.ASCII):
        raise ValueError("Expected owner/dataset or owner/dataset/versions/N.")
    return source


def download_kaggle_dataset(source):
    handle = parse_kaggle_handle(source)
    try:
        kagglehub = importlib.import_module("kagglehub")
    except ImportError as exc:
        raise ValueError("Kaggle links require kagglehub. Install it with: pip install kagglehub") from exc
    try:
        return Path(kagglehub.dataset_download(handle))
    except Exception as exc:
        raise ValueError(
            f"Could not load Kaggle dataset '{handle}': {exc}. "
            "Check network access and dataset permissions, or attach the dataset "
            "in Kaggle and pass its local folder with --data_path."
        ) from exc


def find_dataset_dir(root, name, required_files):
    """Find a complete dataset without copying or rearranging the input files."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset folder does not exist: {root}")

    # A supplied dataset folder or the legacy parent/name layout takes priority.
    for candidate in (root / name, root):
        if all((candidate / filename).is_file() for filename in required_files):
            return candidate

    counts = sorted(root.rglob("count.json"))
    # Never silently select another profile if the requested one is incomplete.
    selected_counts = [count for count in counts if count.parent.name.lower() == name.lower()]
    search_counts = selected_counts or counts
    candidates = sorted({
        count.parent for count in search_counts
        if all((count.parent / filename).is_file() for filename in required_files)
    })
    named = [candidate for candidate in candidates if candidate.name.lower() == name.lower()]
    if len(named) == 1:
        return named[0]
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        options = "\n  ".join(str(candidate) for candidate in candidates)
        raise ValueError(
            f"Multiple datasets found for --name {name}. Pass the exact folder via --data_path:\n  {options}"
        )
    if search_counts:
        details = []
        for count in search_counts[:5]:
            missing = [filename for filename in required_files if not (count.parent / filename).is_file()]
            details.append(f"{count.parent}: missing {', '.join(missing)}")
        raise ValueError("No complete CoGen dataset found. " + "; ".join(details))
    raise ValueError(
        f"No CoGen dataset found under {root}. Required files: {', '.join(required_files)}. "
        "The dataset must already contain CoGen's preprocessed files."
    )


def resolve_dataset_args(args, parser, stage):
    source = args.dataset_url
    if not source and "://" in args.data_path:
        source = args.data_path
    required = COMPLETION_FILES if stage == "completion" else GENERATION_FILES
    try:
        root = download_kaggle_dataset(source) if source else Path(args.data_path)
        args.dataset_dir = str(find_dataset_dir(root, args.name, required))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    # Keep the selected config profile (--name) independent of folder names.
    args.remote_dataset = bool(source)
    print(f"[DATA] Using {args.dataset_dir}")
    return args


def writable_rq_dir(args):
    """Default RQ output for remote/read-only Kaggle inputs."""
    working = Path("/kaggle/working")
    base = working if working.is_dir() else Path.cwd() / "outputs"
    subdir = Path(getattr(args, "item_ids_file", "pt/item_ids.pt")).parent
    # Configured artifact filenames must not move automatic outputs outside base.
    if subdir.is_absolute() or ".." in subdir.parts:
        subdir = Path("pt")
    return str(base / args.name / subdir)


def needs_writable_output(args):
    folder = Path(args.dataset_dir)
    return args.remote_dataset or folder.as_posix().startswith("/kaggle/input/") or not os.access(folder, os.W_OK)


def artifact_path(args, filename):
    """Resolve generation's RQ files from explicit output, prior run, or dataset."""
    rq_dir = getattr(args, "rq_dir", None)
    if rq_dir:
        return str(Path(rq_dir) / Path(filename).name)
    # Match completion's automatic writable output for the same dataset profile.
    if needs_writable_output(args):
        generated = Path(writable_rq_dir(args)) / Path(filename).name
        if generated.is_file():
            return str(generated)
    return str(Path(args.dataset_dir) / filename)
