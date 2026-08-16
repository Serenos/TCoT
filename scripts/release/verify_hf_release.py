#!/usr/bin/env python3
"""Verify staged TCoT artifacts against Hugging Face repository metadata."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi


REPO_ROOT = Path(__file__).resolve().parents[2]

REPOSITORIES = (
    ("Sereno/TCoT-Single", "model", "models/TCoT-Single"),
    ("Sereno/TCoT-Multi", "model", "models/TCoT-Multi"),
    ("Sereno/TCoT-LIBERO-RLDS", "dataset", "datasets/TCoT-LIBERO-RLDS"),
)


def load_checksums(root: Path) -> dict[str, str]:
    checksums = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ", 1)
        checksums[path] = digest
    return checksums


def verify_repository(api: HfApi, repo_id: str, repo_type: str, root: Path) -> None:
    info = api.repo_info(repo_id, repo_type=repo_type, files_metadata=True)
    remote = {item.rfilename: item for item in info.siblings}
    local = {
        str(path.relative_to(root)): path
        for path in root.rglob("*")
        if path.is_file() and ".cache" not in path.relative_to(root).parts
    }
    expected_remote = set(local) | {".gitattributes"}
    if set(remote) != expected_remote:
        missing = sorted(expected_remote - set(remote))
        extra = sorted(set(remote) - expected_remote)
        raise RuntimeError(f"{repo_id}: missing={missing}, extra={extra}")

    checksums = load_checksums(root)
    for relative, path in local.items():
        sibling = remote[relative]
        if sibling.size != path.stat().st_size:
            raise RuntimeError(
                f"{repo_id}/{relative}: size {sibling.size} != {path.stat().st_size}"
            )
        if sibling.lfs is not None:
            remote_sha = sibling.lfs.get("sha256")
            if remote_sha != checksums[relative]:
                raise RuntimeError(
                    f"{repo_id}/{relative}: SHA256 {remote_sha} != {checksums[relative]}"
                )

    visibility = "private" if info.private else "public"
    print(f"{repo_id}: OK ({len(local)} files, {visibility}, {info.sha})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--staging",
        type=Path,
        default=REPO_ROOT / "release_staging",
    )
    args = parser.parse_args()
    api = HfApi()
    for repo_id, repo_type, relative in REPOSITORIES:
        verify_repository(api, repo_id, repo_type, args.staging / relative)


if __name__ == "__main__":
    main()
