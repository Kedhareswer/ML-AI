"""Bring the Puzzle Arena Space in line with a folder built by make_hf_space.sh.

    sh scripts/make_hf_space.sh build/hf-space
    python scripts/sync_hf_space.py build/hf-space            # show what would change
    python scripts/sync_hf_space.py build/hf-space --apply    # upload it as one commit

Every file is compared by content hash, so the Space never runs a mix of old and new code.
README.md is left alone: the Space page has its own README. .gitattributes is synced too,
since a large file it does not list is checked out as a pointer and fails to load.
"""
import argparse
import hashlib
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

KEEP = {"README.md"}


def blob_sha(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("--repo", default="Kedhareswer/puzzle-arena")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--message", default="Sync the Space with the repository")
    args = parser.parse_args()
    root, api = Path(args.folder), HfApi()
    remote = {s.rfilename: s for s in api.repo_info(args.repo, repo_type="space", files_metadata=True).siblings}
    local = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    ops = []
    for name, path in sorted(local.items()):
        if name in KEEP:
            continue
        data, old = path.read_bytes(), remote.get(name)
        same = old is not None and (old.lfs.sha256 == hashlib.sha256(data).hexdigest() if old.lfs else old.blob_id == blob_sha(data))
        if not same:
            ops.append(CommitOperationAdd(name, str(path)))
            print("update" if old else "add   ", name)
    for name in sorted(set(remote) - set(local) - KEEP):
        ops.append(CommitOperationDelete(name))
        print("delete", name)
    if not ops:
        print("The Space already matches.")
    elif args.apply:
        print(api.create_commit(args.repo, ops, commit_message=args.message, repo_type="space").commit_url)
    else:
        print(f"{len(ops)} changes; run again with --apply to upload them.")


if __name__ == "__main__":
    main()
