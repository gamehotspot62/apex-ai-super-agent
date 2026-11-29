"""Atomic GitHub Cloud Publisher using authenticated `gh` CLI (zero local git.exe required).

Security guarantee:
- Uses `gh auth token` strictly in memory for HTTPS Authorization header; NEVER logs or prints tokens.
- Excludes `.env`, `.venv`, `__pycache__`, `logs/`, `*.zip`, and temporary caches.
"""

from __future__ import annotations

import base64
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import requests

ROOT = Path(__file__).resolve().parents[1]
OWNER = "gamehotspot62"
REPO = "apex-ai-super-agent"

EXCLUDE_DIRS = {".venv", "__pycache__", ".pytest_cache", ".git", "backups", "logs", "runtime_bridge"}
EXCLUDE_FILES = {".env", "apex_audit.sqlite", "APEX_AI_Super_Agent_Deliverable.zip"}


def get_gh_token() -> str:
    res = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=True)
    token = res.stdout.strip()
    if not token:
        raise RuntimeError("GitHub CLI not authenticated")
    return token


def should_include(rel_path: Path) -> bool:
    parts = set(rel_path.parts)
    if parts.intersection(EXCLUDE_DIRS):
        return False
    if rel_path.name in EXCLUDE_FILES or rel_path.suffix in {".pyc", ".pyo", ".tmp", ".zip", ".sqlite"}:
        return False
    # Keep repo lean & fast for GitHub Actions: skip M5/M15 raw intraday CSVs (live runner fetches fresh H1/H4)
    if len(rel_path.parts) >= 2 and rel_path.parts[0] == "data" and rel_path.parts[1] == "processed":
        name = rel_path.name
        if name.endswith("_M5.csv") or name.endswith("_M15.csv"):
            return False
        if "cross_assets" in rel_path.parts and name.endswith("_H1.csv"):
            return False
    return True


def main() -> None:
    token = get_gh_token()
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
    )

    api_base = f"https://api.github.com/repos/{OWNER}/{REPO}"

    # 1. Ensure repository exists (create with auto_init so main branch exists immediately)
    r_check = session.get(api_base, timeout=20)
    if r_check.status_code == 404:
        print(f"Creating public GitHub Cloud repository {OWNER}/{REPO}...")
        r_create = session.post(
            "https://api.github.com/user/repos",
            json={
                "name": REPO,
                "description": "APEX — Adaptive Predictive Execution & Market Intelligence (GitHub Cloud + Exness MT5)",
                "private": False,
                "auto_init": True,
                "has_issues": True,
            },
            timeout=30,
        )
        r_create.raise_for_status()
        print(f"Created repository: https://github.com/{OWNER}/{REPO}")
    else:
        r_check.raise_for_status()
        print(f"Using existing repository: https://github.com/{OWNER}/{REPO}")

    # 2. Get current HEAD commit & base tree on main
    ref_resp = session.get(f"{api_base}/git/ref/heads/main", timeout=20)
    ref_resp.raise_for_status()
    parent_sha = ref_resp.json()["object"]["sha"]

    commit_resp = session.get(f"{api_base}/git/commits/{parent_sha}", timeout=20)
    commit_resp.raise_for_status()
    base_tree_sha = commit_resp.json()["tree"]["sha"]

    # 3. Gather all files and upload blobs
    files_to_push: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
        for fn in filenames:
            fp = Path(dirpath) / fn
            rel = fp.relative_to(ROOT)
            if should_include(rel):
                files_to_push.append(fp)

    print(f"Uploading {len(files_to_push)} files as Git blobs to {OWNER}/{REPO}...")
    tree_entries: List[Dict[str, str]] = []
    for idx, fp in enumerate(sorted(files_to_push), 1):
        rel_posix = fp.relative_to(ROOT).as_posix()
        raw_bytes = fp.read_bytes()
        b64_content = base64.b64encode(raw_bytes).decode("ascii")
        b_resp = session.post(
            f"{api_base}/git/blobs",
            json={"content": b64_content, "encoding": "base64"},
            timeout=60,
        )
        b_resp.raise_for_status()
        blob_sha = b_resp.json()["sha"]
        tree_entries.append(
            {
                "path": rel_posix,
                "mode": "100644",
                "type": "blob",
                "sha": blob_sha,
            }
        )
        if idx % 20 == 0 or idx == len(files_to_push):
            print(f"  Uploaded {idx}/{len(files_to_push)} blobs...")

    # 4. Create new tree, commit, and update refs/heads/main atomically
    t_resp = session.post(
        f"{api_base}/git/trees",
        json={"base_tree": base_tree_sha, "tree": tree_entries},
        timeout=60,
    )
    t_resp.raise_for_status()
    new_tree_sha = t_resp.json()["sha"]

    c_resp = session.post(
        f"{api_base}/git/commits",
        json={
            "message": "feat(apex-cloud): deploy APEX v2.1 AI Super Agent to GitHub Cloud (Actions + Pages + MT5 EA)",
            "tree": new_tree_sha,
            "parents": [parent_sha],
        },
        timeout=30,
    )
    c_resp.raise_for_status()
    new_commit_sha = c_resp.json()["sha"]

    u_resp = session.patch(
        f"{api_base}/git/refs/heads/main",
        json={"sha": new_commit_sha, "force": False},
        timeout=30,
    )
    u_resp.raise_for_status()
    print(f"Pushed commit {new_commit_sha[:10]} to https://github.com/{OWNER}/{REPO}")

    # 5. Enable GitHub Pages (source: main branch, root /)
    p_resp = session.post(
        f"{api_base}/pages",
        json={"source": {"branch": "main", "path": "/"}},
        timeout=20,
    )
    if p_resp.status_code in (200, 201):
        print(f"GitHub Pages ENABLED: https://{OWNER}.github.io/{REPO}/")
    elif p_resp.status_code == 409:
        print(f"GitHub Pages already enabled: https://{OWNER}.github.io/{REPO}/")
    else:
        print(f"GitHub Pages response ({p_resp.status_code}): {p_resp.text}")


if __name__ == "__main__":
    main()
