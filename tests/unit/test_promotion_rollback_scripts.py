from __future__ import annotations

import hashlib
import os
import sqlite3
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PROMOTE_SH = REPO_ROOT / "scripts" / "promote_orkestra.sh"


def _init_git_repo(repo: Path, content: str = "v1\n") -> str:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "app.txt").write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "app.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def _make_archive(src_repo: Path, archive_path: Path) -> tuple[str, str]:
    (src_repo / "app.txt").write_text("v2\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(src_repo), "add", "app.txt"], check=True)
    subprocess.run(["git", "-C", str(src_repo), "commit", "-q", "-m", "v2"], check=True)
    commit = subprocess.check_output(["git", "-C", str(src_repo), "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "-C", str(src_repo), "archive", "--format=tar", "-o", str(archive_path), commit], check=True)
    sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    return commit, sha256


def _base_env(tmp_path: Path) -> tuple[dict[str, str], Path, str]:
    target = tmp_path / "target"
    head_sha = _init_git_repo(target)
    archive_path = tmp_path / "release.tar"
    reviewed_commit, archive_sha = _make_archive(target, archive_path)
    subprocess.run(["git", "-C", str(target), "reset", "--hard", head_sha, "-q"], check=True)

    db_path = tmp_path / "state.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE t (x INT)")
        conn.execute("INSERT INTO t VALUES (1)")

    systemctl_stub = tmp_path / "systemctl_stub.sh"
    systemctl_stub.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    systemctl_stub.chmod(0o755)

    env = os.environ.copy()
    env.update({
        "TARGET_DIR": str(target),
        "DATABASE_PATH": str(db_path),
        "BACKUP_ROOT": str(tmp_path / "backups"),
        "ARCHIVE_PATH": str(archive_path),
        "ARCHIVE_SHA256": archive_sha,
        "REVIEWED_COMMIT": reviewed_commit,
        "EXPECTED_HEAD_SHA": head_sha,
        "SERVICE_NAME": "orkestra-test",
        "SYSTEMCTL_CMD": str(systemctl_stub),
        "HEALTH_PROBE_CMD": "true",
        "PYTHON_BIN": "python3",
    })
    return env, target, head_sha


def test_promote_rejects_dirty_target_tree(tmp_path: Path) -> None:
    env, target, _ = _base_env(tmp_path)
    (target / "dirty.txt").write_text("untracked", encoding="utf-8")
    proc = subprocess.run(["bash", str(PROMOTE_SH)], env=env, capture_output=True, text=True)
    assert proc.returncode == 1
    assert "dirty" in proc.stderr


def test_promote_rejects_mismatched_expected_head_sha(tmp_path: Path) -> None:
    env, _, _ = _base_env(tmp_path)
    env["EXPECTED_HEAD_SHA"] = "0" * 40
    proc = subprocess.run(["bash", str(PROMOTE_SH)], env=env, capture_output=True, text=True)
    assert proc.returncode == 1
    assert "EXPECTED_HEAD_SHA" in proc.stderr


def test_promote_preserves_git_across_swap(tmp_path: Path) -> None:
    env, target, head_sha = _base_env(tmp_path)
    proc = subprocess.run(["bash", str(PROMOTE_SH)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert (target / ".git").is_dir()
    assert (target / "app.txt").read_text(encoding="utf-8") == "v2\n"
    current_head = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
    assert current_head == head_sha
