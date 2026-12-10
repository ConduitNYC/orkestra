#!/usr/bin/env bash
set -euo pipefail

required=(TARGET_DIR DATABASE_PATH BACKUP_ROOT ARCHIVE_PATH ARCHIVE_SHA256 REVIEWED_COMMIT SERVICE_NAME SYSTEMCTL_CMD HEALTH_PROBE_CMD PYTHON_BIN)
for key in "${required[@]}"; do
  [[ -n "${!key:-}" ]] || { echo "missing required input: $key" >&2; exit 2; }
done
[[ -d "$TARGET_DIR" && -f "$DATABASE_PATH" && -f "$ARCHIVE_PATH" ]] || { echo "target, database, or archive missing" >&2; exit 2; }
actual_sha=$(sha256sum "$ARCHIVE_PATH" | awk '{print $1}')
[[ "$actual_sha" == "$ARCHIVE_SHA256" ]] || { echo "archive SHA-256 mismatch" >&2; exit 1; }
archive_commit=$(git get-tar-commit-id < "$ARCHIVE_PATH")
[[ -n "$archive_commit" && "$archive_commit" == "$REVIEWED_COMMIT" ]] || { echo "archive commit does not match REVIEWED_COMMIT" >&2; exit 1; }
if [[ -d "$TARGET_DIR/.git" ]]; then
  [[ -z "$(git -C "$TARGET_DIR" status --porcelain)" ]] || { echo "target working tree is dirty" >&2; exit 1; }
  if [[ -n "${EXPECTED_HEAD_SHA:-}" ]]; then
    [[ "$(git -C "$TARGET_DIR" rev-parse HEAD)" == "$EXPECTED_HEAD_SHA" ]] || { echo "target HEAD does not match EXPECTED_HEAD_SHA" >&2; exit 1; }
  fi
fi

ts=$(date -u +%Y%m%dT%H%M%SZ)
bundle_backup="$BACKUP_ROOT/bundle.$ts"
db_backup="$BACKUP_ROOT/database.$ts"
prev="$TARGET_DIR.prev.$ts"
[[ ! -e "$bundle_backup" && ! -e "$db_backup" && ! -e "$prev" ]] || { echo "backup path already exists" >&2; exit 1; }
mkdir -p "$BACKUP_ROOT"
stage=$(mktemp -d "${TARGET_DIR}.stage.XXXXXX")
chmod 0755 "$stage"
stopped=0
swapped=0
cleanup() {
  if [[ "$stopped" -eq 1 && "$swapped" -eq 0 ]]; then
    if [[ ! -d "$TARGET_DIR" && -d "$prev" ]]; then
      mv -- "$prev" "$TARGET_DIR" || true
    fi
    "$SYSTEMCTL_CMD" start "$SERVICE_NAME" || true
  fi
  [[ -z "${stage:-}" || ! -d "$stage" ]] || rm -rf -- "$stage"
}
trap cleanup EXIT

"$SYSTEMCTL_CMD" stop "$SERVICE_NAME"
stopped=1
cp -a "$TARGET_DIR" "$bundle_backup"
find "$bundle_backup" -type f \( -name '*-wal' -o -name '*-shm' \) -delete
"$PYTHON_BIN" - "$DATABASE_PATH" "$db_backup" <<'PY'
import sqlite3, sys
with sqlite3.connect(sys.argv[1]) as source, sqlite3.connect(sys.argv[2]) as dest:
    source.backup(dest)
PY
tar -xf "$ARCHIVE_PATH" -C "$stage"
[[ -n "$(find "$stage" -mindepth 1 -maxdepth 1 -print -quit)" ]] || { echo "archive extracted no files" >&2; exit 1; }
if [[ -e "$TARGET_DIR/.git" ]]; then
  cp -a -- "$TARGET_DIR/.git" "$stage/"
fi
if [[ -e "$TARGET_DIR/.orkestra" ]]; then
  cp -a -- "$TARGET_DIR/.orkestra" "$stage/"
  find "$stage/.orkestra" -type f \( -name '*-wal' -o -name '*-shm' \) -delete
fi
mv -- "$TARGET_DIR" "$prev"
mv -- "$stage" "$TARGET_DIR"
stage=""
swapped=1
if ! "$SYSTEMCTL_CMD" start "$SERVICE_NAME" || ! bash -lc "$HEALTH_PROBE_CMD"; then
  echo "promotion restart/health probe failed; previous bundle remains at $prev" >&2
  echo "rollback command: TARGET_DIR='$TARGET_DIR' DATABASE_PATH='$DATABASE_PATH' BUNDLE_BACKUP='$prev' DB_BACKUP='$db_backup' SERVICE_NAME='$SERVICE_NAME' SYSTEMCTL_CMD='$SYSTEMCTL_CMD' HEALTH_PROBE_CMD='$HEALTH_PROBE_CMD' PYTHON_BIN='$PYTHON_BIN' scripts/rollback_orkestra.sh" >&2
  exit 1
fi
echo "promotion complete; bundle backup=$bundle_backup previous=$prev database backup=$db_backup"
