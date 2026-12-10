#!/usr/bin/env bash
set -euo pipefail

required=(TARGET_DIR DATABASE_PATH BUNDLE_BACKUP DB_BACKUP SERVICE_NAME SYSTEMCTL_CMD HEALTH_PROBE_CMD PYTHON_BIN)
for key in "${required[@]}"; do
  [[ -n "${!key:-}" ]] || { echo "missing required input: $key" >&2; exit 2; }
done
[[ -d "$TARGET_DIR" && -d "$BUNDLE_BACKUP" && -f "$DB_BACKUP" ]] || { echo "target or rollback backup missing" >&2; exit 2; }
"$SYSTEMCTL_CMD" stop "$SERVICE_NAME"
"$PYTHON_BIN" - "$DB_BACKUP" <<'PY'
import sqlite3, sys
with sqlite3.connect(sys.argv[1]) as db:
    result = db.execute("PRAGMA integrity_check").fetchone()[0]
    if result != "ok": raise SystemExit(f"backup integrity_check failed: {result}")
PY
ts=$(date -u +%Y%m%dT%H%M%SZ)
failed="$TARGET_DIR.failed.$ts"
[[ ! -e "$failed" ]] || { echo "backup path already exists: $failed" >&2; exit 1; }
bundle_stage=$(mktemp -d "${TARGET_DIR}.rollback.XXXXXX")
cp -a "$BUNDLE_BACKUP/." "$bundle_stage/"
find "$bundle_stage" -type f \( -name '*-wal' -o -name '*-shm' \) -delete
db_stage=$(mktemp "${TARGET_DIR}.db-restore.XXXXXX")
rm -f -- "${DATABASE_PATH}-wal" "${DATABASE_PATH}-shm"
cp -- "$DB_BACKUP" "$db_stage"
mv -- "$TARGET_DIR" "$failed"
if ! mv -- "$bundle_stage" "$TARGET_DIR"; then
  mv -- "$failed" "$TARGET_DIR"
  echo "bundle restore rename failed; original target restored" >&2
  exit 1
fi
mv -- "$db_stage" "$DATABASE_PATH"
"$PYTHON_BIN" - "$DATABASE_PATH" <<'PY'
import sqlite3, sys
with sqlite3.connect(sys.argv[1]) as db:
    result = db.execute("PRAGMA integrity_check").fetchone()[0]
    if result != "ok": raise SystemExit(f"restored integrity_check failed: {result}")
PY
if ! "$SYSTEMCTL_CMD" start "$SERVICE_NAME" || ! bash -lc "$HEALTH_PROBE_CMD"; then
  echo "rollback restart/health probe failed; previous bundle remains at $failed" >&2
  exit 1
fi
echo "rollback complete; replaced bundle retained at $failed"
