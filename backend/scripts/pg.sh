#!/usr/bin/env bash
# Local Postgres control for Groundwork.
#
# The database lives on an external SSD (kept off the near-full internal disk)
# and runs from the binaries bundled with Postgres.app. This script is the
# single entry point the Makefile drives — `init`, `up`, `down`, `status`,
# `psql`, `migrate`, `reset`.
#
# Reviewers on a different machine: point PGDATA anywhere with space, or run the
# equivalent `docker compose up` (see docker-compose.yml) — the schema and DSN
# are identical either way.
set -euo pipefail

PGBIN="${GROUNDWORK_PGBIN:-/Applications/Postgres.app/Contents/Versions/latest/bin}"
PGDATA="${GROUNDWORK_PGDATA:-/Volumes/SSD/groundwork-pgdata}"
PGPORT="${GROUNDWORK_PGPORT:-5433}"
PGUSER="groundwork"
PGDB="groundwork"
SCHEMA="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/schema.sql"

die() { echo "error: $*" >&2; exit 1; }
[ -x "$PGBIN/pg_ctl" ] || die "Postgres binaries not found at $PGBIN (install Postgres.app, or set GROUNDWORK_PGBIN)"

case "${1:-}" in
  init)
    [ -f "$PGDATA/PG_VERSION" ] && { echo "cluster already exists at $PGDATA"; exit 0; }
    "$PGBIN/initdb" -D "$PGDATA" -U "$PGUSER" --encoding=UTF8 --locale=C
    "$0" up
    "$PGBIN/psql" -p "$PGPORT" -U "$PGUSER" -d postgres -c "ALTER ROLE $PGUSER WITH PASSWORD '$PGUSER';"
    "$PGBIN/psql" -p "$PGPORT" -U "$PGUSER" -d postgres -c "CREATE DATABASE $PGDB OWNER $PGUSER;"
    "$PGBIN/psql" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -f "$SCHEMA"
    echo "initialized $PGDB on port $PGPORT (data at $PGDATA)"
    ;;
  up)
    if "$PGBIN/pg_ctl" -D "$PGDATA" status >/dev/null 2>&1; then
      echo "already running"
    else
      [ -d "$PGDATA" ] || die "no cluster at $PGDATA — run: $0 init"
      "$PGBIN/pg_ctl" -D "$PGDATA" -o "-p $PGPORT" -l "$PGDATA/server.log" -w start
    fi
    ;;
  down)
    "$PGBIN/pg_ctl" -D "$PGDATA" -m fast stop 2>/dev/null && echo "stopped" || echo "not running"
    ;;
  status)
    "$PGBIN/pg_ctl" -D "$PGDATA" status || true
    ;;
  psql)
    shift
    exec "$PGBIN/psql" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" "$@"
    ;;
  migrate)
    # schema.sql is idempotent: re-applying it upgrades an existing database.
    "$PGBIN/psql" -p "$PGPORT" -U "$PGUSER" -d "$PGDB" -v ON_ERROR_STOP=1 -q -f "$SCHEMA"
    echo "schema up to date"
    ;;
  reset)
    "$0" down || true
    rm -rf "$PGDATA"
    "$0" init
    ;;
  *)
    echo "usage: $0 {init|up|down|status|psql|migrate|reset}" >&2
    exit 1
    ;;
esac
