#!/usr/bin/env bash
# Starts a local PostgreSQL 16 cluster and Redis for development/tests without Docker.
# Usage: scripts/dev_services.sh [start|stop]
set -euo pipefail
PGBIN=${PGBIN:-/usr/lib/postgresql/16/bin}
PGDATA=${PGDATA:-/tmp/qa_pgdata}
PGPORT=${PGPORT:-5433}
REDIS_PORT=${REDIS_PORT:-6380}
RUN_AS=""
[ "$(id -u)" = "0" ] && RUN_AS="runuser -u postgres --"

case "${1:-start}" in
  start)
    if [ ! -d "$PGDATA" ]; then
      mkdir -p "$PGDATA" && chown postgres "$PGDATA" 2>/dev/null || true
      $RUN_AS "$PGBIN/initdb" -D "$PGDATA" -U postgres --auth=trust -E UTF8 >/dev/null
    fi
    if ! $RUN_AS "$PGBIN/pg_ctl" -D "$PGDATA" status >/dev/null 2>&1; then
      $RUN_AS "$PGBIN/pg_ctl" -D "$PGDATA" -o "-p $PGPORT -k /tmp" -l "$PGDATA/log" -w start >/dev/null
    fi
    redis-cli -p "$REDIS_PORT" ping >/dev/null 2>&1 || redis-server --port "$REDIS_PORT" --daemonize yes --save "" >/dev/null
    echo "postgresql+psycopg://postgres@localhost:$PGPORT/postgres  redis://localhost:$REDIS_PORT/0"
    ;;
  stop)
    $RUN_AS "$PGBIN/pg_ctl" -D "$PGDATA" stop >/dev/null || true
    redis-cli -p "$REDIS_PORT" shutdown nosave >/dev/null 2>&1 || true
    ;;
esac
