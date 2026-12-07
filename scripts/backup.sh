#!/bin/sh
# Daily PostgreSQL dump with 7-day retention. Restore: gunzip -c FILE | psql -h postgres -U qa qa
set -eu
f="/backups/qa-$(date +%Y%m%d-%H%M%S).sql.gz"
pg_dump -h postgres -U qa qa | gzip > "$f"
find /backups -name 'qa-*.sql.gz' -mtime +7 -delete
echo "backup written: $f"
