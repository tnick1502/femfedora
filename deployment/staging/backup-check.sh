#!/bin/sh
# Только синтетический стенд. Сохраняет архивы локально и восстанавливает каждый в закрытой БД.
set -eu
umask 077
cd /opt/fem-ml-stage
test "$(docker compose ps -q pg)" = "$(docker inspect -f '{{.Id}}' fem-ml-stage-pg-1)"
run=$(date -u +%Y%m%dT%H%M%SZ)-$$
folder="backups/$run"
mkdir -p backups
mkdir "$folder"
pg() { docker compose exec -T pg "$@"; }
for name in reasoning emo integration; do
    file="$folder/$name.dump"
    dest="restore_${name}_$(date +%s)_$$"
    pg pg_dump -U postgres -Fc -d "$name" >"$file"
    pg createdb -U postgres -T template0 "$dest"
    trap 'pg dropdb -U postgres "$dest"' EXIT
    pg psql -U postgres -X -v ON_ERROR_STOP=1 -c "revoke all on database $dest from public;"
    pg pg_restore -U postgres --exit-on-error --single-transaction -d "$dest" <"$file"
    case "$name" in
        reasoning) query='select max(version)::text from schema_migrations';;
        emo) query='select version_num from alembic_version';;
        integration) query="select string_agg(name || sha256,',' order by name) from ml.migrations";;
    esac
    expected=$(pg psql -U postgres -d "$name" -XAt -v ON_ERROR_STOP=1 -c "$query")
    test -n "$expected"
    test "$expected" = "$(pg psql -U postgres -d "$dest" -XAt -v ON_ERROR_STOP=1 -c "$query")"
    pg dropdb -U postgres "$dest"
    trap - EXIT
    echo "$name restored and migration history verified"
done
(cd "$folder" && sha256sum ./*.dump > SHA256SUMS && sha256sum -c SHA256SUMS)
echo "$folder"
