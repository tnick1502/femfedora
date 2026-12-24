#!/bin/sh
set -eu
for role in reasoning emo integration test_ring test_reasoning test_emo; do
    key="PASSWORD_${role}"
    password=$(printenv "$key")
    psql -X -v ON_ERROR_STOP=1 --username postgres -v name="$role" -v pass="$password" <<'SQL'
CREATE ROLE :"name" LOGIN PASSWORD :'pass' CONNECTION LIMIT 10;
CREATE DATABASE :"name" OWNER :"name";
REVOKE ALL ON DATABASE :"name" FROM PUBLIC;
GRANT CONNECT ON DATABASE :"name" TO :"name";
SQL
done
