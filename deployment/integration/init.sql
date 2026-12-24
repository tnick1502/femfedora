-- Только новый том PostgreSQL сервисов. Выполняется самим образом postgres:16.
\set ON_ERROR_STOP on
\getenv core_password REASONING_PASSWORD
\getenv emo_password EMO_PASSWORD
CREATE ROLE reasoning LOGIN PASSWORD :'core_password' CONNECTION LIMIT 15;
CREATE ROLE emo LOGIN PASSWORD :'emo_password' CONNECTION LIMIT 15;
CREATE DATABASE reasoning OWNER reasoning;
CREATE DATABASE emo OWNER emo;
REVOKE ALL ON DATABASE reasoning, emo, postgres, template1 FROM PUBLIC;
GRANT CONNECT ON DATABASE reasoning TO reasoning;
GRANT CONNECT ON DATABASE emo TO emo;
