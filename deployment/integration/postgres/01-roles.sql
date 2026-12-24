-- Однократно от DBA в целевом проекте приложения. Пароли назначить отдельно.
-- Остановиться, если одна из ролей уже существует или схема не пуста.
begin;
set local search_path = pg_catalog, pg_temp;
create role ml_migrator login nosuperuser nocreatedb nocreaterole noinherit noreplication nobypassrls;
create role ml_runtime login nosuperuser nocreatedb nocreaterole noinherit noreplication nobypassrls;
do $$
begin
    if to_regnamespace('ml') is null then
        create schema ml authorization ml_migrator;
    elsif exists (select from pg_depend where refclassid='pg_namespace'::regclass
                  and refobjid='ml'::regnamespace) then
        raise exception 'Схема ml уже содержит объекты. Сначала сверить версии и владельцев.';
    else
        alter schema ml owner to ml_migrator;
    end if;
    execute format('grant connect on database %I to ml_migrator, ml_runtime', current_database());
    if has_schema_privilege('ml_runtime','public','CREATE')
       or has_database_privilege('ml_runtime',current_database(),'CREATE') then
        raise exception 'Проверить унаследованное право CREATE на public или БД';
    end if;
end $$;
revoke all on schema ml from public, anon, authenticated, service_role;
grant usage on schema ml to ml_runtime;
alter role ml_runtime set search_path = pg_catalog, pg_temp;
alter role ml_migrator set search_path = pg_catalog, ml, pg_temp;
alter role ml_runtime set default_transaction_isolation = 'read committed';
alter role ml_migrator set default_transaction_isolation = 'read committed';
commit;
