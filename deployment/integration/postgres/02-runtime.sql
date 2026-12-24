-- После запуска мигратора. Выполнять от ml_migrator или DBA.
begin;
set local search_path = pg_catalog, pg_temp;
do $$
begin
    if (select array_agg(left(name,3) order by name) from ml.migrations)
        is distinct from array['001','010','020','030','040','050','060','070'] then
        raise exception 'Проверить журнал ml.migrations для приложения 0b32405473bf';
    end if;
    if exists (select from pg_class where relnamespace='ml'::regnamespace
               and relkind in ('r','p') and relowner <> 'ml_migrator'::regrole) then
        raise exception 'Проверить владельцев таблиц ml';
    end if;
end $$;
grant select, insert, update on
    ml.consents, ml.deletions, ml.cleanup, ml.worker_status, ml.reasoning_confirmations
    to ml_runtime;
grant select, insert on ml.reasoning_outcomes, ml.reasoning_events to ml_runtime;
grant select, update on ml.reasoning_schedule to ml_runtime;
grant select, insert, update, delete on
    ml.reasoning_episodes, ml.report_publications, ml.emo_sessions, ml.emo_turns,
    ml.delivery, ml.ring_links, ml.ring_nights to ml_runtime;
do $$
declare
    principal text;
begin
    if has_schema_privilege('ml_runtime','ml','CREATE')
       or has_table_privilege('ml_runtime','ml.migrations','SELECT,INSERT,UPDATE,DELETE,TRUNCATE')
       or has_function_privilege('ml_runtime','ml.lock_emo_episode(uuid)','execute')
       or has_table_privilege('ml_runtime','ml.deletions','DELETE,TRUNCATE')
       or exists(select from pg_roles where rolname='ml_runtime'
          and (rolsuper or rolcreaterole or rolcreatedb or rolbypassrls or rolreplication))
       or exists(select from pg_auth_members where member='ml_runtime'::regrole) then
        raise exception 'Избыточные права ml_runtime';
    end if;
    foreach principal in array array['anon','authenticated','service_role'] loop
        if has_schema_privilege(principal,'ml','USAGE,CREATE') then
            raise exception 'Клиентская роль % имеет доступ к ml', principal;
        end if;
    end loop;
end $$;
commit;
