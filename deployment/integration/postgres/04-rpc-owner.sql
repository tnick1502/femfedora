-- После миграций public и проверки владельца SECURITY DEFINER.
-- psql -X -v ON_ERROR_STOP=1 -v rpc_owner=ИМЯ_ПРОВЕРЕННОЙ_РОЛИ -f 04-rpc-owner.sql
begin;
set local search_path = pg_catalog, pg_temp;
set local app.expected_owner = :'rpc_owner';
do $$
declare
    owner_name text;
begin
    select pg_get_userbyid(proowner) into strict owner_name from pg_proc
    where oid='public.finalize_emo_turn(uuid,uuid,uuid,uuid,uuid,uuid,jsonb,text,text,text,jsonb)'::regprocedure
        and prosecdef;
    if owner_name <> current_setting('app.expected_owner') or
       owner_name in ('anon','authenticated','service_role','ml_runtime','ml_migrator','authenticator') then
        raise exception 'Неподходящий владелец finalize_emo_turn';
    end if;
    if (select rolsuper from pg_roles where rolname=owner_name) then
        raise notice 'Владелец уже имеет права суперпользователя. Дополнительные права не выдаются.';
        return;
    end if;
    execute format('grant usage on schema ml to %I', owner_name);
    execute format('grant select on ml.consents,ml.deletions,ml.emo_sessions,ml.emo_turns to %I', owner_name);
    execute format('grant update(updated_at) on ml.consents to %I', owner_name);
    execute format('grant update(removed_at) on ml.emo_sessions to %I', owner_name);
    execute format('grant update(status,updated_at) on ml.emo_turns to %I', owner_name);
    execute format('grant execute on function ml.lock_emo_episode(uuid) to %I', owner_name);
end $$;
commit;
