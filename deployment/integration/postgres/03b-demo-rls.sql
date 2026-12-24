-- Необязательный шаблон для проверки в selfleo. Подходит для новой установки
-- с фиксированным списком демо-героинь. До запуска выполнить проверки из README.
-- psql -X -v ON_ERROR_STOP=1 -v demo_uuids=uuid1,uuid2 -f 03b-demo-rls.sql
-- В policy сохраняются константы, подмена session GUC приложением не меняет список.
begin;
set local search_path = pg_catalog, pg_temp;
set local app.pilot_ids = :'demo_uuids';
do $$
declare
    ids uuid[] := string_to_array(current_setting('app.pilot_ids'), ',')::uuid[];
    item record;
    predicate text;
begin
    if coalesce(cardinality(ids),0)=0
       or (select count(*) from public.tg_users where id=any(ids) and is_demo is true)<>cardinality(ids) then
        raise exception 'Нужны уникальные UUID существующих демо-героинь';
    end if;
    if exists(select from public.tg_users a join public.tg_users b
              on b.telegram_id=a.telegram_id and b.id<>a.id where a.id=any(ids)) then
        raise exception 'Повторяющийся telegram_id в тестовой группе';
    end if;
    if exists(select from ml.emo_sessions where removed_at is null and not (user_id=any(ids))) then
        raise exception 'Новый список скроет существующие связи EMO';
    end if;

    for item in select * from (values
        ('tg_users', 'id'),
        ('user_profiles','tg_user_id'),
        ('daily_metrics','tg_user_id'),
        ('user_legal_consents','tg_user_id'),
        ('chat_sessions','tg_user_id'),
        ('reports','tg_user_id'),
        ('pregnancy_logs',null),
        ('report_values',null),
        ('chat_messages',null)
    ) as wanted(tbl, owner_col)
    loop
        if not (select relrowsecurity from pg_class where oid=format('public.%I',item.tbl)::regclass) then
            raise exception 'RLS не включена на %',item.tbl;
        end if;
        predicate := case item.tbl
          when 'pregnancy_logs' then 'tg_user_id in (select u.telegram_id from public.tg_users u)'
          when 'report_values' then 'report_id in (select r.id from public.reports r)'
          when 'chat_messages' then 'session_id in (select s.id from public.chat_sessions s)'
          else format('%I = any(%L::uuid[])',item.owner_col,ids) end;
        -- Отдельная ограничивающая политика нужна даже при существующем TO PUBLIC.
        execute format('create policy ml_demo_limit on public.%I as restrictive for select to ml_runtime using (%s)',
                       item.tbl,predicate);
        execute format('create policy ml_demo_read on public.%I for select to ml_runtime using (%s)',
                       item.tbl,predicate);
    end loop;
end $$;
commit;
