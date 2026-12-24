-- Чтение на закрытой копии. Нужна пара подготовленных тестовых аккаунтов.
-- Запуск DBA через psql -v demo_uuid=... -v excluded_uuid=... -v ON_ERROR_STOP=1
begin isolation level repeatable read read only;
set local search_path = pg_catalog, pg_temp;
set local app.demo_uuid = :'demo_uuid';
set local app.excluded_uuid = :'excluded_uuid';
do $$
declare
    demo uuid := current_setting('app.demo_uuid')::uuid;
    excluded uuid := current_setting('app.excluded_uuid')::uuid;
    n bigint;
begin
    if row_security_active('public.chat_sessions') or row_security_active('public.tg_users')
        or demo=excluded or (select count(*) from public.tg_users where id in (demo,excluded))<>2 then
        raise exception 'Нужны DBA и два разных тестовых профиля, один вне пилота';
    end if;
    select count(*) into n from public.chat_sessions
        where tg_user_id=demo and webhook_session_id like 'psychologist-emo-%';
    if n=0 then raise exception 'У разрешённого профиля нет контрольной беседы EMO'; end if;
    perform set_config('app.expected_chats',n::text,true);
    select count(*) into n from ml.emo_sessions e join public.chat_sessions s
        on s.id=e.session_id and s.tg_user_id=e.user_id
        where e.removed_at is null and s.webhook_session_id like 'psychologist-emo-%';
    perform set_config('app.expected_bound',n::text,true);
end $$;
set local role ml_runtime;
do $$
declare
    demo uuid := current_setting('app.demo_uuid')::uuid;
    excluded uuid := current_setting('app.excluded_uuid')::uuid;
    n bigint;
begin
    if not exists(select from public.tg_users where id=demo)
       or not exists(select from public.user_profiles where tg_user_id=demo)
       or exists(select from public.tg_users where id=excluded)
       or exists(select from public.user_profiles where tg_user_id=excluded)
       or exists(select from public.chat_sessions where tg_user_id=excluded) then
        raise exception 'Проверить видимость тестовых профилей и изоляцию RLS';
    end if;
    select count(*) into n from public.chat_sessions
        where tg_user_id=demo and webhook_session_id like 'psychologist-emo-%';
    if n<>current_setting('app.expected_chats')::bigint then
        raise exception 'Скрыты контрольные сессии. Не включать задания';
    end if;
    select count(*) into n from ml.emo_sessions e join public.chat_sessions s
        on s.id=e.session_id and s.tg_user_id=e.user_id
        where e.removed_at is null and s.webhook_session_id like 'psychologist-emo-%';
    if n<>current_setting('app.expected_bound')::bigint then
        raise exception 'Скрыты существующие связи EMO. Не включать задания';
    end if;
end $$;
rollback;
