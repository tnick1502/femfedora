-- Образец для ревью в selfleo. Разрешения только на чтение для Core + EMO.
-- До выдачи прав проверить все действующие RLS policies (включая TO PUBLIC).
-- Роль ml_runtime должна видеть только согласованные синтетические профили.
begin;
set local search_path = pg_catalog, pg_temp;
do $$
declare
    source regclass;
begin
    foreach source in array array[
        'public.tg_users'::regclass, 'public.user_profiles'::regclass,
        'public.daily_metrics'::regclass, 'public.pregnancy_logs'::regclass,
        'public.reports'::regclass, 'public.report_values'::regclass,
        'public.chat_sessions'::regclass, 'public.chat_messages'::regclass,
        'public.user_legal_consents'::regclass
    ] loop
        if not (select relrowsecurity from pg_class where oid=source)
            or has_table_privilege('ml_runtime',source,'INSERT,DELETE,UPDATE,TRUNCATE') then
            raise exception 'Проверить RLS и права записи на % перед подключением', source;
        end if;
    end loop;
end $$;
grant usage on schema public to ml_runtime;
grant select (id,telegram_id,timezone) on public.tg_users to ml_runtime;
grant select (tg_user_id,version,profile_data) on public.user_profiles to ml_runtime;
grant select (id,tg_user_id,metric_date,pressure_entries) on public.daily_metrics to ml_runtime;
grant select (id,tg_user_id,logged_at,log_type,value) on public.pregnancy_logs to ml_runtime;
grant select (id,tg_user_id,status,is_mine,sample_date,parsed_markers_count,file_type,xmin)
    on public.reports to ml_runtime;
grant select (id,report_id,marker_code,marker_alias_id,unit,value_numeric,value_text,xmin)
    on public.report_values to ml_runtime;
grant select (id,status,marker_code) on public.marker_aliases to ml_runtime;
grant select (id,tg_user_id,webhook_session_id) on public.chat_sessions to ml_runtime;
grant select (id,session_id,content,status,run_id,agent_label,parent_message_id,is_user)
    on public.chat_messages to ml_runtime;
grant select (id,document_id,document_version,tg_user_id,accepted_at)
    on public.user_legal_consents to ml_runtime;
grant select (id,version,is_active) on public.legal_documents to ml_runtime;
commit;
