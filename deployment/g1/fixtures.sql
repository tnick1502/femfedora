-- Отдельная миграция стенда. Здесь нет Supabase или персональных данных.
begin;
do $$ begin
  if current_database() <> 'integration' or current_user <> 'integration'
      or to_regnamespace('auth') is not null then
      raise exception 'Only the synthetic integration database is supported';
  end if;
end $$;
select pg_advisory_xact_lock(61782);
create table if not exists public.tg_users(id uuid primary key,telegram_id bigint generated always as identity unique,timezone text);
create table if not exists public.pregnancy_logs(id uuid primary key default gen_random_uuid(),tg_user_id bigint,
    logged_at timestamptz,log_type text,value jsonb);
create table if not exists public.daily_metrics(id uuid primary key default gen_random_uuid(),tg_user_id uuid,
    pressure_entries jsonb,metric_date date);
create table if not exists public.reports(id uuid primary key,tg_user_id uuid,status text,is_mine boolean,
    sample_date date,parsed_markers_count integer,file_type text,source text);
create table if not exists public.marker_aliases(id uuid primary key,marker_code text,status text);
create table if not exists public.report_values(id uuid primary key default gen_random_uuid(),report_id uuid,
    marker_code text,marker_alias_id uuid,value_numeric numeric,unit text,value_text text);
create table if not exists public.g1_fixtures(
  slot smallint primary key check (slot between 0 and 63), owner_id uuid unique not null,
  created_at timestamptz not null default now());
-- Единственная дополнительная учётная запись стенда. Повторный запуск сохраняет доступ.
create table if not exists public.g1_colleague(
  login text primary key check (login = 'leo'),
  salt text not null check (length(salt) = 32),
  password_hash bytea not null check (octet_length(password_hash) = 32),
  revision uuid not null default gen_random_uuid(),
  issued_at timestamptz not null default now());
revoke all on public.g1_colleague from public;
commit;
