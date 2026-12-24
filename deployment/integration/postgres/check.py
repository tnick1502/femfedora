"""Exercise the application migrator, restricted roles and EMO RPC on disposable PostgreSQL 16."""

import os
import secrets
import subprocess
import sys
import time
from pathlib import Path
from subprocess import PIPE

HERE = Path(__file__).resolve().parent
APP = Path(sys.argv[1]).resolve()
DEMO = "b80c9543-6043-415c-ba22-9f9260876ad5"
OTHER = "aa1b91f1-2bc0-43d2-8d28-9cffa8da5d2f"
RPC = (
    "public.finalize_emo_turn(uuid,uuid,uuid,uuid,uuid,uuid,jsonb,text,text,text,jsonb)"
)
password = secrets.token_hex(32)
secret = secrets.token_hex(32)


def docker(*args, check=False, **kw):
    return subprocess.run(["docker", *args], text=True, check=check, **kw)


def sql(statement, *options, role="postgres", reject=None):
    res = docker(
        "exec",
        "-i",
        container,
        "psql",
        "-Xq",
        "-v",
        "ON_ERROR_STOP=1",
        "-U",
        role,
        "-d",
        "test_roles",
        *options,
        input=statement,
        stdout=PIPE,
        stderr=PIPE,
    )
    if reject:
        if not res.returncode or reject not in res.stderr:
            raise RuntimeError(f"Expected rejection ({reject}), exit {res.returncode}")
    elif res.returncode:
        raise RuntimeError(res.stderr.replace(secret, "***").replace(password, "***"))


def migrate(*args):
    url = f"postgresql://ml_migrator:{secret}@127.0.0.1:{port}/test_roles"
    subprocess.run(
        ["npm", "run", "ml:migrate", *args],
        cwd=APP,
        check=True,
        env={**os.environ, "ML_DATABASE_URL": url},
    )


def exercise():
    sql("""
        create role anon;
        create role authenticated;
        create role service_role;
        create role app_rpc_owner;
        create schema ml;
    """)
    sql((HERE / "01-roles.sql").read_text())
    sql(f"alter role ml_migrator password '{secret}'")
    migrate("--", "--dry-run")
    sql("do $$begin assert to_regclass('ml.migrations') is null; end$$;")
    migrate()
    migrate()
    sql((HERE / "02-runtime.sql").read_text(), role="ml_migrator")
    sql("create table ml.bad(id int)", role="ml_runtime", reject="permission denied")
    sql("delete from ml.deletions", role="ml_runtime", reject="permission denied")
    sql("select * from ml.migrations", role="ml_runtime", reject="permission denied")
    sql(
        "select ml.lock_emo_episode(gen_random_uuid())",
        role="ml_runtime",
        reject="permission denied",
    )
    for role in ["anon", "authenticated", "service_role"]:
        sql(f"set role {role}; select * from ml.consents", reject="permission denied")
    sql(
        """
        insert into ml.consents(user_id,scope,granted) values(gen_random_uuid(),'emo',true);
        update ml.reasoning_schedule set due_at=now() where job='tick';
        insert into ml.worker_status(name) values ('emo') on conflict(name) do update set failures=0;
    """,
        role="ml_runtime",
    )

    # Reuse the app's public fixture and full finalization assertions with the real ml schema.
    fixture = (APP / "server/modules/emo/__tests__/finalize.sql").read_text()
    sql(
        fixture[
            fixture.index("create table public.user_profiles") : fixture.index("\\ir ")
        ]
    )
    sql("""
        create table public.tg_users(id uuid primary key,telegram_id bigint,timezone text,is_demo boolean default false);
        create table public.daily_metrics(id uuid,tg_user_id uuid,metric_date date,pressure_entries jsonb);
        create table public.pregnancy_logs(id uuid,tg_user_id bigint,logged_at timestamptz,log_type text,value jsonb);
        create table public.reports(id uuid,tg_user_id uuid,status text,is_mine boolean,sample_date date,
            parsed_markers_count integer,file_type text);
        create table public.report_values(id uuid,report_id uuid,marker_code text,marker_alias_id uuid,
            unit text,value_numeric numeric,value_text text);
        create table public.marker_aliases(id uuid,status text,marker_code text);
    """)
    for name in ["20260909_chat_turn_ordering", "20261212020100_finalize_emo_turn"]:
        sql((APP / "supabase/migrations" / (name + ".sql")).read_text())
    sql(f"alter function {RPC} owner to app_rpc_owner")
    grant = (HERE / "03-public-read.sql").read_text()
    sql(grant, reject="Проверить RLS")
    for table in [
        "tg_users",
        "daily_metrics",
        "pregnancy_logs",
        "reports",
        "report_values",
        "user_profiles",
        "chat_sessions",
        "chat_messages",
        "user_legal_consents",
    ]:
        sql(f"alter table public.{table} enable row level security")
    sql(grant)
    sql(
        "select r.xmin, v.xmin from public.reports r join public.report_values v on v.report_id=r.id",
        role="ml_runtime",
    )
    sql(
        "update public.tg_users set timezone='UTC'",
        role="ml_runtime",
        reject="permission denied",
    )
    sql(
        "select * from public.chat_messages",
        role="ml_runtime",
        reject="permission denied",
    )
    sql("""
        grant usage on schema public to app_rpc_owner;
        grant select,update on public.chat_sessions,public.chat_messages,public.user_profiles,
            public.user_legal_consents,public.legal_documents to app_rpc_owner;
    """)
    for table in [
        "chat_sessions",
        "chat_messages",
        "user_profiles",
        "user_legal_consents",
    ]:
        sql(f"create policy test_owner on public.{table} to app_rpc_owner using (true)")
    owner = (HERE / "04-rpc-owner.sql").read_text()
    sql(owner, "-v", "rpc_owner=ml_runtime", reject="Неподходящий владелец")
    sql(owner, "-v", "rpc_owner=app_rpc_owner")
    checks = fixture[fixture.index("do $$\ndeclare") : fixture.index("rollback;")]
    sql(
        checks.replace(
            "insert into ml.consents values",
            "insert into ml.consents(user_id,scope,granted,revision) values",
        ).replace(
            "insert into ml.deletions values(uid)",
            "insert into ml.deletions(user_id) values(uid)",
        )
    )
    sql(f"""
        insert into public.tg_users(id) values ('{DEMO}'),('{OTHER}');
        insert into public.user_profiles(tg_user_id) values ('{DEMO}'),('{OTHER}');
        insert into public.chat_sessions(id,tg_user_id,webhook_session_id)
          values (gen_random_uuid(),'{DEMO}','psychologist-emo-demo');
        create policy test_user on public.tg_users for select to ml_runtime using (id='{DEMO}');
        create policy test_profile on public.user_profiles for select to ml_runtime using (tg_user_id='{DEMO}');
    """)
    visibility = (HERE / "05-visibility.sql").read_text()
    params = ["-v", "demo_uuid=" + DEMO, "-v", "excluded_uuid=" + OTHER]
    sql(visibility, *params, reject="Скрыты контрольные сессии")
    sql(
        f"create policy test_chat on public.chat_sessions for select to ml_runtime using (tg_user_id='{DEMO}')"
    )
    sql(visibility, *params, reject="Скрыты существующие связи")
    sql("""create policy test_linked on public.chat_sessions for select to ml_runtime using
           (exists(select from ml.emo_sessions e where e.session_id=id and e.user_id=tg_user_id))""")
    sql(visibility, *params)
    sql(
        "create policy test_too_wide on public.tg_users for select to ml_runtime using (true)"
    )
    sql(visibility, *params, reject="Проверить видимость")
    pilot = (HERE / "03b-demo-rls.sql").read_text()
    sql(pilot, "-v", f"demo_uuids={DEMO}", reject="Нужны уникальные")
    sql(f"update public.tg_users set is_demo=true where id='{DEMO}'")
    sql(pilot, "-v", f"demo_uuids={DEMO}", reject="Новый список скроет")
    sql(f"""
        insert into public.tg_users(id,is_demo) select user_id,true from ml.emo_sessions;
        update public.tg_users set telegram_id=case id when '{DEMO}'::uuid then 11 else 12 end;
        insert into public.pregnancy_logs(tg_user_id) values (11),(13);
        insert into public.reports(id,tg_user_id) values(gen_random_uuid(),'{DEMO}'),(gen_random_uuid(),'{OTHER}');
        insert into public.report_values(report_id) select id from public.reports;
        insert into public.chat_sessions(id,tg_user_id) values(gen_random_uuid(),'{OTHER}');
        insert into public.chat_messages(session_id,content)
          select id, 'test' from public.chat_sessions where tg_user_id in ('{DEMO}','{OTHER}');
        drop policy test_user on public.tg_users;
        drop policy test_profile on public.user_profiles;
        drop policy test_chat on public.chat_sessions;
        drop policy test_linked on public.chat_sessions;
    """)
    all_demos = (
        r"select string_agg(id::text, ',') as demo_uuids from public.tg_users where is_demo \gset"
        + "\n"
    )
    sql(all_demos + pilot, reject="Повторяющийся telegram_id")
    sql(f"update public.tg_users set telegram_id=13 where id='{OTHER}'")
    sql(all_demos + pilot)
    sql(visibility, *params)
    sql(
        """do $$ begin
          assert (select count(report_id) from public.report_values)=1;
          assert (select array_agg(tg_user_id) from public.pregnancy_logs)=array[11]::bigint[];
          assert (select count(session_id) from public.chat_messages where content='test')=1;
        end $$""",
        role="ml_runtime",
    )
    runtime_password = secrets.token_hex(32)
    document = "97c01624-8a11-48cb-ab07-c94c70ec0df7"
    sql(f"""
        alter role ml_runtime password '{runtime_password}';
        update public.tg_users set timezone='Europe/Moscow' where id='{DEMO}';
        update public.user_profiles set version=1,profile_data=jsonb_build_object(
            'reproductive_health',jsonb_build_object('current_state','pregnant',
              'active_pregnancy',jsonb_build_object('last_menstrual_period',(current_date-100)::text)))
        where tg_user_id='{DEMO}';
        insert into public.legal_documents values ('{document}','1',true);
        insert into public.user_legal_consents values(gen_random_uuid(),'{document}','1','{DEMO}',now());
    """)
    subprocess.run(
        ["node", "--require", "tsx/cjs", "-"],
        input=(HERE / "check-runtime.cjs").read_bytes(),
        cwd=APP,
        check=True,
        env={
            "PATH": os.environ["PATH"],
            "ML_DATABASE_URL": f"postgresql://ml_runtime:{runtime_password}@127.0.0.1:{port}/test_roles",
            "ML_SYNTHETIC_USERS": DEMO,
            "TEST_OTHER": OTHER,
            "EMO_CUTOVER": "pilot",
            "EMO_CHAT_ENABLED": "1",
            "EMO_AI_DOCUMENT_ID": document,
        },
    )
    print(
        "OK: migration rollback and replay, runtime ACL, RPC owner, consent, RLS visibility and isolation"
    )


if __name__ == "__main__":
    if (
        not (APP / "scripts/migrate-ml.ts").is_file()
        or not (APP / "node_modules/.bin/tsx").exists()
    ):
        raise SystemExit("Pass the application checkout after npm ci")
    container = docker(
        "run",
        "--rm",
        "-d",
        "--tmpfs",
        "/var/lib/postgresql/data",
        "-e",
        "POSTGRES_PASSWORD",
        "-e",
        "POSTGRES_DB=test_roles",
        "-p",
        "127.0.0.1::5432",
        "postgres:16-alpine",
        env={**os.environ, "POSTGRES_PASSWORD": password},
        stdout=PIPE,
        check=True,
    ).stdout.strip()
    try:
        for _ in range(60):
            if (
                docker(
                    "exec",
                    container,
                    "pg_isready",
                    "-h",
                    "127.0.0.1",
                    "-U",
                    "postgres",
                    stdout=PIPE,
                ).returncode
                == 0
            ):
                break
            time.sleep(0.5)
        else:
            raise TimeoutError("PostgreSQL startup")
        port = int(
            docker("port", container, "5432/tcp", check=True, stdout=PIPE)
            .stdout.strip()
            .split(":")[-1]
        )
        exercise()
    finally:
        docker("stop", "--time", "2", container, check=True, stdout=PIPE)
