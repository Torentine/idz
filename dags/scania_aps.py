import json
import os
from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator
from airflow.sensors.filesystem import FileSensor


def choose_branch(ti):
    drift = ti.xcom_pull(task_ids="measure_psi")
    if not drift["retrain"]:
        return "keep_production"
    return "train_candidate"


with DAG(
    dag_id="scania_aps_retraining",
    description="Daily drift check and cost-based evaluation of an APS candidate",
    start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
    schedule="0 6 * * *" if os.getenv("APS_DAILY_SCHEDULE", "true") == "true" else None,
    catchup=False,
    max_active_runs=1,
    params={"window": Param("current", enum=["stable", "current"])},
    default_args={"retries": 1, "retry_delay": timedelta(seconds=15)},
    tags=["mlops", "scania"],
) as dag:
    wait_for_window = FileSensor(
        task_id="wait_for_window",
        filepath="/workspace/runtime/data/{{ params.window }}.csv",
        mode="reschedule",
        poke_interval=15,
        timeout=1200,
    )

    def command(task_id, subcommand=None):
        return BashOperator(
            task_id=task_id,
            cwd="/workspace",
            append_env=True,
            env={"APS_WINDOW": "{{ params.window }}", "APS_RUN_KEY": "{{ run_id }}"},
            bash_command=f"/opt/aps-venv/bin/python -m maintenance.cli {subcommand or task_id}",
            output_processor=json.loads,
        )

    measure = command("measure_psi", "drift")
    branch = BranchPythonOperator(task_id="choose_path", python_callable=choose_branch)
    keep = EmptyOperator(task_id="keep_production")
    train = command("train_candidate", "train")
    stage = command("register_staging", "stage")
    replay = command("run_replay", "replay")
    analyze = command("evaluate_ab", "analyze")
    promote = command("apply_decision", "decide")

    wait_for_window >> measure >> branch >> [keep, train]
    train >> stage >> replay >> analyze >> promote
