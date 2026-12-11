from datetime import datetime, timezone
from pathlib import Path

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator


#путь к корневой папке проекта
PROJECT_DIR = Path(__file__).resolve().parents[1]


with DAG(
    dag_id="support_classifier_pipeline",
    description="Обучение, оценка и выпуск ML-модели",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 0},
    params={
        "model": Param(
            "candidate",
            type="string",
            enum=["baseline", "candidate"]
        ),
        "pipeline_run_id": Param(
            "airflow-001",
            type="string",
            pattern="^[a-zA-Z0-9_-]+$"
        )
    },
    tags=["mlops", "classification"]
) as dag:

    def create_task(step):
        return BashOperator(
            task_id=step,
            bash_command=(
                f'"$PROJECT_DIR/.venv/bin/python" pipeline.py {step} '
                '--model "$MODEL" '
                '--run-id "$PIPELINE_RUN_ID"'
            ),
            cwd=str(PROJECT_DIR),
            env={
                "PROJECT_DIR": str(PROJECT_DIR),
                "MODEL": "{{ params.model }}",
                "PIPELINE_RUN_ID": "{{ params.pipeline_run_id }}"
            },
            append_env=True,
            do_xcom_push=False
        )

    prepare = create_task("prepare")
    evaluate = create_task("evaluate")
    validate = create_task("validate")
    publish = create_task("publish")

    #последовательность выполнения
    prepare >> evaluate >> validate >> publish