"""Déploiement et planification des flows Prefect."""

from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import all_flow, evaluate_flow, train_flow

if __name__ == "__main__":
    serve(
        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedule=Cron("0 2 * * *", timezone="Europe/Paris"),
        ),
        train_flow.to_deployment(name="ml-pipeline-train"),
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate"),
    )
