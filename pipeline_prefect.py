"""Orchestration du pipeline ML (churn client) avec Prefect."""

import argparse
import shutil
import subprocess
import sys

from prefect import flow, task

import model_pipeline as mp

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"
FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "deploiement_prefect.py",
    "test_model_pipeline.py",
]


def run_module(*args):
    """Lance un outil Python ; la task échoue si la commande échoue."""
    subprocess.run([sys.executable, "-m", *args], check=True)


@task(log_prints=True)
def get_project():
    """Met à jour le projet si un dépôt Git distant est configuré."""
    git = shutil.which("git")
    upstream = ["rev-parse", "--abbrev-ref", "@{u}"]
    if git is None or subprocess.run([git, *upstream]).returncode != 0:
        print("Aucun dépôt distant configuré : étape ignorée.")
        return
    subprocess.run([git, "pull", "--ff-only"], check=True)


@task
def install_dependencies():
    run_module("pip", "install", "-r", "requirements.txt")


@task
def format_code():
    run_module("black", *FILES)


@task
def check_quality():
    run_module("flake8", "--max-line-length=88", *FILES)


@task
def check_security():
    run_module("bandit", "-ll", *FILES)


@task
def run_tests():
    run_module("pytest", "test_model_pipeline.py", "-v")


@task(log_prints=True)
def prepare_data():
    return mp.prepare_data(DATA_PATH)


@task(log_prints=True)
def train_model(x_train, y_train):
    return mp.train_model(x_train, y_train)


@task(log_prints=True)
def save_model(model):
    mp.save_model(model, MODEL_PATH)


@task(log_prints=True)
def load_model():
    return mp.load_model(MODEL_PATH)


@task(log_prints=True)
def evaluate_model(model, x_test, y_test):
    return mp.evaluate_model(model, x_test, y_test)


@task(log_prints=True)
def predict(model, x_test):
    predictions = model.predict(x_test.head(5))
    print(f"Prédictions sur 5 clients : {predictions.tolist()}")


@task(log_prints=True)
def start_api():
    """Lance l'API FastAPI (bloquant : Ctrl+C pour arrêter)."""
    print("API disponible sur http://127.0.0.1:8000/docs")
    run_module("uvicorn", "app:app", "--port", "8000")


@flow(name="code")
def code_flow():
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train")
def train_flow():
    x_train, _, y_train, _ = prepare_data()
    model = train_model(x_train, y_train)
    save_model(model)


@flow(name="evaluate")
def evaluate_flow():
    _, x_test, _, y_test = prepare_data()
    model = load_model()
    evaluate_model(model, x_test, y_test)
    predict(model, x_test)


@flow(name="install")
def install_flow():
    get_project()
    install_dependencies()


@flow(name="api")
def api_flow():
    start_api()


@flow(name="all")
def all_flow():
    get_project()
    install_dependencies()
    code_flow()
    train_flow()
    evaluate_flow()


if __name__ == "__main__":
    flows = {
        "all": all_flow,
        "code": code_flow,
        "train": train_flow,
        "entrainement": train_flow,
        "evaluate": evaluate_flow,
        "install": install_flow,
        "api": api_flow,
    }
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument("--flow", choices=flows, default="all")
    flows[parser.parse_args().flow]()
