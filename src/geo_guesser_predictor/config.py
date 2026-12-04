from pathlib import Path

import yaml

CONFIG_DIR = Path("configs")


def load_config(experiment_path):
    """Combine train.yaml, an experiment file and the group files it picks into one dict."""
    config = read_yaml(CONFIG_DIR / "train.yaml")
    experiment = read_yaml(experiment_path)
    choices = experiment.pop("defaults", {})

    for key in experiment:
        if key not in config:
            raise ValueError(f"unknown key {key} in {experiment_path}")
    for group in choices:
        if group not in config["defaults"]:
            raise ValueError(f"unknown group {group} in {experiment_path}")

    config.update(experiment)
    config["defaults"].update(choices)
    for group, option in config["defaults"].items():
        config[group] = read_yaml(CONFIG_DIR / group / f"{option}.yaml")
    return config


def read_yaml(path):
    """Read a YAML file into a dict."""
    return yaml.safe_load(Path(path).read_text())
