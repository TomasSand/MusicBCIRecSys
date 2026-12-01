import yaml
from datetime import timedelta
from enum import Enum
from typing import List


def list_enum(enum: Enum) -> List[str]:
    """
    Returns a list of the values of the Enum class.

    Args:
        enum (Enum): The Enum class.

    Returns:
        List[str]: A list of the values of the Enum class.
    """
    return list(map(lambda c: c.value, enum))


def convert_delta(dlt: timedelta) -> str:
    """
    Convert a timedelta object to a string in the format 'minutes:seconds'.

    Args:
        dlt (timedelta): The timedelta object.

    Returns:
        str: The string representation of the timedelta object in the format 'minutes:seconds'.
    """
    minutes, seconds = divmod(int(dlt.total_seconds()), 60)
    return f"{minutes}:{seconds:02}"


def get_custom_model_path(config_file, model_name):
    with open(config_file, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg.get('custom_models', {}).get(model_name)
