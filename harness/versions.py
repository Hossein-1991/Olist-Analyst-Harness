"""The versions of the harness that are compared in the second experiment."""
from harness.prompt import build_instructions
from harness.sandbox import Sandbox

VERSIONS = {
    "v1": {"improved": False, "thinking": False},           # "both" from the first experiment
    "v1_thinking": {"improved": False, "thinking": True},
    "v2_no_thinking": {"improved": True, "thinking": False},
    "v2": {"improved": True, "thinking": True},
}


def set_up(name, model, tables, seed=None):
    """Prepare the model and return the settings that run_exam_together needs.

    With a `seed`, the model makes small random choices. Different seeds give
    different runs, which shows how much of a result is luck.
    """
    improved = VERSIONS[name]["improved"]
    model.thinking = VERSIONS[name]["thinking"]
    model.seed = seed
    return {
        "sandbox": Sandbox(tables, checks=True, more_checks=improved),
        "instructions": build_instructions(tables, definitions=True, version=2 if improved else 1),
        "review": improved,
        "announce_end": improved,
    }
