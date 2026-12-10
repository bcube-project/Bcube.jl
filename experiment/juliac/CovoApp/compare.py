"""Run Julia and the JuliaC bundle in series and compare their CPU results."""

import math
import os
from pathlib import Path
import subprocess
import sys


def run_case(command, env):
    """Read the final time and all degrees of freedom from the child's stdout."""
    result = subprocess.check_output(command, env=env, text=True)
    time, *coefficients = map(float, result.split())
    if not math.isfinite(time) or not all(map(math.isfinite, coefficients)):
        raise ValueError(f"Nonfinite result from {command[0]}")
    return time, coefficients


def main():
    executable = Path(sys.argv[1]).resolve()
    arguments = sys.argv[2:]
    nodes = int(arguments[0]) if arguments else 33
    project = Path(__file__).resolve().parent
    environment = dict(os.environ, JULIA_NUM_PRECOMPILE_TASKS="1")

    julia_time, julia_values = run_case(
        ["julia", "--startup-file=no", f"--project={project}", "-m", "CovoApp", *arguments],
        environment,
    )
    bundle_depot = executable.parent.parent / "share" / "julia"
    native_time, native_values = run_case(
        [str(executable), *arguments],
        dict(environment, JULIA_DEPOT_PATH=str(bundle_depot)),
    )

    expected_count = 5 * 4 * (nodes - 1) ** 2
    if len(julia_values) != expected_count or len(native_values) != expected_count:
        raise ValueError("Unexpected number of degrees of freedom")
    max_error = max(abs(julia - native) for julia, native in zip(julia_values, native_values))
    print(f"{expected_count} degrees of freedom, final time {julia_time:.17g}")
    print(f"Absolute time difference {abs(julia_time - native_time):.17g}")
    print(f"Maximum absolute coefficient difference {max_error:.17g}")
    return int(julia_time != native_time or max_error != 0.0)


if __name__ == "__main__":
    sys.exit(main())
