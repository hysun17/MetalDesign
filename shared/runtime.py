"""Shared configuration and subprocess handling from the original workflow."""

import os
import signal
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES = os.path.join(ROOT, "templates")


def load_yaml(path):
    import yaml
    with open(path) as handle:
        return yaml.safe_load(handle)


def write_yaml(path, values):
    import yaml
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as handle:
        yaml.safe_dump(values, handle, sort_keys=False)
    return path


def run_calculation(argv, cwd, log, timeout=None, extra_env=None):
    env = os.environ.copy()
    env.update(extra_env or {})
    argv = [str(item) for item in argv]
    print("EXEC:", " ".join(argv), flush=True)
    os.makedirs(os.path.dirname(log) or ".", exist_ok=True)
    with open(log, "w") as handle:
        process = subprocess.Popen(argv, cwd=cwd, stdout=handle,
                                   stderr=subprocess.STDOUT, env=env,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
    if code:
        raise subprocess.CalledProcessError(code, argv)


def require_file(path):
    path = os.fspath(path)
    if not os.path.isfile(path) or not os.path.getsize(path):
        raise FileNotFoundError(f"Missing or empty output: {path}")
    return path
