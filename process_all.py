"""Run the complete workflow for each CIF in a directory."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

from process_one import run_process
from shared.cif_files import list_cifs

CIF_DIR = "/path/to/cifs"
RES_DIR = "/path/to/results"
MAX_WORKERS = 1


def record_result(future, cif_file, success, failure):
    try:
        future.result()
    except Exception as error:
        print(f"{cif_file}\t{error}", file=failure, flush=True)
        print(f"FAILED {os.path.basename(cif_file)}: {error}", flush=True)
        return False
    print(cif_file, file=success, flush=True)
    print(f"DONE {os.path.basename(cif_file)}", flush=True)
    return True


def main():
    materials = list_cifs(CIF_DIR)
    os.makedirs(RES_DIR, exist_ok=True)
    failed = 0
    with open(os.path.join(RES_DIR, "success.log"), "w") as success, \
            open(os.path.join(RES_DIR, "failed.log"), "w") as failure:
        with ThreadPoolExecutor(MAX_WORKERS) as pool:
            futures = {pool.submit(run_process, cif_file, RES_DIR): cif_file for cif_file in materials}
            try:
                for future in as_completed(futures):
                    if not record_result(future, futures[future], success, failure):
                        failed += 1
            except KeyboardInterrupt:
                for future in futures:
                    future.cancel()
                print("Stopped pending materials; waiting for active calculations.", flush=True)
                return 130
    print(f"Completed {len(materials) - failed}; failed {failed}")
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
