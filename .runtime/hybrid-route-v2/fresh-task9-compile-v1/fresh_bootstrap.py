"""Run only on the simulation host. Import the recovery backend after EGL setup."""
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live_recovery"))


def backend_factory(*, worker, **options):
    direct=options.pop('direct_molmo',False)
    if direct:
        from direct_recovery import DirectCoordinator as Coordinator, decode
    else:
        from coordinator import Coordinator
        decode=None
    from file_choice import FileChoice

    def status(phase, **fields):
        # The file protocol supplies this waiting directory for every new request.
        path = Path(worker) / "fresh-model-status.jsonl"
        with path.open("a") as log:
            print(json.dumps(dict(phase=phase, pid=os.getpid(), time=time.time(), **fields)), file=log)

    return Coordinator(choose=FileChoice(status,decoder=decode), **options)


if __name__ == "__main__":
    from run_task import main
    main(backend_factory=backend_factory)
