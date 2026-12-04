"""Fresh isolated file-bridge launcher. Does not start a model implicitly."""
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'live_recovery'))


def backend_factory(*, worker, focused_terminal_recovery=False, **options):
    if not focused_terminal_recovery:
        raise ValueError('This fresh namespace requires explicit --focused-terminal-recovery')
    options.pop('direct_molmo', None)
    from focused_terminal import FocusedTerminalCoordinator
    from file_choice import FileChoice

    def status(phase, **fields):
        path = Path(worker)/'fresh-model-status.jsonl'
        with path.open('a') as log:
            print(json.dumps(dict(phase=phase, pid=os.getpid(), time=time.time(), **fields)), file=log)

    return FocusedTerminalCoordinator(choose=FileChoice(status, decoder=None), **options)


if __name__=='__main__':
    from run_focused_task import main
    main(backend_factory=backend_factory)
