"""Explicit experiment, using native task_trial and unchanged task-A prompt."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT/'src'),str(HERE),str(HERE.parent/'live_recovery'),str(HERE.parent)]

def backend_factory(**options):
    from fast_semantic import FastSemanticCoordinator
    return FastSemanticCoordinator(**options)

if __name__=='__main__':
    from run_task import main
    main(backend_factory=backend_factory)
