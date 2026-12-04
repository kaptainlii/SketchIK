from pathlib import Path
import sys


def make_effect_reviewer(model='gpt-4o',settings_path=None):
    folder=Path(__file__).resolve().parent.parent/'effect-followthrough-v1'
    if str(folder)not in sys.path:sys.path.insert(0,str(folder))
    from live_review import EffectReviewer
    return EffectReviewer(model=model,settings_path=settings_path)
