"""Build a fresh source-only integration bundle; never mutate the old trial.

Uses the existing fresh bootstrap/FileChoice packaging and explicitly includes
both opt-in bounded modules. The opt-in flag is consumed only by run_task.
No simulator/model import, process launch, credentials or run evidence.
"""
from pathlib import Path
import argparse
import importlib.util
import hashlib
import io
import json
import tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=HERE.parent


def source_files():
    spec=importlib.util.spec_from_file_location('source_only_original_fresh_packager',BASE/'fresh-task9-compile-v1/prepare_sources.py')
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    return sorted(set([*original.source_files(),
        BASE/'live_recovery/bounded_measurement.py',BASE/'live_recovery/hold_command.py',
        HERE/'prepare_sources.py',HERE/'run_remote_bounded.sh']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path)
    args=parser.parse_args()
    files={str(p.relative_to(ROOT)):p.read_bytes() for p in source_files()}
    hashes={name:hashlib.sha256(data).hexdigest() for name,data in files.items()}
    manifest=json.dumps(hashes,sort_keys=True,indent=2).encode()
    if args.bundle:
        with tarfile.open(args.bundle,'x:gz') as archive:
            for name,data in {**files,'fresh-source-sha256.json':manifest}.items():
                info=tarfile.TarInfo(name);info.mode=0o600;info.size=len(data);archive.addfile(info,io.BytesIO(data))
    print(json.dumps({'files':len(files),'manifest_sha256':hashlib.sha256(manifest).hexdigest(),
                      'bounded_modules_packaged':True,'bounded_flag_default':False,'bundle':str(args.bundle) if args.bundle else None}))


if __name__=='__main__':main()
