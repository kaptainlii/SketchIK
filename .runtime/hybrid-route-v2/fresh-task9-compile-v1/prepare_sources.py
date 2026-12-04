"""Build an immutable source-only Task9 bundle; never include prior run evidence."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[2]


def source_files():
    return sorted([
        ROOT / 'README.md', ROOT / 'single_a_instructions_review.md',
        *ROOT.glob('src/sketchik/*.py'), *ROOT.glob('prompts/*.md'),
        *(BASE / name for name in ('nullspace_repair.py', 't2_choice_candidates.py', 't2_choice_candidates_v2.py')),
        *(BASE / 'live_recovery' / (name + '.py') for name in (
            'coordinator', 'cpu_math', 'fast_evidence', 'conservative_evidence', 'failure_packet',
            'local_choice', 'native_provider', 'numerics', 'proposals', 'run_task', 'child_stage',
            'goal_pose', 'terminal_child', 'temporal_evidence', 'direct_recovery', 'direct_child', 'compile_failure', 'compile_recovery')),
        *(HERE / name for name in ('fresh_bootstrap.py', 'file_choice.py', 'run_remote.sh',
            'run_api.sh', 'run_sol_bridge.sh', 'prepare_sources.py')),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path)
    args = parser.parse_args()
    files = {str(path.relative_to(ROOT)): path.read_bytes() for path in source_files()}
    checks = {name: sha256(data).hexdigest() for name,data in files.items()}
    manifest = json.dumps(checks, sort_keys=True, indent=2).encode()
    if args.bundle:
        with tarfile.open(args.bundle, 'x:gz') as tar:
            for name,data in {**files, 'fresh-source-sha256.json': manifest}.items():
                info = tarfile.TarInfo(name)
                info.mode = 0o600
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    print(json.dumps(dict(files=len(files), manifest_sha256=sha256(manifest).hexdigest(),
        bundle=str(args.bundle) if args.bundle else None)))


if __name__ == '__main__':
    main()
