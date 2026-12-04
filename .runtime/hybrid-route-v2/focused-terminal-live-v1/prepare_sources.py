"""Immutable source-only focused C0 bundle. No run data or credentials."""
from pathlib import Path
import importlib.util,io,json,hashlib,tarfile,argparse
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=HERE.parents[2]
def source_files():
 spec=importlib.util.spec_from_file_location('old_bounded_source_packager',BASE/'bounded-measurement-integration-v2/prepare_sources.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 return sorted(set([*m.source_files(),BASE/'live_recovery/focused_terminal.py',BASE/'live_recovery/run_focused_task.py',HERE/'fresh_bootstrap.py',HERE/'file_choice.py',HERE/'run_remote_focused.sh',HERE/'prepare_sources.py']))
def main():
 p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);a=p.parse_args();files={str(x.relative_to(ROOT)):x.read_bytes()for x in source_files()};checks={k:hashlib.sha256(v).hexdigest()for k,v in files.items()};manifest=json.dumps(checks,sort_keys=True,indent=2).encode()
 with tarfile.open(a.bundle,'x:gz')as t:
  for k,v in{**files,'fresh-source-sha256.json':manifest}.items():
   i=tarfile.TarInfo(k);i.mode=0o600;i.size=len(v);t.addfile(i,io.BytesIO(v))
 proof={'source_files':len(files),'archive_sha256':hashlib.sha256(a.bundle.read_bytes()).hexdigest(),'manifest_sha256':hashlib.sha256(manifest).hexdigest(),'focused_flag_default':False,'bounded_flag_explicit':True,'C0_only':True,'no_numeric_candidate_pool':True};a.bundle.with_suffix('.proof.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof))
if __name__=='__main__':main()
