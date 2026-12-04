#!/usr/bin/env bash
# Explicit opt-in bounded launcher; creates a NEW trial only.
# MODE SIM_PY GPU_UUID GPU_RUNTIME REMOTE_TRIAL_CONFIG PRIVATE_RUN_DIR [PROFILE SHA256]
set -euo pipefail
umask 077
[[ $# = 6 || $# = 8 ]] || exit 64
mode=$1; shift
[[ "$mode" = api || "$mode" = sol-bridge ]] || exit 64
sim_py=$1
gpu_uuid=$2
gpu_runtime=$3
a_config=$4
private_dir=$5
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)
[[ -x "$sim_py" && -r "$a_config" && -d "$private_dir" && ! -e "$private_dir/trial" ]]
[[ -s "$repo/.runtime/libero_pro/config.yaml" ]]
export PATH="$gpu_runtime/usr/bin:$PATH"
export LD_LIBRARY_PATH="$gpu_runtime/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_FILENAMES="$gpu_runtime/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
unset SKETCHIK_API_KEY SKETCHIK_BASE_URL SKETCHIK_MODEL SKETCHIK_REASONING SKETCHIK_API_FORMAT
export no_proxy="127.0.0.1,localhost" NO_PROXY="127.0.0.1,localhost"
export PYTHONPATH="$repo/src"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[[ -r "$__EGL_VENDOR_LIBRARY_FILENAMES" ]]
# Verify the exact source and intended transport before simulator imports.
"$sim_py" - "$repo" "$a_config" "$mode" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])
for name,expected in json.loads((root/'fresh-source-sha256.json').read_text()).items():
    if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
        raise SystemExit('Staged source mismatch: '+name)
values={}
allowed={'SKETCHIK_API_KEY','SKETCHIK_BASE_URL','SKETCHIK_MODEL','SKETCHIK_REASONING','SKETCHIK_API_FORMAT'}
for raw in Path(sys.argv[2]).read_text().splitlines():
    line=raw.strip()
    if not line or line.startswith('#'):continue
    if line.startswith('export '):line=line[7:]
    key,sep,value=line.partition('=')
    if not sep or key not in allowed:raise SystemExit('Unexpected config setting')
    value=value.strip()
    if len(value)>=2 and value[0]==value[-1] and value[0] in "\"'":value=value[1:-1]
    values[key]=value
if sys.argv[3]=='api':
    if values.get('SKETCHIK_API_FORMAT')!='responses':
        raise SystemExit('API mode requires explicit Responses format')
    if not all(values.get(k) for k in ('SKETCHIK_BASE_URL','SKETCHIK_MODEL','SKETCHIK_API_KEY')):
        raise SystemExit('API settings incomplete')
else:
    if (values.get('SKETCHIK_API_FORMAT','chat_completions')!='chat_completions'
        or values.get('SKETCHIK_MODEL')!='gpt-6.1-sol'
        or values.get('SKETCHIK_REASONING')!='low'
        or not values.get('SKETCHIK_BASE_URL','').startswith('http://127.0.0.1:')):
        raise SystemExit('Bridge mode requires explicit loopback Sol6.1 low')
PY
profile=()
if [[ $# = 7 ]]; then profile=(--depth-profile "$6" --depth-profile-sha256 "$7"); fi
transport=()
if [[ "$mode" = sol-bridge ]]; then transport=(--api-stream); fi
exec "$sim_py" "$repo/.runtime/hybrid-route-v2/fresh-task9-compile-v1/fresh_bootstrap.py" --bounded-measurement --worker "$private_dir" --audit-budget-s 40 --direct-molmo --direct-compile-recovery "${profile[@]}" -- \
  --suite libero_10 --task 9 --seed 0 --init-state 0 --gpu-uuid "$gpu_uuid" \
  --observation-size 512 --adaptive-table-scan --async-planning --completion-diagnostic \
  --max-episode-steps 9000 --max-turns 30 --max-tool-calls 100 --max-subtasks 20 --max-route-points 6 \
  --image-jpeg-quality 95 --reference-exact-images --a-image-window --a-context-window "${transport[@]}" \
  --api-max-tokens 65536 --api-budget-field max_completion_tokens --api-timeout-s 1800 \
  --env-file "$a_config" --output "$private_dir/trial"
