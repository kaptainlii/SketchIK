"""Prevent a sealed experiment snapshot from shadowing the live solver."""
import ast
import hashlib
import json
from pathlib import Path
import coordinator
import numerics
import proposals


def test_candidate_and_actual_compilers_share_the_exact_current_nullspace_module():
    expected=Path(__file__).resolve().parent.parent/'nullspace_repair.py'
    assert Path(numerics.ns.__file__).resolve()==expected
    assert proposals.ns is coordinator.ns is numerics.ns
    assert coordinator.compile_self_motion is proposals.ns.compile_self_motion
    assert numerics.connect.__globals__['ns'] is numerics.ns
    assert coordinator.compile_actual_approach.__globals__['connect'] is numerics.connect
    assert 'selected-code' not in coordinator.compile_self_motion.__code__.co_filename


def test_extracted_numeric_functions_match_recorded_original_functions():
    here=Path(__file__).resolve().parent
    source=(here/'numerics.py').read_text()
    functions={node.name:ast.get_source_segment(source,node) for node in ast.parse(source).body
        if isinstance(node,ast.FunctionDef)}
    provenance=json.loads((here/'numerics-extraction-provenance.json').read_text())
    for item in provenance:
        assert hashlib.sha256(functions[item['function']].encode()).hexdigest()==item['extracted_function_sha256']
