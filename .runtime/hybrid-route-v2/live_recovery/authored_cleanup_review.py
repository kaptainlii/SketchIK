"""Semantic veto for a separately authorized failure-cleanup branch.

This model does not grant permission, accept the failed target, decide physical
safety, alter a pose, or evaluate task completion. The program and original A
submission must already have supplied the complete branch authorization.
"""
from copy import deepcopy
import json

INSTRUCTIONS = '''Classify the authored purpose of the ENTIRE remaining action sequence. This is a text classification task, not a physical safety or task-success judgment. The original planner separately authorized this exact cleanup branch even when the preceding target/effect remains unachieved. That authorization is checked by the program, not supplied by you.
Select R0 only when EVERY remaining action is solely hand/arm withdrawal, clearance or moving away for observation. Defer if any remaining action continues insertion, pushing, grasping, releasing, placement, object transport or another task interaction, or if the authored purpose is unclear. Do not infer that the failed target was reached or that its intended effect happened. Do not invent release, detachment or support events; no event or pose may be added or changed. An R0 classification is only a semantic veto check. The failed parent remains failed and actual motion results go back to the original planner.
Return only {"decision":"select","candidate_id":"R0","reason":"short reason about the entire authored suffix"} or {"decision":"defer","reason":"short reason about the authored suffix"}.
'''


def request(authorization, context):
    if authorization.get('decision') != 'authorized':
        raise ValueError('A verified original cleanup authorization is required before B')
    a = authorization['authorization']
    data = dict(
        scope='Authored purpose only; no physical state or outcome is certified.',
        original_failure_cleanup=deepcopy(a['raw_failure_cleanup']),
        preceding_unfinished_action=deepcopy(context['unfinished_parent_step']),
        entire_original_suffix=deepcopy(a['original_suffix_actions']),
        original_parent_goal_reached=False,
        failed_effect_status='unresolved; original planner assesses real feedback')
    return dict(prompt=INSTRUCTIONS+json.dumps(data,ensure_ascii=False,
        separators=(',', ':'),allow_nan=False),images=[],max_new_tokens=128,
        max_input_tokens=11000,seed=139,reply_contract='authored_cleanup_purpose_v1')


def selected(choice):
    metadata={'input_tokens','generation_s','generation_attempted','request_sha256',
              'worker_job','bridge_job_id'}
    if not isinstance(choice,dict) or choice.get('decision') not in ('select','defer'):
        raise ValueError('Expected purpose selection or defer')
    required={'decision','candidate_id','reason'} if choice['decision']=='select' else {'decision','reason'}
    if set(choice)-metadata != required or not isinstance(choice.get('reason'),str) or not choice['reason'].strip():
        raise ValueError('Unexpected purpose reply fields')
    if choice['decision']=='select' and choice['candidate_id']!='R0':
        raise ValueError('Only the complete preauthorized R0 suffix may be selected')
    return choice['decision']=='select'
