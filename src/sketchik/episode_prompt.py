"""Render the same instructions for the system message and the public copy."""


def task_instructions(root, *, local_transit_detours=False):
    text = (root/'prompts/task_single.md').read_text()
    start = '<!-- local-detours -->\n'
    end = '<!-- /local-detours -->\n'
    while start in text:
        before, remainder = text.split(start, 1)
        available, after = remainder.split(end, 1)
        text = before + (available if local_transit_detours else '') + after
    return text
