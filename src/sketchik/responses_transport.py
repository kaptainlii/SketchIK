"""Translate the existing Agent dialogue to and from native Responses items."""


def responses_payload(messages, tools, model, reasoning, max_tokens):
    inputs = []
    for message in messages:
        role, content = message['role'], message.get('content')
        if role == 'tool':
            if not isinstance(content, str):
                raise ValueError('Tool feedback must be text')
            inputs.append({'type': 'function_call_output', 'call_id': message['tool_call_id'],
                           'output': content})
            continue
        if role not in ('system', 'developer', 'user', 'assistant'):
            raise ValueError('Unsupported message role')
        parts = []
        text_type = 'output_text' if role == 'assistant' else 'input_text'
        if isinstance(content, str):
            if content:
                parts.append({'type': text_type, 'text': content})
        elif isinstance(content, list):
            for part in content:
                if part['type'] == 'text':
                    parts.append({'type': text_type, 'text': part['text']})
                elif part['type'] == 'image_url' and role == 'user':
                    image = part['image_url']
                    parts.append({'type': 'input_image', 'image_url': image['url'],
                                  'detail': image.get('detail', 'auto')})
                else:
                    raise ValueError('Unsupported message part')
        elif content is not None:
            raise ValueError('Unsupported message content')
        if role == 'assistant':
            inputs.extend(message.get('responses_reasoning_items', []))
            for part in parts:
                part['annotations'] = []
        if parts:
            inputs.append({'type': 'message', 'role': role, 'content': parts})
        for call in message.get('tool_calls') or []:
            if role != 'assistant' or call['type'] != 'function':
                raise ValueError('Unsupported tool call')
            inputs.append({'type': 'function_call', 'call_id': call['id'],
                           'name': call['function']['name'],
                           'arguments': call['function']['arguments']})
    payload = {'model': model, 'input': inputs, 'store': False}
    if tools:
        payload.update(tools=[{'type': 'function', **tool['function'], 'strict': False} for tool in tools],
                       tool_choice='auto', parallel_tool_calls=False)
    if reasoning:
        payload.update(reasoning={'effort': reasoning}, include=['reasoning.encrypted_content'])
    if max_tokens is not None:
        payload['max_output_tokens'] = max_tokens
    return payload


def responses_reply(reply):
    if not isinstance(reply, dict):
        raise ValueError('Invalid Responses object')
    status = reply.get('status')
    output = reply.get('output')
    if status == 'incomplete':
        details = reply.get('incomplete_details')
        reason = details.get('reason') if isinstance(details, dict) else None
        if reason not in ('max_output_tokens', 'content_filter'):
            raise ValueError('Incomplete Responses reply; tools not executed')
        finish = 'length' if reason == 'max_output_tokens' else 'content_filter'
    elif status == 'completed' and isinstance(output, list):
        finish = 'stop'
    else:
        raise ValueError('Responses reply did not complete; tools not executed')
    message = {'role': 'assistant', 'content': None}
    calls, text, reasoning_items = [], [], []
    for item in (output if status == 'completed' else []):
        if not isinstance(item, dict):
            raise ValueError('Invalid Responses output item')
        kind = item.get('type')
        if kind == 'function_call':
            if (item.get('status') not in (None, 'completed')
                    or not all(isinstance(item.get(k), str) and item[k] for k in ('call_id', 'name'))
                    or not isinstance(item.get('arguments'), str)):
                raise ValueError('Incomplete Responses function call; tools not executed')
            calls.append({'id': item['call_id'], 'type': 'function', 'function': {
                'name': item['name'], 'arguments': item['arguments']}})
        elif kind == 'message' and item.get('role') == 'assistant':
            if item.get('status') not in (None, 'completed') or not isinstance(item.get('content'), list):
                raise ValueError('Incomplete Responses assistant message; tools not executed')
            for part in item['content']:
                if isinstance(part, dict) and part.get('type') == 'refusal':
                    finish = 'content_filter'
                elif isinstance(part, dict) and part.get('type') == 'output_text' and isinstance(part.get('text'), str):
                    text.append(part['text'])
                else:
                    raise ValueError('Invalid Responses message part; tools not executed')
        elif kind == 'reasoning':
            if isinstance(item.get('encrypted_content'), str) and item.get('encrypted_content'):
                reasoning_items.append(item)
        else:
            raise ValueError('Unexpected Responses output type; tools not executed')
    if text:
        message['content'] = '\n'.join(text)
    if reasoning_items:
        message['responses_reasoning_items'] = reasoning_items
    if calls and finish == 'stop':
        message['tool_calls'] = calls
        finish = 'tool_calls'
    usage = reply.get('usage')
    if isinstance(usage, dict):
        usage = {**usage, 'prompt_tokens': usage.get('input_tokens'),
                 'completion_tokens': usage.get('output_tokens')}
    return {'choices': [{'message': message, 'finish_reason': finish}], 'usage': usage}
