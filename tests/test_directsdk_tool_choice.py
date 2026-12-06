"""tool_choice, parallel_tool_calls, strict tools and json_object mode: the request each one sends."""
import json

import pytest

import directsdk

TOOLS = [{'type': 'function', 'function': {'name': name, 'parameters': {'type': 'object', 'properties': {}}}}
         for name in ('get_weather', 'get_time')]


def body(**kwargs):
    kwargs.setdefault('model', 'claude-haiku-4-5-20251001')
    return json.loads(directsdk.request_body({'messages': [], **kwargs})[0])


@pytest.mark.parametrize('choice, native', [
    ('none', {'type': 'none'}),
    ('required', {'type': 'any'}),
    ({'type': 'function', 'function': {'name': 'get_time'}}, {'type': 'tool', 'name': 'mcp__hermes__get_time'}),
])
def test_tool_choice_maps_to_native(choice, native):
    sent = body(tools=TOOLS, tool_choice=choice)
    assert sent['tool_choice'] == native
    # Forcing a tool is refused with thinking on, so it goes off; `none` leaves thinking alone.
    assert ('thinking' in sent) == (native['type'] != 'none')


def test_auto_sends_no_tool_choice_and_serial_calls_ride_on_auto():
    assert 'tool_choice' not in body(tools=TOOLS, tool_choice='auto')
    assert body(tools=TOOLS, parallel_tool_calls=False)['tool_choice'] == {'type': 'auto', 'disable_parallel_tool_use': True}
    assert body(tools=TOOLS, tool_choice='required', parallel_tool_calls=False)['tool_choice'] == {
        'type': 'any', 'disable_parallel_tool_use': True}


def test_no_tools_sends_no_tool_choice_but_required_needs_tools():
    assert 'tool_choice' not in body(tool_choice='none', parallel_tool_calls=False)
    with pytest.raises(directsdk.RequestRejected):
        body(tool_choice='required')


def test_always_thinking_route_cannot_force_a_tool():
    with pytest.raises(directsdk.RequestRejected, match='always thinks'):
        body(model='claude-sonnet-5-5', tools=TOOLS, tool_choice='required')
    assert body(model='claude-sonnet-5-5', tools=TOOLS, tool_choice='none')['tool_choice'] == {'type': 'none'}


def test_strict_tools_pass_through():
    strict = [{'type': 'function', 'function': {**TOOLS[0]['function'], 'strict': True}}, TOOLS[1]]
    assert [t.get('strict') for t in body(tools=strict)['tools']] == [True, None]


def test_json_object_adds_one_closing_instruction():
    note = {'type': 'text', 'text': directsdk.JSON_OBJECT_INSTRUCTION}
    fmt = {'type': 'json_object'}
    assert 'output_config' not in body(response_format=fmt)
    msgs = [{'role': 'user', 'content': 'hi'}]
    assert directsdk.json_object_messages({'messages': msgs, 'response_format': fmt})[-1]['content'] == [
        {'type': 'text', 'text': 'hi'}, note]
    assert msgs == [{'role': 'user', 'content': 'hi'}]  # the caller's list is not mutated
    after_tool = [{'role': 'tool', 'tool_call_id': 'a', 'content': 'x'}]
    assert directsdk.json_object_messages({'messages': after_tool, 'extra_body': {'response_format': fmt}})[-1] == {
        'role': 'user', 'content': [note]}
    assert directsdk.json_object_messages({'messages': msgs}) is msgs
