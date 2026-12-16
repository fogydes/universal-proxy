import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import codex_engine as xe


def message(role, text):
    return {"type": "message", "role": role, "content": text}


def call(call_id):
    return {"type": "function_call", "name": "Read", "call_id": call_id, "arguments": "{}"}


def output(call_id, text):
    return {"type": "function_call_output", "call_id": call_id, "output": text}


def test_tool_results_are_not_assistant_turns():
    assert xe.is_assistant_turn(call("one"))
    assert not xe.is_assistant_turn(output("one", "result"))
    assert not xe.is_assistant_turn({"type": "custom_tool_call_output", "call_id": "one", "output": "result"})
    items = [message("user", "read"), call("one"), output("one", "result")]
    assert xe.compact_conversation_turns(items, 1, 1) == (items, False, 1, 1)


def test_compaction_retains_historical_tool_results_in_recap():
    items = [message("user", "old request"), call("old"), output("old", "file contains 42"),
             message("user", "new request"), message("assistant", "latest response")]
    compacted, changed, before, after = xe.compact_conversation_turns(items, 1, 1)
    assert changed and (before, after) == (2, 1)
    recap = "\n".join(xe.extract_text_from_content(item.get("content")) for item in compacted)
    assert "file contains 42" in recap
    assert compacted[-2:] == items[-2:]


def test_parallel_tool_calls_remain_paired_across_cutoff():
    items = [message("user", "old request"), message("assistant", "old response"),
             message("user", "read both files"), call("a"), call("b"),
             output("a", "A"), output("b", "B"), message("assistant", "latest response")]
    original = copy.deepcopy(items)
    compacted, changed, before, after = xe.compact_conversation_turns(items, 2, 2)
    assert changed and before == 4 and after == 3
    assert compacted[-6:] == items[-6:]
    assert items == original


def test_interleaved_tool_dependencies_remain_paired():
    items = [message("user", "request"), call("a"), call("b"), output("a", "A"),
             call("c"), output("b", "B"), output("c", "C"), message("assistant", "done")]
    compacted, _, _, _ = xe.compact_conversation_turns(items, 2, 1)
    assert compacted[-2:] == [items[0], items[-1]]
    compacted, _, _, _ = xe.compact_conversation_turns(items, 2, 2)
    assert compacted[-len(items):] == items


def test_latest_user_prompt_is_preserved_verbatim():
    prompt = {"type": "message", "role": "user", "content": [
        {"type": "input_text", "text": "inspect this image"},
        {"type": "input_image", "image_url": "data:image/png;base64,test"},
    ]}
    items = [message("user", "old"), message("assistant", "previous"), prompt,
             call("old"), output("old", "result"), message("assistant", "latest")]
    compacted, _, _, _ = xe.compact_conversation_turns(items, 1, 1)
    assert compacted[-2:] == [prompt, items[-1]]
