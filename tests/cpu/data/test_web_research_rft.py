import json

import pytest

from competition.build_rft import build_balanced_mix, canonical_trajectory_key, select_rollouts, union_sft_sets


def _assistant_tool_msg(calls):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": f"call-{i}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for i, (name, args) in enumerate(calls)
        ],
    }


def episode(index, reward, *, absent=False, unsupported=0, samples=0, messages=None):
    return {
        "index": index,
        "sample_index": samples,
        "reward": reward,
        "success": True,
        "messages": messages or [{"role": "user", "content": str(index)}, {"role": "assistant", "content": "answer"}],
        "info": {
            "completed": True,
            "research": {
                "correct": True,
                "supported": True,
                "abstained": absent,
                "fabricated_citations": 0,
                "unread_citations": 0,
                "unsupported_citations": unsupported,
            },
        },
    }


def test_keeps_best_grounded_rollout_per_train_item_and_caps_abstentions():
    train = [{"question": str(i), "answer": "not stated" if i < 2 else "answer"} for i in range(5)]
    episodes = [
        episode(0, 0.9, absent=True),
        episode(1, 1.0, absent=True, unsupported=1),
        episode(2, 1.0, unsupported=1),
        episode(2, 0.8, samples=1),
        episode(2, 0.8, samples=2),
        episode(3, 1.0, absent=True),
        episode(4, 0.9),
    ]
    kept = select_rollouts(train, episodes, absent_items=2, train_items=5)
    assert [(row["index"], row["sample_index"]) for row in kept] == [(1, 0), (2, 1), (4, 0)]


def test_prefer_diverse_tools_picks_more_distinct_tool_calls_over_higher_reward():
    train = [{"question": "q0", "answer": "answer"}]
    two_calls = [
        {"role": "user", "content": "q0"},
        _assistant_tool_msg([("web_search", {"query": "a"}), ("read_page", {"url": "u1"})]),
        {"role": "assistant", "content": "answer"},
    ]
    duplicate_calls = [
        {"role": "user", "content": "q0"},
        _assistant_tool_msg([("web_search", {"query": "a"}), ("web_search", {"query": "a"})]),
        _assistant_tool_msg([("read_page", {"url": "u1"})]),
        {"role": "assistant", "content": "answer"},
    ]
    four_distinct = [
        {"role": "user", "content": "q0"},
        _assistant_tool_msg([("web_search", {"query": "a"}), ("read_page", {"url": "u1"})]),
        _assistant_tool_msg([("web_search", {"query": "b"}), ("read_page", {"url": "u2"})]),
        {"role": "assistant", "content": "answer"},
    ]
    episodes = [
        episode(0, 0.96, samples=0, messages=two_calls),
        episode(0, 0.94, samples=1, messages=duplicate_calls),
        episode(0, 0.92, samples=2, messages=four_distinct),
    ]
    kept = select_rollouts(train, episodes, absent_items=0, train_items=1, prefer_diverse_tools=True)
    assert [(row["index"], row["sample_index"]) for row in kept] == [(0, 2)]


def test_union_sft_sets_dedupes_prompt_and_trajectory_ignoring_tool_call_ids(tmp_path):
    base_dir = tmp_path / "stage2"
    extra_dir = tmp_path / "round2"
    out_dir = tmp_path / "union"
    base_dir.mkdir()
    extra_dir.mkdir()

    def sft_row(question, query, call_id):
        return {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": question},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "web_search", "arguments": json.dumps({"query": query})},
                        }
                    ],
                },
                {"role": "tool", "name": "web_search", "content": "hit", "tool_call_id": call_id},
                {"role": "assistant", "content": "Answer: x"},
            ],
            "tools": [],
        }

    row0 = {"question": "q0", "answer": "x", "subfamily": "direct"}
    row1 = {"question": "q1", "answer": "not stated", "subfamily": "absent"}
    (base_dir / "train.jsonl").write_text(json.dumps(row0) + "\n")
    (base_dir / "sft.jsonl").write_text(json.dumps(sft_row("q0", "alpha", "id-1")) + "\n")
    (extra_dir / "train.jsonl").write_text(json.dumps(row0) + "\n" + json.dumps(row0) + "\n" + json.dumps(row1) + "\n")
    (extra_dir / "sft.jsonl").write_text(
        "\n".join(
            [
                json.dumps(sft_row("q0", "alpha", "id-999")),
                json.dumps(sft_row("q0", "beta", "id-2")),
                json.dumps(sft_row("q1", "gamma", "id-3")),
            ]
        )
        + "\n"
    )

    assert canonical_trajectory_key(sft_row("q0", "alpha", "id-1")) == canonical_trajectory_key(
        sft_row("q0", "alpha", "id-999")
    )
    summary = union_sft_sets(base_dir, extra_dir, out_dir)
    assert summary["rows"] == 3
    assert summary["duplicates_dropped"] == 1
    assert summary["abstentions"] == 1


def test_union_sft_sets_caps_abstentions_and_balanced_mix_keeps_proportions(tmp_path):
    base_dir = tmp_path / "base"
    extra_dir = tmp_path / "extra"
    union_dir = tmp_path / "union"
    mix_dir = tmp_path / "mix"
    base_dir.mkdir()
    extra_dir.mkdir()

    def make_sft(question, calls):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": question}]
        for idx, (name, args) in enumerate(calls):
            cid = f"id-{idx}"
            msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
                }
            )
            msgs.append({"role": "tool", "name": name, "content": "ok", "tool_call_id": cid})
        msgs.append({"role": "assistant", "content": "Answer: x"})
        return {"messages": msgs, "tools": []}

    two_calls = [("web_search", {"query": "q"}), ("read_page", {"url": "u"})]
    four_calls = two_calls + [("web_search", {"query": "q2"}), ("read_page", {"url": "u2"})]
    three_calls = two_calls + [("web_search", {"query": "q2"})]

    b_trn = [{"question": f"d{i}", "answer": "a", "subfamily": "direct"} for i in range(4)] + [
        {"question": f"a{i}", "answer": "not stated", "subfamily": "absent"} for i in range(4)
    ]
    b_sft = [make_sft(r["question"], two_calls) for r in b_trn]
    (base_dir / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in b_trn))
    (base_dir / "sft.jsonl").write_text("".join(json.dumps(r) + "\n" for r in b_sft))
    (extra_dir / "train.jsonl").write_text("")
    (extra_dir / "sft.jsonl").write_text("")

    capped = union_sft_sets(base_dir, extra_dir, union_dir, absent_items=1, train_items=4)
    assert capped["rows"] == 5
    assert capped["abstentions"] == 1

    hard_train = b_trn + [
        {"question": f"m{i}", "answer": "a", "subfamily": "multi_hop"} for i in range(3)
    ] + [{"question": "sa0", "answer": "not stated", "subfamily": "absent"}]
    hard_train_path = tmp_path / "hard_train.jsonl"
    hard_train_path.write_text("".join(json.dumps(r) + "\n" for r in hard_train))
    constructed_path = tmp_path / "constructed.jsonl"
    constructed_rows = [make_sft(f"m{i}", four_calls) for i in range(3)] + [make_sft("sa0", three_calls)]
    constructed_path.write_text("".join(json.dumps(r) + "\n" for r in constructed_rows))

    mix_summary = build_balanced_mix(
        base_dir,
        constructed_path,
        hard_train_path,
        mix_dir,
        absent_items=1,
        train_items=4,
        max_non_direct_two_call=0,
    )
    assert mix_summary["answerable_rows"] == 7
    assert mix_summary["answerable_three_plus"] == 3
    assert mix_summary["abstentions"] == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
