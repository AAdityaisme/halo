import pytest

from competition.build_rft import select_rollouts


def episode(index, reward, *, absent=False, unsupported=0, samples=0):
    return {
        "index": index,
        "sample_index": samples,
        "reward": reward,
        "success": True,
        "messages": [{"role": "user", "content": str(index)}, {"role": "assistant", "content": "answer"}],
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
