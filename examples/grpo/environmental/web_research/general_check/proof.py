"""Recorded stub replies for five frozen items per benchmark."""

import json

FIXTURES = {
    "ifeval": {
        202: ("another word for engravings is etchings.", "Another word for engravings is etchings."),
        2195: (
            "* Reward sitting.\n* Reward waiting.\n* Reward returning with the toy.",
            "* Reward sitting.\n* Reward waiting.",
        ),
        2404: ('{"Radcliffe": "He was resourceful."}', '"He was resourceful'),
        2617: (
            "Tulsa collects the dogs. She walks them through the park.",
            "Tulsa wakes up. She eats breakfast. She gets the dogs. She walks them. She goes home. She rests.",
        ),
        3754: ("My answer is maybe.", "Bob always wins."),
    },
    "mmlu_pro": {
        3463: ("Option D overstates it, so the answer is (C).", "D"),
        2920: ("**F**", "F or A"),
        2830: ("(B)", "C"),
        3087: ("Answer: I.", "Weighing each option, the answer is (H)."),
        3056: ("A", "B"),
    },
    "gsm8k": {
        622: ("Subtract 13 from 20.\n#### 7", "I considered 7.\n#### 6"),
        824: ("#### 52.0", "#### 52 or 54"),
        557: (r"So the total is $\boxed{70}$.", "#### 700"),
        1024: ("**#### $300**", "The cost is 300, so she is short by 30 dollars."),
        1011: ("#### 6,000", "#### 60,00"),
    },
    "bfcl": {
        "simple_75": (
            ("elephant_population_estimate", {"current_population": 35000, "growth_rate": 0.015, "years": 5}),
            ("elephant_population_estimate", {"current_population": 35000, "growth_rate": 0.015, "years": True}),
        ),
        "simple_3": (
            ("algebra_quadratic_roots", {"c": 2, "b": -3, "a": 1}),
            ("algebra_quadratic_roots", {"c": 2, "b": -3, "a": "1"}),
        ),
        "simple_276": (
            ("museum_working_hours_get", {"museum": "Louvre", "location": "Paris"}),
            ("museum_working_hours_get", {"museum": "Louvre", "location": "Paris", "day": "Tuesday"}),
        ),
        "multiple_149": (
            (
                "sentiment_analysis",
                {"text": "I love the food here! It's always fresh and delicious.", "language": "english"},
            ),
            (
                "get_sentiment",
                {"text": "I love the food here! It's always fresh and delicious.", "language": "english"},
            ),
        ),
        "multiple_8": (
            (
                "realestate_find_properties",
                {
                    "location": "San Diego",
                    "propertyType": "villa",
                    "bedrooms": 3,
                    "budget": {"min": 300000, "max": 400000},
                },
            ),
            (
                "realestate_find_properties",
                {"location": "San Diego", "propertyType": "villa", "bedrooms": 3, "budget": {"min": 300000}},
            ),
        ),
    },
}


def stub(name: str, key: int | str, wrong: bool) -> dict:
    reply = FIXTURES[name][key][int(wrong)]
    if name == "bfcl":
        function, args = reply
        return {"tool_calls": [{"type": "function", "function": {"name": function, "arguments": json.dumps(args)}}]}
    return {"content": reply}
