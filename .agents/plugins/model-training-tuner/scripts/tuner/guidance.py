# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Read-only routing to training optimization playbooks, without runtime imports."""

import json
from pathlib import Path


def guidance(*, topic: str | None = None, recipe: str | None = None, list_only: bool = False) -> dict:
    root = Path(__file__).resolve().parents[2]
    source = root / "references/strategy-catalog.json"
    catalog = json.loads(source.read_text())
    if catalog.get("schema_version") != 1:
        raise ValueError("Unsupported strategy catalog schema")
    topics, recipes = catalog["topics"], catalog["recipes"]
    if topic is not None and topic not in topics:
        raise ValueError(f"Unknown strategy topic: {topic}; choose from {', '.join(topics)}")
    if len({entry["id"] for entry in recipes}) != len(recipes):
        raise ValueError("Duplicate strategy recipe IDs")
    for entry in recipes:
        if entry["topic"] not in topics:
            raise ValueError(f"Unknown topic in recipe {entry['id']}")
    skills = root / "skills"
    available_topics = {}
    for name, entry in topics.items():
        if (skills / entry["skill"] / "SKILL.md").is_file():
            available_topics[name] = entry
    if topic is not None and topic not in available_topics:
        raise ValueError(f"Strategy topic {topic} requires the {topics[topic]['skill']} skill")
    selected = [entry for entry in recipes if topic is None or entry["topic"] == topic]
    if recipe is not None:
        selected = [entry for entry in selected if entry["id"] == recipe]
        if not selected:
            raise ValueError(f"Unknown strategy recipe: {recipe}")
        recipe_topic = selected[0]["topic"]
        if recipe_topic not in available_topics:
            raise ValueError(f"Strategy recipe {recipe} requires the {topics[recipe_topic]['skill']} skill")
    selected = [entry for entry in selected if entry["topic"] in available_topics]
    return {
        "status": "guidance_only",
        "runtime_verified": False,
        "source": str(source),
        "note": catalog["note"],
        "topics": {
            name: {**value, "skill_path": str(skills / value["skill"] / "SKILL.md")}
            for name, value in available_topics.items()
            if topic is None or name == topic
        },
        "recipes": [{"id": entry["id"], "topic": entry["topic"], "title": entry["title"]} for entry in selected]
        if list_only
        else selected,
    }
