"""Deterministic transport stub. No sign-in, model, task-specific information or score."""

import json
import uuid


def scripted_reply(self, body, turn_state=None):
    from model_api import Reply

    items = body["input"]

    def call(name, **args):
        return Reply(
            [
                dict(
                    type="function_call", name=name, arguments=json.dumps(args), call_id="test_" + uuid.uuid4().hex
                )
            ],
            {},
            "completed",
        )

    if items[-1].get("type") == "function_call_output":
        name = items[-2]["name"]
        if name == "execute_goal":
            return Reply([dict(type="message", role="assistant", content=[])], {}, "completed")
        out = json.loads(items[-1]["output"])  # from plan_hand
        return call(
            "execute_goal",
            **out["goal"],
            steps=30,
            note="Test the measured hand pose and the planned shape.",
            expect_touch={"left": "no", "right": "no"},
        )
    obs = json.loads(items[-1]["content"][0]["text"])
    if "measured_state" not in obs:
        return call("execute_goal", steps=30, note="Hold after a rejected scripted goal.",
                    expect_touch={"left": "no", "right": "no"})
    state = obs["measured_state"]
    return call(
        "plan_hand",
        hand="right",
        frame="world",
        x=state["right_x"],
        y=state["right_y"],
        z=state["right_z"] + 0.006,
        shape="open",
    )
