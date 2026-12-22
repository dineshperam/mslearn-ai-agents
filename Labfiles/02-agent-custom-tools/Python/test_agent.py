import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import agent


def response(*items, text="", status="completed", error=None):
    return SimpleNamespace(status=status, output=items, output_text=text, error=error)


def function_call(name, arguments, call_id):
    return SimpleNamespace(
        type="function_call", name=name, arguments=arguments, call_id=call_id
    )


class AgentToolCallsTest(unittest.TestCase):
    def setUp(self):
        self.client = MagicMock()
        self.project = MagicMock()
        self.project.get_openai_client.return_value.__enter__.return_value = self.client
        self.project.agents.create_version.return_value = SimpleNamespace(
            name="astronomy-agent", version="1"
        )
        self.client.conversations.create.return_value = SimpleNamespace(id="conversation")

    def run_agent(self, inputs):
        with (
            patch.object(agent, "AIProjectClient") as project_cls,
            patch.object(agent, "DefaultAzureCredential"),
            patch.object(agent.os, "system"),
            patch("builtins.input", side_effect=inputs),
            patch("builtins.print") as print_mock,
            patch.object(agent, "next_visible_event", return_value="event"),
            patch.object(agent, "calculate_observation_cost", return_value="cost"),
        ):
            project_cls.return_value.__enter__.return_value = self.project
            agent.main()
            return print_mock

    def test_multiple_tool_calls_and_rounds_before_next_user_turn(self):
        self.client.responses.create.side_effect = [
            response(
                function_call("next_visible_event", '{"location":"south_america"}', "event_1"),
                function_call(
                    "calculate_observation_cost",
                    '{"telescope_tier":"premium","hours":5,"priority":"normal"}',
                    "cost_1",
                ),
            ),
            response(function_call("next_visible_event", '{"location":"australia"}', "event_2")),
            response(text="First answer"),
            response(text="Second answer"),
        ]

        print_mock = self.run_agent(["first question", "second question", "quit"])

        requests = self.client.responses.create.call_args_list
        self.assertEqual(len(requests), 4)
        self.assertEqual(requests[0].kwargs["input"], [])
        self.assertEqual(requests[1].kwargs["input"], [
            {"type": "function_call_output", "call_id": "event_1", "output": "event"},
            {"type": "function_call_output", "call_id": "cost_1", "output": "cost"},
        ])
        self.assertEqual(requests[2].kwargs["input"], [
            {"type": "function_call_output", "call_id": "event_2", "output": "event"},
        ])
        self.assertEqual(requests[3].kwargs["input"], [])
        self.assertIn(call("AGENT: First answer"), print_mock.call_args_list)
        self.assertIn(call("AGENT: Second answer"), print_mock.call_args_list)

    def test_unknown_tool_fails_explicitly(self):
        self.client.responses.create.return_value = response(
            function_call("unknown_tool", "{}", "unknown_1")
        )
        with self.assertRaisesRegex(ValueError, "Unknown function tool: unknown_tool"):
            self.run_agent(["question"])
        self.assertEqual(self.client.responses.create.call_count, 1)

    def test_failed_response_fails_explicitly(self):
        self.client.responses.create.return_value = response(
            status="failed", error="service error"
        )
        with self.assertRaisesRegex(RuntimeError, "Response failed: service error"):
            self.run_agent(["question"])

    def test_incomplete_response_fails_explicitly(self):
        incomplete = response(status="incomplete")
        incomplete.incomplete_details = "output limit"
        self.client.responses.create.return_value = incomplete
        with self.assertRaisesRegex(RuntimeError, "Response incomplete: output limit"):
            self.run_agent(["question"])


if __name__ == "__main__":
    unittest.main()
