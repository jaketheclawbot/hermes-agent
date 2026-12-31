"""Tests for per-channel model and system prompt overrides (Fixes #1955)."""

from unittest.mock import patch

from gateway.config import (
    ChannelOverride,
    GatewayConfig,
    Platform,
    PlatformConfig,
)
from gateway.run import GatewayRunner
from gateway.session import SessionSource


class TestCategoryPromptInheritance:
    """Carried: category system prompts reach child channels/threads through workdir-only overrides."""

    def test_child_workdir_override_inherits_category_system_prompt(self):
        config = GatewayConfig(
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True,
                    channel_overrides={
                        "category": ChannelOverride(system_prompt="Shared company policy."),
                        "channel": ChannelOverride(workdir="/tmp/project"),
                    },
                ),
            },
        )
        runner = object.__new__(GatewayRunner)
        runner.config = config
        runner._ephemeral_system_prompt = "Global prompt"

        prompt = runner._get_system_prompt_for_channel(
            Platform.DISCORD,
            "thread",
            thread_id="thread",
            parent_id="channel",
            ancestor_ids=("channel", "category"),
        )

        assert prompt == "Shared company policy."

    def test_nearest_explicit_prompt_still_wins(self):
        config = GatewayConfig(
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True,
                    channel_overrides={
                        "category": ChannelOverride(system_prompt="Category policy."),
                        "channel": ChannelOverride(system_prompt="Channel policy."),
                    },
                ),
            },
        )
        runner = object.__new__(GatewayRunner)
        runner.config = config

        prompt = runner._get_system_prompt_for_channel(
            Platform.DISCORD,
            "thread",
            parent_id="channel",
            ancestor_ids=("channel", "category"),
        )

        assert prompt == "Channel policy."


class TestResolveSessionAgentRuntimePriority:
    """Model/runtime priority: session /model → channel_overrides → global."""

    def test_channel_override_beats_global(self):
        runner = object.__new__(GatewayRunner)
        runner._session_model_overrides = {}
        runner.config = GatewayConfig(
            platforms={
                Platform.DISCORD: PlatformConfig(
                    enabled=True,
                    channel_overrides={
                        "chan_1": ChannelOverride(
                            model="channel/model",
                            provider="openrouter",
                        ),
                    },
                ),
            },
        )
        source = SessionSource(
            platform=Platform.DISCORD,
            chat_id="chan_1",
            user_id="u1",
        )
        with patch("gateway.run._resolve_gateway_model", return_value="global/model"), \
             patch("gateway.run._resolve_runtime_agent_kwargs", return_value={
                 "provider": "anthropic",
                 "api_key": "k",
                 "base_url": "https://api.anthropic.com",
                 "api_mode": "chat_completions",
             }), \
             patch(
                 "gateway.run._resolve_runtime_agent_kwargs_for_provider",
                 return_value={
                     "provider": "openrouter",
                     "api_key": "k2",
                     "base_url": "https://openrouter.ai/api/v1",
                     "api_mode": "chat_completions",
                 },
             ):
            model, runtime = runner._resolve_session_agent_runtime(
                source=source,
                user_config={"model": {"default": "global/model"}},
            )
        assert model == "channel/model"
        assert runtime["provider"] == "openrouter"
