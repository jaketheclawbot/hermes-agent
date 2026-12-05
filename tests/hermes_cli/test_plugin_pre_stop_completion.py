import pytest
import hermes_yaml as yaml

from hermes_cli.plugins import PluginContext, PluginManager
from hermes_cli.plugins_manifest import PluginManifest


def _context():
    manager = PluginManager()
    return manager, PluginContext(
        PluginManifest(name="completion-fixture", source="user"), manager)


def test_pre_stop_completion_requires_explicit_trusted_registration():
    _manager, context = _context()
    with pytest.raises(ValueError, match="requires trusted=True"):
        context.register_hook("pre_stop_completion", lambda **_kwargs: None)


def test_trusted_registration_is_exact_hook_scoped_and_unloads():
    manager, context = _context()
    callback = lambda **_kwargs: {"action": "continue", "message": "fixture"}
    handle = context.register_hook("pre_stop_completion", callback, trusted=True)

    assert manager.invoke_trusted_hook("pre_stop_completion", response_text="early") == [
        {"action": "continue", "message": "fixture"}]
    assert manager.invoke_trusted_hook("pre_llm_call") == []

    handle.dispose()
    assert manager.invoke_trusted_hook("pre_stop_completion", response_text="early") == []


def test_other_hooks_cannot_be_promoted_to_trusted():
    _manager, context = _context()
    with pytest.raises(ValueError, match="only for pre_stop_completion"):
        context.register_hook("pre_llm_call", lambda **_kwargs: None, trusted=True)


def test_trusted_registration_cannot_publish_after_real_load_deadline(
    tmp_path, monkeypatch,
):
    """The timeout may land after ordinary hook acquisition but before trusted publication."""
    import sys
    import threading

    home = tmp_path / "home"
    plugin_dir = home / "plugins" / "deadline-trusted"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump({
        "name": "deadline-trusted", "version": "0.1.0",
        "description": "deadline fixture",
        "provides_hooks": ["pre_stop_completion"],
    }), encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump({
        "plugins": {"enabled": ["deadline-trusted"], "load_timeout_seconds": 0.1},
    }), encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(
        "import sys\n"
        "def register(ctx):\n"
        "    original = ctx._track_callback\n"
        "    def acquired(*args, **kwargs):\n"
        "        handle = original(*args, **kwargs)\n"
        "        sys._trusted_acquired.set()\n"
        "        sys._trusted_release.wait(5)\n"
        "        return handle\n"
        "    ctx._track_callback = acquired\n"
        "    ctx.register_hook('pre_stop_completion', lambda **kw: {'action':'continue','message':'late'}, trusted=True)\n"
        "    sys._trusted_done.set()\n",
        encoding="utf-8",
    )
    sys._trusted_acquired = threading.Event()
    sys._trusted_release = threading.Event()
    sys._trusted_done = threading.Event()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "0")
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "empty-bundled"))
    (tmp_path / "empty-bundled").mkdir()
    manager = PluginManager()
    try:
        manager.discover_and_load()
        assert sys._trusted_acquired.is_set()
        assert manager._plugins["deadline-trusted"].load_failed is True
        assert manager._hooks.get("pre_stop_completion", []) == []
        sys._trusted_release.set()
        assert sys._trusted_done.wait(5)
        assert manager.invoke_trusted_hook(
            "pre_stop_completion", response_text="after timeout") == []
    finally:
        sys._trusted_release.set()
        del sys._trusted_acquired, sys._trusted_release, sys._trusted_done


def test_unload_all_sweeps_unowned_trusted_callbacks():
    manager, _ = _context()
    manager._trusted_hooks["pre_stop_completion"] = [
        lambda **_kwargs: {"action": "continue", "message": "orphan"}]

    manager.unload()

    assert manager.invoke_trusted_hook("pre_stop_completion") == []
