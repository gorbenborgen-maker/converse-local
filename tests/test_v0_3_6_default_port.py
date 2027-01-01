"""Tests for v0.3.6 non-conflicting default port (8788)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import converse_local
from converse_local.cli import build_parser
from converse_local.config import ServerConfig, load_config


class TestDefaultPort8788(unittest.TestCase):
    def test_version_bumped_to_0_3_6(self) -> None:
        self.assertEqual(converse_local.__version__, "0.3.6")

    def test_config_default_port_is_8788(self) -> None:
        cfg = ServerConfig()
        self.assertEqual(cfg.port, 8788)

    def test_load_config_empty_toml_defaults_to_8788(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            toml_path = Path(tmp) / "empty.toml"
            toml_path.write_text("", encoding="utf-8")
            cfg = load_config(toml_path)
            self.assertEqual(cfg.port, 8788)

    def test_cli_serve_help_mentions_8788(self) -> None:
        parser = build_parser()
        subparsers_actions = [
            action
            for action in parser._actions
            if hasattr(action, "choices") and isinstance(action.choices, dict)
        ]
        self.assertTrue(subparsers_actions)
        serve_parser = subparsers_actions[0].choices["serve"]
        help_text = serve_parser.format_help()
        self.assertIn("8788", help_text)
        self.assertNotIn("8787", help_text)


if __name__ == "__main__":
    unittest.main()
