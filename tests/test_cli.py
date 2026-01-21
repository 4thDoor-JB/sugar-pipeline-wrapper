import pytest
from click.testing import CliRunner
from sugar_wrapper.cli import main

def test_cli_help():
    runner = CliRunner()
    result = runner.invoke(main, ['--help'])
    assert result.exit_code == 0
    assert "SuGaR Pipeline Wrapper" in result.output

def test_status_command():
    runner = CliRunner()
    result = runner.invoke(main, ['status'])
    # Exit code might be 0 even if checks fail (checks just print status)
    # But checks printed to stdout
    assert result.exit_code == 0
    assert "System Status" in result.output
