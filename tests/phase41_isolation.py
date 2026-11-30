"""Isolate the frozen virgin-workspace test without changing or skipping it.

After seed101 exists, its preparation-only fixture assumption is no longer true.
Only that test gets an empty temporary results root; all assertions still run.
"""
import sys
import socket
import pytest


@pytest.fixture(autouse=True)
def isolate_frozen_preparation_test(request, monkeypatch, tmp_path):
    if request.node.nodeid == "tests/test_phase4_freeze.py::test_no_outcomes_are_imputed_for_unstarted_runs":
        monkeypatch.setattr(sys.modules["phase4_execute"], "ROOT", tmp_path)
        monkeypatch.setattr(sys.modules["phase4_analyze"], "ROOT", tmp_path)


@pytest.fixture(autouse=True)
def forbid_real_network_in_remediation_tests(monkeypatch):
    def blocked(*args, **kwargs):
        raise RuntimeError("Phase4.1 CPU regression forbids real network connections")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
