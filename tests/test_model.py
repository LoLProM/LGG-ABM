"""
Test Model
==========
Pruebas unitarias para los componentes del modelo ABM.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from model.scheduler import Scheduler
from model.agents import BaseAgent


class ConcreteAgent(BaseAgent):
    def __init__(self, agent_id: int):
        super().__init__(agent_id)
        self.step_count = 0

    def step(self) -> None:
        self.step_count += 1


class TestScheduler:
    def test_add_agent(self):
        scheduler = Scheduler()
        agent = ConcreteAgent(agent_id=1)
        scheduler.add(agent)
        assert scheduler.agent_count == 1

    def test_step_increments_agent(self):
        scheduler = Scheduler()
        agent = ConcreteAgent(agent_id=1)
        scheduler.add(agent)
        scheduler.step()
        assert agent.step_count == 1

    def test_remove_agent(self):
        scheduler = Scheduler()
        agent = ConcreteAgent(agent_id=1)
        scheduler.add(agent)
        scheduler.remove(agent)
        assert scheduler.agent_count == 0


class TestBaseAgent:
    def test_repr(self):
        agent = ConcreteAgent(agent_id=42)
        assert "42" in repr(agent)
