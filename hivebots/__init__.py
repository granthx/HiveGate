"""HiveBots: an autonomous bot swarm that finds, fixes and verifies problems in a backend.

Bots work in a shadow folder; a human approves before anything touches real code.
"""

from .models import SwarmBudget
from .orchestrator import run_swarm
from .proposals import ProposalError, ProposalStore, StaleBaseError

__all__ = ["run_swarm", "SwarmBudget", "ProposalStore", "ProposalError", "StaleBaseError"]
