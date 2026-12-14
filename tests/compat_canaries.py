"""Deliberately broken agents used by ``tests.compat_harness --self-test``.

If the harness does not flag every one of them, a clean report from it means nothing.
"""

from __future__ import annotations

from scml.oneshot import OneShotAgent
from scml.oneshot.common import QUANTITY, TIME, UNIT_PRICE
from scml.scml2019.factory_managers.builtins import GreedyFactoryManager
from scml.scml2020.agents import DecentralizingAgent
from scml.std import StdAgent

__all__ = [
    "RaiseInStep",
    "RaiseInPropose",
    "OutOfRangePrice",
    "StdRaiseInStep",
    "SCML2020RaiseInStep",
    "SCML2019RaiseInStep",
]


class RaiseInStep(OneShotAgent):
    def step(self):
        raise RuntimeError("canary: raise in step")

    def propose(self, negotiator_id, state):
        return None

    def respond(self, negotiator_id, state, source=None):
        from negmas import ResponseType

        return ResponseType.REJECT_OFFER


class RaiseInPropose(RaiseInStep):
    def step(self):
        pass

    def propose(self, negotiator_id, state):
        raise RuntimeError("canary: raise in propose")


class OutOfRangePrice(RaiseInStep):
    """Offers a unit price above the negotiation's maximum."""

    def step(self):
        pass

    def propose(self, negotiator_id, state):
        nmi = self.get_nmi(negotiator_id)
        offer = [0, 0, 0]
        offer[QUANTITY] = nmi.issues[QUANTITY].max_value
        offer[TIME] = self.awi.current_step
        offer[UNIT_PRICE] = nmi.issues[UNIT_PRICE].max_value + 5
        return tuple(offer)


class StdRaiseInStep(StdAgent):
    def step(self):
        raise RuntimeError("canary: raise in std step")

    def propose(self, negotiator_id, state):
        return None

    def respond(self, negotiator_id, state, source=None):
        from negmas import ResponseType

        return ResponseType.REJECT_OFFER


class SCML2020RaiseInStep(DecentralizingAgent):
    def step(self):
        raise RuntimeError("canary: raise in SCML2020 step")


class SCML2019RaiseInStep(GreedyFactoryManager):
    def step(self):
        raise RuntimeError("canary: raise in SCML2019 step")
