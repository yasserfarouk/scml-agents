"""The presorting state of NegMAS 0.8's ``AspirationNegotiator``, for agents written against it.

Some SCML 2020 agents subclass ``AspirationNegotiator`` and read the attributes NegMAS 0.8 kept when
presorting (the default): ``ordered_outcomes``, ``presorted``, ``randomize_offer``, ``ufun_max`` and
``ufun_min``. Current NegMAS no longer has the first three and computes the last two differently.
``Negmas08Presorting`` (put it before ``AspirationNegotiator`` in the bases) recomputes them exactly as
``AspirationNegotiator.on_ufun_changed`` in NegMAS 0.8.9 did, so those agents run unchanged.
"""

from __future__ import annotations

__all__ = ["Negmas08Presorting"]


class Negmas08Presorting:
    #: NegMAS 0.8 defaults (the agents using this mixin never changed them)
    presorted = True
    randomize_offer = False

    def on_preferences_changed(self, changes):
        # NegMAS 0.8 recomputed this state whenever the utility function changed
        self.__dict__.pop("_negmas08_state", None)
        return super().on_preferences_changed(changes)  # type: ignore

    def _negmas08(self) -> tuple[list, float | None, float | None]:
        """(ordered_outcomes, ufun_max, ufun_min) as NegMAS 0.8.9 computed them for this negotiation."""
        nmi, ufun = self.nmi, self.ufun  # type: ignore
        if nmi is None or ufun is None:
            return [], None, None
        key = (id(nmi), id(ufun))
        cached = self.__dict__.get("_negmas08_state")
        if cached is not None and cached[0] == key:
            return cached[1]
        reserved = ufun.reserved_value
        outcomes = list(nmi.discrete_outcomes())
        uvals = [ufun(o) for o in outcomes]
        ordered = sorted(
            [(u, o) for u, o in zip(uvals, outcomes) if u >= reserved],
            key=lambda x: float(x[0]) if x[0] is not None else float("-inf"),
            reverse=True,
        )
        if len(ordered) < 1:
            mx = mn = reserved
        else:
            mx = ordered[0][0]
            mn = None
            # the minimum finite utility (above the reserved value)
            for j in range(len(ordered) - 1, -1, -1):
                mn = ordered[j][0]
                if mn is not None and mn > float("-inf"):
                    break
            if mn is not None and mn < reserved:
                mn = reserved
        if mn < reserved:
            mn = reserved
        if mx < mn:
            mx = mn
        state = (ordered, mx, mn)
        self.__dict__["_negmas08_state"] = (key, state)
        return state

    @property
    def ordered_outcomes(self) -> list:
        return self._negmas08()[0]

    @property
    def ufun_max(self):
        return self._negmas08()[1]

    @property
    def ufun_min(self):
        return self._negmas08()[2]
