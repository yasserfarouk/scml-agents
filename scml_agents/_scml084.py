"""SCML 0.8.4's built-in agents, frozen for the submissions that inherit from them.

SCML improves its built-in agents over time (e.g. keeping their offers inside the negotiation issues, and
bargaining on price in worlds with a price band). A submission that subclasses a built-in agent would silently
change with it, so the registered agents that do so subclass these copies and keep behaving as they did in their
competition. The random agents are functionally the same in SCML 0.7.5 (2024) and 0.8.0-0.8.4 (2026). The greedy
ones were rewritten in 0.4.5 (2021-06-14), before the 2021 submission deadline, and have since changed only to
follow NegMAS's API and to handle an infinite need.

The code is SCML 0.8.4's, warts included (e.g. it can offer a quantity or a price outside the issues, which the
mechanism discards): do not fix or improve it here. The only difference is in the lines marked ``# ordered``, and
a removed conversion of `partners` to a set: they keep lists where SCML 0.8.4 used sets of partner IDs, whose
order changes from one process to another (``PYTHONHASHSEED``) and made seeded runs irreproducible.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict
from itertools import chain, combinations

from negmas import Outcome, ResponseType, SAOResponse
from scml.oneshot.agent import OneShotAgent, OneShotSyncAgent
from scml.oneshot.common import QUANTITY, TIME, UNIT_PRICE
from scml.oneshot.ufun import OneShotUFun
from scml.std.agent import StdSyncAgent

__all__ = [
    "GreedyOneShotAgent",
    "GreedySyncAgent",
    "SyncRandomOneShotAgent",
    "SyncRandomStdAgent",
    "distribute",
    "powerset",
]


def distribute(
    q: int,
    n: int,
    *,
    mx: int | None = None,
    equal=False,
    concentrated=False,
    allow_zero=False,
) -> list[int]:
    """Distributes q values over n bins.

    Args:
        q: Quantity to distribute
        n: number of bins to distribute q over
        mx: Maximum allowed per bin. `None` for no limit
        equal: Try to make the values in each bins as equal as possible
        concentrated: If true, will try to concentrate offers in few bins. `mx` must be passed in this case
        allow_zero: Allow some bins to be zero even if that is not necessary
    """
    from collections import Counter

    from numpy.random import choice

    q, n = int(q), int(n)

    if mx is not None and q > mx * n:
        q = mx * n

    if concentrated:
        assert mx is not None
        lst = [0] * n
        if not allow_zero:
            for i in range(min(q, n)):
                lst[i] = 1
        q -= sum(lst)
        if q == 0:
            random.shuffle(lst)
            return lst
        for i in range(n):
            q += lst[i]
            lst[i] = min(mx, q)
            q -= lst[i]
        random.shuffle(lst)
        return lst

    if q < n:
        lst = [0] * (n - q) + [1] * q
        random.shuffle(lst)
        return lst

    if q == n:
        return [1] * n
    if allow_zero:
        per = 0
    else:
        per = (q // n) if equal else 1
    q -= per * n
    r = Counter(choice(n, q))
    return [r.get(_, 0) + per for _ in range(n)]

def powerset(iterable):
    s = list(iterable)
    return chain.from_iterable(combinations(s, r) for r in range(len(s) + 1))

class SyncRandomOneShotAgent(OneShotSyncAgent):
    """
    An agent that distributes its needs over its partners randomly.

    Args:
        equal: If given, it tries to equally distribute its needs over as many of its
               suppliers/consumers as possible
        overordering_max: Maximum fraction of needs to over-order. For example, it the
                          agent needs 5 items and this is 0.2, it will order 6 in the first
                          negotiation step.
        overordering_min: Minimum fraction of needs to over-order. Used in the last negotiation
                          step.
        overordering_exp: Controls how fast does the over-ordering quantity go from max to min.
        concession_exp: Controls how fast does the agent concedes on matching its needs exactly.
        mismatch_max: Maximum mismtach in quantity allowed between needs and accepted offers. If
                      a fraction, it is will be this fraction of the production capacity (n_lines).
    """

    def __init__(
        self,
        *args,
        equal: bool = False,
        overordering_max: float = 0.2,
        overordering_min: float = 0.0,
        overordering_exp: float = 0.4,
        mismatch_exp: float = 4.0,
        mismatch_max: float = 0.3,
        **kwargs,
    ):
        self.equal_distribution = equal
        self.overordering_max = overordering_max
        self.overordering_min = overordering_min
        self.overordering_exp = overordering_exp
        self.mismatch_exp = mismatch_exp
        self.mismatch_max = mismatch_max
        super().__init__(*args, **kwargs)

    def init(self):
        if 0 < self.mismatch_max < 1:
            self.mismatch_max *= self.awi.n_lines
        return super().init()

    def distribute_needs(self, t: float) -> dict[str, int]:
        """Distributes my needs randomly over all my partners"""

        dist = {}
        for needs, all_partners in [
            (self.awi.needed_supplies, self.awi.my_suppliers),
            (self.awi.needed_sales, self.awi.my_consumers),
        ]:
            # find suppliers and consumers still negotiating with me
            partners = [_ for _ in all_partners if _ in self.negotiators]
            n_partners = len(partners)

            # if I need nothing, end all negotiations
            if needs <= 0:
                dist.update(dict(zip(partners, [0] * n_partners, strict=False)))
                continue

            # distribute my needs over my (remaining) partners.
            dist.update(
                dict(
                    zip(
                        partners,
                        distribute(
                            int(needs * (1 + self._overordering_fraction(t))),
                            n_partners,
                            equal=self.equal_distribution,
                            allow_zero=self.awi.allow_zero_quantity,
                        ),
                        strict=False,
                    )
                )
            )
        return dist

    def first_proposals(self):
        # just randomly distribute my needs over my partners (with best price for me).
        s, p = self._step_and_price(best_price=True)
        distribution = self.distribute_needs(t=0)
        d = {k: (q, s, p) if q > 0 or self.awi.allow_zero_quantity else None for k, q in distribution.items()}
        return d

    def counter_all(self, offers, states):
        response = {}
        future_partners = [k for k, v in offers.items() if v[TIME] != self.awi.current_step]  # ordered
        offers = {k: v for k, v in offers.items() if v[TIME] == self.awi.current_step}
        # process for sales and supplies independently
        for needs, all_partners, issues in [
            (
                self.awi.needed_supplies,
                self.awi.my_suppliers,
                self.awi.current_input_issues,
            ),
            (
                self.awi.needed_sales,
                self.awi.my_consumers,
                self.awi.current_output_issues,
            ),
        ]:
            # get a random price
            price = issues[UNIT_PRICE].rand()
            # find active partners in some random order
            partners = [_ for _ in all_partners if _ in offers]
            random.shuffle(partners)

            # find the set of partners that gave me the best offer set
            # (i.e. total quantity nearest to my needs)
            plist = list(powerset(partners))[::-1]
            best_diff, best_indx = float("inf"), -1
            for i, partner_ids in enumerate(plist):
                offered = sum(offers[p][QUANTITY] for p in partner_ids)
                diff = abs(offered - needs)
                if diff < best_diff:
                    best_diff, best_indx = diff, i
                if diff == 0:
                    break
            unneeded_response = (
                SAOResponse(ResponseType.END_NEGOTIATION, None)
                if not self.awi.allow_zero_quantity
                else SAOResponse(ResponseType.REJECT_OFFER, (0, self.awi.current_step, 0))
            )

            # If the best combination of offers is good enough, accept them and end all
            # other negotiations
            th = self._allowed_mismatch(min(_.relative_time for _ in states.values()))
            if best_diff <= th:
                partner_ids = plist[best_indx]
                chosen = set(partner_ids)
                others = [p for p in partners if p not in chosen] + [
                    p for p in future_partners if p not in chosen and p not in partners
                ]  # ordered
                response |= {k: SAOResponse(ResponseType.ACCEPT_OFFER, offers[k]) for k in partner_ids} | dict.fromkeys(
                    others, unneeded_response
                )
                continue

            # If I still do not have a good enough offer, distribute my current needs
            # randomly over my partners.
            t = min(_.relative_time for _ in states.values())
            distribution = self.distribute_needs(t)
            response.update(
                {
                    k: (unneeded_response if q == 0 else SAOResponse(ResponseType.REJECT_OFFER, (q, self.awi.current_step, price)))
                    for k, q in distribution.items()
                }
            )
        return response

    def _allowed_mismatch(self, r: float):
        mn, mx = 0, self.mismatch_max
        return mn + (mx - mn) * (r**self.mismatch_exp)

    def _overordering_fraction(self, t: float):
        mn, mx = self.overordering_min, self.overordering_max
        return mx - (mx - mn) * (t**self.overordering_exp)

    def _step_and_price(self, best_price=False):
        """Returns current step and a random (or max) price"""
        s = self.awi.current_step
        seller = self.awi.is_first_level
        issues = self.awi.current_output_issues if seller else self.awi.current_input_issues
        pmin = issues[UNIT_PRICE].min_value
        pmax = issues[UNIT_PRICE].max_value
        if best_price:
            return s, pmax if seller else pmin
        return s, random.randint(pmin, pmax)

class GreedyOneShotAgent(OneShotAgent):
    """
    A greedy agent based on OneShotAgent

    Args:
        concession_exponent: A real number controlling how fast does the agent
                             concede on price.
        acc_price_slack: The allowed slack in price limits compared with best
                         prices I got so far
        step_price_slack: The allowed slack in price limits compared with best
                         prices I got this step
        opp_price_slack: The allowed slack in price limits compared with best
                         prices I got so far from a given opponent in this step
        opp_acc_price_slack: The allowed slack in price limits compared with best
                         prices I got so far from a given opponent so far
        range_slack: Always consider prices above (1-`range_slack`) of the best
                     possible prices *good enough*.
    Remarks:
        - A `concession_exponent` greater than one makes the agent concede
          super linearly and vice versa

    """

    def __init__(
        self,
        *args,
        concession_exponent=None,
        acc_price_slack=float("inf"),
        step_price_slack=None,
        opp_price_slack=None,
        opp_acc_price_slack=None,
        range_slack=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if concession_exponent is None:
            concession_exponent = 0.2 + random.random() * 0.8
        if step_price_slack is None:
            step_price_slack = random.random() * 0.1 + 0.05
        if opp_price_slack is None:
            opp_price_slack = random.random() * 0.1 + 0.05
        if opp_acc_price_slack is None:
            opp_acc_price_slack = random.random() * 0.1 + 0.05
        if range_slack is None:
            range_slack = random.random() * 0.2 + 0.05

        self._e = concession_exponent
        self._acc_price_slack = acc_price_slack
        self._step_price_slack = step_price_slack
        self._opp_price_slack = opp_price_slack
        self._opp_acc_price_slack = opp_acc_price_slack
        self._range_slack = range_slack
        self._sales = self._supplies = 0

    def init(self):
        """Initialize the quantities and best prices received so far"""
        self._best_acc_selling, self._best_acc_buying = 0.0, float("inf")
        self._best_opp_acc_selling = defaultdict(float)
        self._best_opp_acc_buying = defaultdict(lambda: float("inf"))

    def before_step(self):
        """Initialize the quantities and best prices received for next step"""
        self._best_selling, self._best_buying = 0.0, float("inf")
        self._best_opp_selling = defaultdict(float)
        self._best_opp_buying = defaultdict(lambda: float("inf"))
        self._sales = self._supplies = 0

    def on_negotiation_success(self, contract, mechanism):
        """Record sales/supplies secured"""
        super().on_negotiation_success(contract, mechanism)

        # update my current best price to use for limiting concession in other
        # negotiations
        up = contract.agreement["unit_price"]
        if contract.annotation["product"] == self.awi.my_output_product:
            partner = contract.annotation["buyer"]
            self._best_acc_selling = max(up, self._best_acc_selling)
            self._best_opp_acc_selling[partner] = max(up, self._best_opp_acc_selling[partner])
        else:
            partner = contract.annotation["seller"]
            self._best_acc_buying = min(up, self._best_acc_buying)
            self._best_opp_acc_buying[partner] = min(up, self._best_opp_acc_buying[partner])

    def propose(self, negotiator_id: str, state, source=None) -> Outcome | None:
        # find the absolute best offer for me. This will most likely has an
        # unrealistic price
        offer = self.best_offer(negotiator_id)

        # if there are no best offers, just return None to end the negotiation
        if not offer:
            return None

        # over-write the unit price in the best offer with a good-enough price
        offer = list(offer)
        offer[UNIT_PRICE] = self._find_good_price(self.get_nmi(negotiator_id), state)
        return tuple(offer)

    def respond(self, negotiator_id, state, source=None) -> ResponseType:
        offer = state.current_offer  # type: ignore
        assert offer is not None
        # find the quantity I still need and end negotiation if I need nothing more
        my_needs = self._needed(negotiator_id)
        if my_needs <= 0:
            return ResponseType.END_NEGOTIATION

        # reject any offers with quantities above my needs
        response = ResponseType.ACCEPT_OFFER if offer[QUANTITY] <= my_needs else ResponseType.REJECT_OFFER
        if response != ResponseType.ACCEPT_OFFER:
            return response

        # reject offers with prices that are deemed NOT good-enough
        nmi = self.get_nmi(negotiator_id)
        response = response if self._is_good_price(nmi, state, offer[UNIT_PRICE]) else ResponseType.REJECT_OFFER

        # update my current best price to use for limiting concession in other
        # negotiations
        up = offer[UNIT_PRICE]
        if self._is_selling(nmi):
            self._best_selling = max(up, self._best_selling)
            partner = nmi.annotation["buyer"]
            self._best_opp_selling[partner] = self._best_selling
        else:
            self._best_buying = min(up, self._best_buying)
            partner = nmi.annotation["seller"]
            self._best_opp_buying[partner] = self._best_buying
        return response

    def best_offer(self, negotiator_id):
        _need = self._needed(negotiator_id)
        my_needs = int(_need) if _need and not math.isinf(_need) else 0
        if my_needs <= 0:
            return None
        nmi = self.get_nmi(negotiator_id)
        if not nmi:
            return None
        quantity_issue = nmi.issues[QUANTITY]
        unit_price_issue = nmi.issues[UNIT_PRICE]
        offer = [-1] * 3
        mx = max(min(my_needs, quantity_issue.max_value), quantity_issue.min_value)
        offer[QUANTITY] = random.randint(max(1, int(0.5 + mx * self.awi.current_step / self.awi.n_steps)), mx)
        offer[TIME] = self.awi.current_step
        if self._is_selling(nmi):
            offer[UNIT_PRICE] = unit_price_issue.max_value
        else:
            offer[UNIT_PRICE] = unit_price_issue.min_value
        return tuple(offer)

    def _needed(self, negotiator_id):
        nmi = self.get_nmi(negotiator_id)
        if not nmi:
            return 0
        summary = self.awi.exogenous_contract_summary
        secured = self._sales if self._is_selling(nmi) else self._supplies
        demand = min(summary[0][0], summary[-1][0]) / (self.awi.n_competitors + 1)
        return demand - secured

    def _is_selling(self, nmi):
        if not nmi:
            return None
        return nmi.annotation["product"] == self.awi.my_output_product

    def _is_good_price(self, nmi, state, price):
        """Checks if a given price is good enough at this stage"""
        mn, mx = self._price_range(nmi)
        th = self._th(state.step, nmi.n_steps)
        # a good price is one better than the threshold
        if self._is_selling(nmi):
            return (price - mn) >= th * (mx - mn)
        else:
            return (mx - price) >= th * (mx - mn)

    def _find_good_price(self, nmi, state):
        """Finds a good-enough price conceding linearly over time"""
        mn, mx = self._price_range(nmi)
        th = self._th(state.step, nmi.n_steps)
        # offer a price that is around th of your best possible price
        if self._is_selling(nmi):
            return int(mn + th * (mx - mn))
        else:
            return int(mx - th * (mx - mn))

    def _price_range(self, nmi):
        """Limits the price by the best price received"""
        mn = nmi.issues[UNIT_PRICE].min_value
        mx = nmi.issues[UNIT_PRICE].max_value
        if self._is_selling(nmi):
            partner = nmi.annotation["buyer"]
            mn = min(
                mx * (1 - self._range_slack),
                max(
                    [mn]
                    + [
                        p * (1 - slack)
                        for p, slack in (
                            (self._best_selling, self._step_price_slack),
                            (self._best_acc_selling, self._acc_price_slack),
                            (self._best_opp_selling[partner], self._opp_price_slack),
                            (
                                self._best_opp_acc_selling[partner],
                                self._opp_acc_price_slack,
                            ),
                        )
                    ]
                ),
            )
        else:
            partner = nmi.annotation["seller"]
            mx = max(
                mn * (1 + self._range_slack),
                min(
                    [mx]
                    + [
                        p * (1 + slack)
                        for p, slack in (
                            (self._best_buying, self._step_price_slack),
                            (self._best_acc_buying, self._acc_price_slack),
                            (self._best_opp_buying[partner], self._opp_price_slack),
                            (
                                self._best_opp_acc_buying[partner],
                                self._opp_acc_price_slack,
                            ),
                        )
                    ]
                ),
            )
        return int(mn), int(mx)

    def _th(self, step, n_steps):
        """calculates a descending threshold (0 <= th <= 1)"""
        return ((n_steps - step - 1) / (n_steps - 1)) ** self._e

class GreedySyncAgent(OneShotSyncAgent, GreedyOneShotAgent):  # type: ignore
    """A greedy agent based on OneShotSyncAgent"""

    def __init__(self, *args, threshold=None, **kwargs):
        super().__init__(*args, **kwargs)
        if threshold is None:
            threshold = random.random() * 0.2 + 0.2
        self._threshold = threshold
        self.ufun: OneShotUFun  # type: ignore

    def before_step(self):
        super().before_step()
        self.ufun.find_limit(True)
        self.ufun.find_limit(False)

    def first_proposals(self):
        """Decide a first proposal on every negotiation.
        Returning None for a negotiation means ending it."""
        return dict(
            zip(
                self.negotiators.keys(),
                (self.best_offer(_) for _ in self.negotiators),
                strict=False,
            )
        )

    def counter_all(self, offers, states) -> dict:
        """Respond to a set of offers given the negotiation state of each."""

        if self.ufun.max_utility < 0:
            return dict(zip(offers.keys(), itertools.repeat(None)))

        good_prices = {k: self._find_good_price(self.get_nmi(k), s) for k, s in states.items()}

        responses = {k: SAOResponse(ResponseType.REJECT_OFFER, None) for k in offers}
        my_input_needs, my_output_needs = self._needs()
        input_offers = {k: v for k, v in offers.items() if not self._is_selling(self.get_nmi(k))}
        output_offers = {k: v for k, v in offers.items() if self._is_selling(self.get_nmi(k))}

        def calc_responses(my_needs, offers, is_selling):
            nonlocal responses
            if len(offers) == 0:
                return 0
            sorted_offers = sorted(
                offers.values(),
                key=lambda x: -x[UNIT_PRICE] if is_selling else x[UNIT_PRICE],
            )
            secured, outputs, chosen = 0, [], {}
            for i, k in enumerate(offers.keys()):
                offer = sorted_offers[i]
                secured += offer[QUANTITY]
                if secured >= my_needs:
                    break
                chosen[k] = offer
                outputs.append(is_selling)

            if (
                self.ufun.from_offers(tuple(chosen.values()), tuple(outputs))
                >= self._th(self.awi.current_step, self.awi.n_steps) * self.ufun.max_utility
            ):
                for k in chosen:
                    responses[k] = SAOResponse(ResponseType.ACCEPT_OFFER, None)
            return secured

        secured = calc_responses(my_input_needs, input_offers, False)
        secured += calc_responses(my_output_needs, output_offers, True)
        for k, v in responses.items():
            if v.response != ResponseType.REJECT_OFFER:
                continue
            responses[k] = SAOResponse(
                ResponseType.REJECT_OFFER,
                (
                    max(1, my_input_needs + my_output_needs - secured),
                    self.awi.current_step,
                    good_prices[k],
                ),
            )
        return responses

    def _needs(self):
        """
        Returns both input and output needs
        """
        if self.awi.is_middle_level:
            summary = self.awi.exogenous_contract_summary
            n = min(summary[0][0], summary[-1][0])
            return n - self._supplies, n - self._sales
        if self.awi.is_first_level:
            return 0, self.awi.current_exogenous_input_quantity - self._sales
        return self.awi.current_exogenous_output_quantity - self._supplies, 0

    def propose(self, negotiator_id, state):  # type: ignore
        return OneShotSyncAgent.propose(self, negotiator_id, state)

    def respond(self, negotiator_id, state, source=""):  # type: ignore
        return OneShotSyncAgent.respond(self, negotiator_id, state, source)

class SyncRandomStdAgent(StdSyncAgent):
    """An agent that distributes its needs over its partners randomly."""

    def __init__(
        self,
        *args,
        today_target_productivity=0.3,
        future_target_productivity=0.3,
        today_concentration=0.25,
        future_concentration=0.75,
        today_concession_exp=2.0,
        future_concession_exp=4.0,
        future_min_price=0.25,
        prioritize_near_future: bool = False,
        prioritize_far_future: bool = False,
        pfuture=0.15,
        **kwargs,
    ):
        """A simply agent that distributes its offers between today's needs and some future needs

        Args:
            today_target_productivity: Estimated productivity today used to set needed supply and demand
                                       for agents in the middle of the production graph
            future_target_productivity: Estimated productivity in the future used to limit estimates of
                                        needed future supplies and sales.
            future_concentration: How concentrated should our offers for future supplies/sales. This is
                                  the fraction of future supply/sale distributions that will use the minimum
                                  possible number of partners.
            today_concentration: How concentrated should our offers for today's supplies/sales. This is
                                  the fraction of today's supply/sale distributions that will use the minimum
                                  possible number of partners.
            today_concession_exp: The concession exponent to use for prices today
            future_concession_exp:The concession exponent to use for prices in offers regarding the future
            pfuture: Fraction of available offers to always use for future supplies/sales.
            future_min_price: Fraction of the price range not to go under/over for future sales/supplies
            prioritize_near_future: Prioritize near-future when distributing future needs
            prioritize_far_future: Prioritize far-future when distributing future needs
        """
        super().__init__(*args, **kwargs)
        self.ptoday = 1.0 - pfuture
        self.today_exp = today_concession_exp
        self.future_exp = future_concession_exp
        self.fmin = future_min_price
        self.today_productivity = today_target_productivity
        self.future_productivity = future_target_productivity
        self.near = prioritize_near_future
        self.far = prioritize_far_future
        self.future_concentration = future_concentration
        self.today_concentration = today_concentration

    def first_proposals(self):  # type: ignore
        # just randomly distribute my needs over my partners (with best price for me).
        # remaining partners get random future offers
        distribution = self.distribute_todays_needs()
        future_suppliers = [k for k, v in distribution.items() if v <= 0]  # ordered
        unneeded = None if not self.awi.allow_zero_quantity else (0, self.awi.current_step, 0)

        offers = {
            k: ((q, self.awi.current_step, self.best_price(k)) if q > 0 else unneeded) for k, q in distribution.items()
        } | self.distribute_future_offers(list(future_suppliers))

        return offers

    def counter_all(self, offers, states):
        max_sell = self.awi.current_output_issues[UNIT_PRICE].max_value
        min_sell = max(
            self.awi.current_output_issues[UNIT_PRICE].min_value,
            self.awi.current_input_issues[UNIT_PRICE].max_value,
        )
        min_buy = self.awi.current_input_issues[UNIT_PRICE].min_value
        max_buy = min(
            self.awi.current_input_issues[UNIT_PRICE].max_value,
            self.awi.current_output_issues[UNIT_PRICE].min_value,
        )
        # find everything I need from now to the end of time
        needed_supplies, needed_sales = self.estimate_future_needs()
        needed_sales[self.awi.current_step] = self.awi.needed_sales
        needed_supplies[self.awi.current_step] = self.awi.needed_supplies
        if self.awi.is_middle_level:
            needed_sales[self.awi.current_step] = max(
                needed_sales[self.awi.current_step],
                int(self.awi.n_lines * self.today_productivity),
            )
            needed_supplies[self.awi.current_step] = max(
                needed_supplies[self.awi.current_step],
                int(self.awi.n_lines * self.today_productivity),
            )

        # accept all offers I seem to need if they have good price
        responses = {}
        c = self.awi.current_step
        n = max(self.awi.n_steps - c, 1)
        for is_partner, needs, is_good_price, mn, mx in (
            (self.is_supplier, needed_supplies, self.good2buy, min_buy, max_buy),
            (self.is_consumer, needed_sales, self.good2sell, min_sell, max_sell),
        ):
            if mn > mx:
                continue
            for partner, offer in offers.items():
                if not is_partner(partner):
                    continue
                if offer is None:
                    continue
                q, t = offer[QUANTITY], offer[TIME]
                today = t == c
                r = states[partner].relative_time if today else (t - c) / n
                if not is_good_price(offer[UNIT_PRICE], r, mn, mx, today):
                    continue
                if 0 < q < needs.get(t, 0):
                    responses[partner] = SAOResponse(ResponseType.ACCEPT_OFFER, offer)
                    needs[t] -= q
        remaining = [k for k in offers if k not in responses]  # ordered

        # distribute today's needs over the partners with rejected offers
        distribution = self.distribute_todays_needs(partners=remaining)
        future_partners = [k for k, v in distribution.items() if v <= 0]  # ordered
        unneeded = None if not self.awi.allow_zero_quantity else (0, self.awi.current_step, 0)

        # distribute my future needs over people I did not use today
        myoffers = {
            k: ((q, self.awi.current_step, self.good_price(k, today=False)) if q > 0 else unneeded) for k, q in distribution.items()
        } | self.distribute_future_offers(list(future_partners))
        responses |= {k: SAOResponse(ResponseType.REJECT_OFFER, offer) for k, offer in myoffers.items()}

        return responses

    def distribute_todays_needs(self, partners=None) -> dict[str, int]:
        """Distributes my needs randomly over all my partners"""
        ignored = []
        if partners is None:
            partners = self.negotiators.keys()
        partners = list(partners)
        random.shuffle(partners)
        n = min(len(partners), max(1, int(self.ptoday * len(partners))))
        ignored = partners[n:]
        partners = partners[:n]

        response = dict(zip(partners, itertools.repeat(0), strict=False)) | dict(zip(ignored, itertools.repeat(0), strict=False))

        mxin = self.awi.current_input_issues[QUANTITY].max_value
        mxout = self.awi.current_output_issues[QUANTITY].max_value
        for is_partner, edge_needs, mxq in (
            (self.is_supplier, self.awi.needed_supplies, mxin),
            (self.is_consumer, self.awi.needed_sales, mxout),
        ):
            needs = self.awi.n_lines if self.awi.is_middle_level else edge_needs
            # find my partners and the quantity I need
            active_partners = [_ for _ in partners if is_partner(_)]
            if not active_partners or needs < 1:
                continue
            random.shuffle(active_partners)
            n_partners = len(active_partners)

            # distribute my needs over my (remaining) partners.
            # we always allow zero quantity because these will be overriden
            # by future offers later
            response |= dict(
                zip(
                    active_partners,
                    distribute(
                        needs,
                        n_partners,
                        allow_zero=True,
                        concentrated=random.random() < self.today_concentration,
                        equal=random.random() > 0.5,
                        mx=mxq,
                    ),
                    strict=False,
                )
            )

        return response

    def estimate_future_needs(self):
        """Estimates how much I need to buy and sell for each future step"""
        current_step, n_steps = self.awi.current_step, self.awi.n_steps
        trange = (
            max(self.awi.current_input_issues[TIME].min_value, self.awi.current_step + 1),
            min(self.awi.current_input_issues[TIME].max_value, self.awi.n_steps - 1),
        )
        trange = (
            min(
                trange[0],
                max(
                    self.awi.current_input_issues[TIME].min_value,
                    self.awi.current_step + 1,
                ),
            ),
            max(
                trange[1],
                min(self.awi.current_input_issues[TIME].max_value, self.awi.n_steps - 1),
            ),
        )
        target_supplies, target_sales = {}, {}
        for t in range(trange[0], trange[1] + 1):
            secured_supplies = self.awi.total_supplies_until(t) + self.awi.current_inventory_input + self.awi.current_inventory_output
            secured_sales = self.awi.total_sales_from(t)
            secured_supplies += self.awi.current_exogenous_input_quantity * (t - current_step) if self.awi.is_first_level else 0
            secured_sales += self.awi.current_exogenous_output_quantity * (n_steps - t) if self.awi.is_last_level else 0
            secured_supplies = max(self.future_productivity * (t - current_step), secured_supplies)
            secured_sales = max(self.future_productivity * (n_steps - t), secured_sales)
            target_supplies[t] = secured_sales - secured_supplies
            target_sales[t] = secured_supplies - secured_sales
            if self.awi.is_first_level:
                target_supplies[t] = 0
            elif self.awi.is_last_level:
                target_sales[t] = 0

        target_supplies = {k: int(v) for k, v in target_supplies.items() if v > 0}
        target_sales = {k: int(v) for k, v in target_sales.items() if v > 0}
        return target_supplies, target_sales

    def distribute_future_offers(self, partners: list[str]) -> dict[str, Outcome | None]:
        """Distribute future offers over the given partners"""
        if not partners:
            return {}

        c = self.awi.current_step
        n = max((self.awi.n_steps - c), 1)
        # get minimum and maximum price and quantity according to current
        # negotiations.
        # - For prices make sure that the limits do not lead to loss
        # - We assume here that trading prices are not going to change much
        # - We know according to the rules that the range of quantities is the
        #   same every day
        mxoutp = self.awi.current_output_issues[UNIT_PRICE].max_value
        mnoutp = max(
            self.awi.current_output_issues[UNIT_PRICE].min_value,
            self.awi.current_input_issues[UNIT_PRICE].max_value,
        )
        mninp = self.awi.current_input_issues[UNIT_PRICE].min_value
        mxinp = min(
            self.awi.current_input_issues[UNIT_PRICE].max_value,
            self.awi.current_output_issues[UNIT_PRICE].min_value,
        )
        mxinq = self.awi.current_input_issues[QUANTITY].max_value
        mxoutq = self.awi.current_output_issues[QUANTITY].max_value

        # estimate needed supplies up  to and sales starting from each
        # time-step in the future
        needed_supplies, needed_sales = self.estimate_future_needs()
        # Separate suppliers and consumers
        suppliers = [_ for _ in partners if self.is_supplier(_)]
        consumers = [_ for _ in partners if self.is_consumer(_)]
        # prioritize which time to try to satisfy first
        if self.near or self.far:
            if needed_supplies:
                shffl = sorted(needed_supplies.keys(), reverse=self.far)
                needed_supplies = {k: needed_supplies[k] for k in shffl}
            if needed_sales:
                shffl = sorted(needed_sales.keys(), reverse=self.far)
                needed_sales = {k: needed_sales[k] for k in shffl}
        else:
            if needed_supplies:
                shffl = list(needed_supplies.keys())
                random.shuffle(shffl)
                needed_supplies = {k: needed_supplies[k] for k in shffl}
            if needed_sales:
                shffl = list(needed_sales.keys())
                random.shuffle(shffl)
                needed_sales = {k: needed_sales[k] for k in shffl}
        # initialize indicating that I do not need anything
        unneeded = None if not self.awi.allow_zero_quantity else (0, self.awi.current_step, 0)
        offers = dict(zip(partners, itertools.repeat(unneeded), strict=False))
        # loop over suppliers and consumers
        for plist, needs, mnp, mxp, mxq, price in (
            (
                suppliers,
                needed_supplies,
                mninp,
                mxinp,
                mxinq,
                self.buy_price,
            ),
            (
                consumers,
                needed_sales,
                mnoutp,
                mxoutp,
                mxoutq,
                self.sell_price,
            ),
        ):
            # if there are no good prices, just do nothing
            if mnp > mxp:
                continue
            # try to satisfy my future needs in order
            for t, q in needs.items():
                # if I have no partners, do nothing
                if not plist:
                    continue
                # distribute the needs over the partners
                d = distribute(
                    int(q),
                    len(plist),
                    mx=mxq,
                    concentrated=random.random() < self.future_concentration,
                    equal=random.random() > 0.5,
                    allow_zero=self.awi.allow_zero_quantity,
                )
                # find relative time to the end of simulation to estimate good prices
                # Notice that nearer times will entail higher concessions
                r = 1 - max(0, min(1, (t - c) / n))
                offers |= {plist[i]: (q, t, price(r, mnp, mxp, today=t == c)) for i, q in enumerate(d) if q > 0}
                plist = [p for p in plist if p not in offers]  # ordered
        return offers

    def is_supplier(self, negotiator_id):
        return negotiator_id in self.awi.my_suppliers

    def is_consumer(self, negotiator_id):
        return negotiator_id in self.awi.my_consumers

    def best_price(self, partner_id):
        """Best price for a negotiation today"""
        nmi = self.get_nmi(partner_id)
        if nmi is None:
            # Negotiation not active, return a reasonable default
            if self.is_consumer(partner_id):
                return self.awi.current_output_issues[UNIT_PRICE].max_value
            return self.awi.current_input_issues[UNIT_PRICE].min_value
        issue = nmi.issues[UNIT_PRICE]
        return issue.max_value if self.is_consumer(partner_id) else issue.min_value

    def good_price(self, partner_id, today: bool):
        """A good price to use"""
        nmi = self.get_nmi(partner_id)
        if nmi is None:
            return self.best_price(partner_id)
        mn = nmi.issues[UNIT_PRICE].min_value
        mx = nmi.issues[UNIT_PRICE].max_value
        if self.is_supplier(partner_id):
            return self.buy_price(nmi.state.relative_time, mn, mx, today=today)
        return self.sell_price(nmi.state.relative_time, mn, mx, today=today)

    def buy_price(self, t: float, mn: float, mx: float, today: bool) -> float:
        """Return a good price to buy at"""
        e = self.today_exp if today else self.future_exp
        return max(mn, min(mx, int(mn + (mx - mn) * (t**e) + 0.5)))

    def sell_price(self, t: float, mn: float, mx: float, today: bool) -> float:
        """Return a good price to sell at"""
        e = self.today_exp if today else self.future_exp
        if not today:
            mn = mn + self.fmin * (mx - mn)
        return max(mn, min(mx, int(0.5 + mx - (mx - mn) * (t**e))))

    def good2buy(self, p: float, t: float, mn, mx, today: bool):
        """Is p a good price to buy at?"""
        if not today:
            mx = mx - self.fmin * (mx - mn)
        return p - 0.0001 <= self.buy_price(t, mn, mx, today)

    def good2sell(self, p: float, t: float, mn, mx, today: bool):
        """Is p a good price to sell at?"""
        return p + 0.0001 >= self.sell_price(t, mn, mx, today)
