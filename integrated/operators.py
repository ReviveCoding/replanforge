"""Explicit worker ownership on top of the versioned shop's physical transitions."""

from dataclasses import dataclass
import math
from types import SimpleNamespace
from shop_dispatch import Shop, EPS, INF
from worker_rule import last_worker_choice
from .models import mobility_gain, qualification, residual_support
from .shipment import conditional_target_benefit


@dataclass
class Worker:
    phase: str = "free"
    home: int | None = None
    dest: int | None = None
    visit: int | None = None
    until: float = math.inf

    def machine(self):
        if self.phase == "home":
            return self.home
        if self.phase == "loan":
            return self.dest
        return None


class MobilityShop(Shop):
    def __init__(self, scene, config, dispatch="static", movement="retain", matrix=None, protocol="v2"):
        super().__init__(scene, "resources", shop_protocol=protocol)
        self.cfg = config
        self.workers = [Worker(), Worker()]
        self.matrix = qualification(matrix if matrix is not None else [[1] * 3, [1] * 3])
        self.movement = movement
        self.dispatch_name = dispatch
        self.repair_start = {}
        self.labor_events = []
        self.loan_offers = []
        self.speed_edges = set()

    def change(self, i, phase, **fields):
        w = self.workers[i]
        old = w.phase
        w.phase = phase
        for k, v in fields.items():
            setattr(w, k, v)
        self.labor_events.append(
            dict(time=self.now, worker=i, previous=old, phase=phase, home=w.home, dest=w.dest, visit=w.visit)
        )

    def rate(self, i, m):
        return self.cfg["skill_speed"] if (i, m) in self.speed_edges else 1.0

    def productive(self):
        return {
            m: i
            for i, w in enumerate(self.workers)
            if (m := w.machine()) is not None and not self.machines[m].down
        }

    def next_event(self):
        times = [self.next_delivery, self.packed_at] + [w.until for w in self.workers]
        if self.next_job < self.n:
            times.append(self.scenario.jobs[self.next_job].release)
        if self.ready and not self.pack:
            times.append(max(self.now, self.ready[0][1] + 1.5))
        productive = self.productive()
        for m, a in enumerate(self.machines):
            if a.down:
                times.append(a.repair_at)
            elif m in productive:
                times.extend(
                    [
                        self.now + self.physical_lag(m) / self.rate(productive[m], m),
                        self.now + max(0.0, self.scenario.life[m][a.cycle] - a.age),
                    ]
                )
        return min(times)

    def advance(self, t):
        if t < self.now - EPS:
            raise ValueError("Clock reversal")
        dt = max(0.0, t - self.now)
        self.stats["external_buffer_job_seconds"] += dt * len(self.held)
        for i, w in enumerate(self.workers):
            if w.phase in ("outbound", "returning"):
                self.stats["travel_handoff_s"] += dt
            if w.home is not None and w.phase != "home" and not self.machines[w.home].down:
                self.stats["return_wait_s"] += dt
        for m, i in self.productive().items():
            a = self.machines[m]
            work = dt * self.rate(i, m)
            a.service += work
            a.age += dt
            self.work[a.active] = self.work.get(a.active, 0.0) + work
            if self.workers[i].phase == "loan":
                self.stats["substitute_work"] += work
        for m, a in enumerate(self.machines):
            if a.down or a.active is not None or not a.queue:
                continue
            if not self.material[self.parent_id(a.queue[0]) % 3]:
                self.stats["material_wait_machine_seconds"] += dt
            if not any(w.phase == "free" and self.matrix[i][m] for i, w in enumerate(self.workers)):
                self.stats["labor_wait_machine_seconds"] += dt
        self.now = t

    def log(self, kind, **fields):
        super().log(kind, **fields)
        m = fields.get("machine")
        if kind == "fail":
            self.repair_start[m] = self.now
        elif kind == "repair":
            self.repair_start.pop(m)
            if fields["resumed"] is not None and m not in self.productive():
                self.events[-1]["resumed"] = None
        elif kind == "finish":
            i = next(i for i, w in enumerate(self.workers) if w.machine() == m)
            if self.workers[i].phase == "loan":
                self.return_worker(i)
            else:
                self.change(i, "free", home=None, visit=None)

    def return_worker(self, i):
        self.change(i, "returning", until=self.now + self.cfg["round_trip_s"] / 2)

    def available(self, m):
        a = self.machines[m]
        return (
            not a.down and a.active is None and a.queue and self.material[self.parent_id(a.queue[0]) % 3] > 0
        )

    def choose(self, ms, last):
        choices = [(self.jobs[self.machines[m].queue[0]].release, m) for m in ms]
        orig = min(choices)[1]
        if not last or self.dispatch_name == "static":
            return orig
        # The registered rule reads active slots only to count free workers.
        view = SimpleNamespace(
            jobs=self.jobs,
            machines=self.machines,
            worker_limit=1 + sum(a.active is not None for a in self.machines),
        )
        return last_worker_choice(view, choices, orig)

    def start_visit(self, i, m, loan):
        a = self.machines[m]
        if not self.matrix[i][m] or not self.available(m):
            raise ValueError("Infeasible start")
        j = a.queue.pop(0)
        if j in self.started:
            raise ValueError("Duplicate start")
        kind = self.parent_id(j) % 3
        self.material[kind] -= 1
        self.stats["material_consumed"] += 1
        a.active, a.service = j, 0.0
        self.started[j] = (self.now, m)
        if loan:
            self.change(i, "loan", until=INF, visit=j)
        else:
            self.change(i, "home", home=m, until=INF, visit=j)
        self.log("start", job=j, machine=m, material=kind)
        self.fill_buffers()

    def settle_travel(self):
        for i, w in enumerate(self.workers):
            if w.until > self.now + EPS:
                continue
            if w.phase == "outbound":
                m = w.dest
                if self.machines[w.home].down and self.available(m) and self.machines[m].queue[0] == w.visit:
                    self.start_visit(i, m, True)
                else:
                    self.return_worker(i)
            if w.phase == "returning" and w.until <= self.now + EPS:
                self.change(i, "home", dest=None, visit=self.machines[w.home].active, until=INF)

    def dispatch(self):
        self.fill_buffers()
        self.settle_travel()
        reserved = {w.dest for w in self.workers if w.phase == "outbound"}
        while True:
            free = [i for i, w in enumerate(self.workers) if w.phase == "free"]
            ms = [
                m
                for m in range(3)
                if m not in reserved and self.available(m) and any(self.matrix[i][m] for i in free)
            ]
            if not ms:
                break
            original = min(ms, key=lambda m: (self.jobs[self.machines[m].queue[0]].release, m))
            m = self.choose(ms, len(free) == 1)
            if m != original:
                self.dispatch_changes.append(
                    dict(
                        time=self.now,
                        previous_machine=original,
                        chosen_machine=m,
                        previous_job=self.machines[original].queue[0],
                        chosen_job=self.machines[m].queue[0],
                    )
                )
            self.start_visit(next(i for i in free if self.matrix[i][m]), m, False)
        if self.movement != "retain" and not self.cfg["dedicated_repair"]:
            for i, w in enumerate(self.workers):
                if w.phase != "home" or not self.machines[w.home].down:
                    continue
                ms = [m for m in range(3) if m not in reserved and self.matrix[i][m] and self.available(m)]
                if not ms:
                    continue
                m = self.choose(ms, True)
                job = self.jobs[self.machines[m].queue[0]]
                home = self.jobs[self.machines[w.home].active]
                away = self.cfg["round_trip_s"] + job.times[m] / self.rate(i, m)
                # All terms use only admitted orders, nominal times and elapsed repair.
                elapsed = self.now - self.repair_start[w.home]
                parent = self.parent_id(job.id)
                outbound = self.cfg["round_trip_s"] / 2
                nominal_end = self.now + job.times[m] / self.rate(i, m)
                busy = self.packed_at if self.pack else self.now
                benefit = conditional_target_benefit(
                    self.jobs[parent], self.ready, self.now, busy, nominal_end, outbound,
                    residual_support(elapsed, self.cfg["repair_bounds"]),
                )
                obs = dict(
                    repair_age=elapsed,
                    outbound_s=outbound,
                    away=away,
                    packing_wait=max(0.0, self.now - self.ready[0][1]) if self.ready else 0.0,
                    qualified=int(self.matrix[i][m]),
                    rework=int(job.id != self.parent_id(job.id)),
                    target_benefit=benefit,
                    home_cost_per_s=0.05 + home.weight * int(self.now + away >= home.due),
                )
                gain = mobility_gain(obs, self.cfg["repair_bounds"], self.cfg["mobility_residual"])
                take = self.movement == "eligible" or gain > 0
                self.loan_offers.append(
                    dict(time=self.now, worker=i, dest=m, observed=obs, gain=gain, take=take)
                )
                if take:
                    reserved.add(m)
                    self.change(
                        i, "outbound", dest=m, visit=job.id, until=self.now + self.cfg["round_trip_s"] / 2
                    )
            self.settle_travel()
        self.pack_if_ready()

    def check(self):
        owned = list(self.finished) + list(self.held)
        for m, a in enumerate(self.machines):
            if a.active is not None:
                assert self.started[a.active][1] == m and a.active not in self.finished
                owned.append(a.active)
            assert len(a.queue) <= self.buffer_limit and not (a.down and a.queue)
            assert all(j not in self.started and self.jobs[j].times[m] > 0 for j in a.queue)
            owned.extend(a.queue)
        assert len(owned) == len(set(owned)) and set(owned) == self.jobs.keys()
        assert all(0 <= s <= 4 for s in self.material)
        claims = []
        for i, w in enumerate(self.workers):
            assert w.phase in ("free", "home", "outbound", "loan", "returning")
            if w.phase == "free":
                assert w.home is None and w.dest is None and w.visit is None and w.until == INF
                continue
            assert self.matrix[i][w.home] and self.machines[w.home].active is not None
            claims.append(w.home)
            if w.phase == "home":
                assert w.dest is None and w.visit == self.machines[w.home].active and w.until == INF
            if w.phase in ("loan", "outbound", "returning"):
                assert w.home != w.dest and self.matrix[i][w.dest]
            if w.phase == "loan":
                assert self.machines[w.dest].active == w.visit
                claims.append(w.dest)
        active = [m for m, a in enumerate(self.machines) if a.active is not None]
        assert sorted(claims) == active
        reserved = [w.dest for w in self.workers if w.phase == "outbound"]
        assert len(reserved) == len(set(reserved)) and not set(reserved).intersection(active)
        self.checks += 1
