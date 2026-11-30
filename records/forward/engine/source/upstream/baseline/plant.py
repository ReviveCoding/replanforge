"""Three parallel machines. Time and productive exposure are in seconds."""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

CFG = json.loads(Path(__file__).with_name("protocol.json").read_text())
N = CFG["machines"]
EPS = 1e-8
INF = float("inf")


@dataclass(frozen=True)
class Job:
    id: int
    release: float
    due: float
    weight: int
    times: tuple  # 0 means ineligible; each nonzero entry is the standard cycle time.


@dataclass
class Scenario:
    load: str
    seed: int
    jobs: list[Job]
    life: list[list[float]]
    repair: list[list[float]]

    def export(self):
        return asdict(self)


def generate(load, seed):
    salt = 100_000 if load == "heavy" else 0
    arrivals = random.Random(1_000_000 + salt + seed)
    types = random.Random(2_000_000 + salt + seed)
    release_times = [0.] * CFG["initial_jobs"][load]
    t = 0.
    while True:
        t += arrivals.expovariate(CFG["arrival_rate_per_s"][load])
        if t > CFG["arrival_end_s"]:
            break
        release_times.append(t)
    jobs = []
    for j, r in enumerate(release_times):
        pair = types.choice([(0, 1), (0, 2), (1, 2), (0, 1, 2)])
        base = types.uniform(1.35, 2.8)
        times = tuple(round(base * types.uniform(.80, 1.32), 5) if m in pair else 0. for m in range(N))
        w = types.choices([1, 2, 4], weights=[5, 3, 2])[0]
        due = r + min(p for p in times if p) * types.uniform(1.25, 3.1) + types.uniform(.2, 2.)
        jobs.append(Job(j, r, due, w, times))
    life, repair = [], []
    for m in range(N):
        wear = random.Random(3_000_000 + salt + 8 * seed + m)
        fix = random.Random(4_000_000 + salt + 8 * seed + m)
        life.append([wear.uniform(4., 11.)] + [wear.uniform(8., 17.) for _ in range(15)])
        repair.append([fix.uniform(1.5, 4.8) for _ in range(16)])
    return Scenario(load, seed, jobs, life, repair)


@dataclass
class Machine:
    queue: list[int] = field(default_factory=list)
    active: int | None = None  # remains bound if interrupted
    service: float = 0.
    down: bool = False
    repair_at: float = INF
    age: float = 0.  # productive time since last repair
    cycle: int = 0


@dataclass
class View:
    time: float
    jobs: dict[int, Job]
    queues: list[list[int]]
    up: list[bool]
    release_lag: list[float]  # standard cycle time minus observed work; up machines only
    disturbed: set[int]


def positions(queues):
    return {j: (m, k) for m, q in enumerate(queues) for k, j in enumerate(q)}


def score(view, queues):
    total = 0.
    for m, q in enumerate(queues):
        end = view.time + view.release_lag[m]
        for j in q:
            job = view.jobs[j]
            end += job.times[m]
            total += job.weight * max(0., end - job.due) + CFG["flow_cost"] * (end - view.time)
    return total


def scope_jobs(view, scope):
    pos = positions(view.queues)
    if scope == "minimal":
        return set()
    if scope == "full":
        return set(pos)
    if scope != "affected":
        raise ValueError(scope)
    selected = set()
    for j in view.disturbed & pos.keys():
        m, k = pos[j]
        selected.update(view.queues[m][max(0, k - 1):k + 2])
    return selected


class Plant:
    def __init__(self, scenario):
        self.scenario = scenario
        self.machines = [Machine() for _ in range(N)]
        self.now = 0.
        self.next_job = 0
        self.jobs = {}
        self.held = set()
        self.disturbed = set()
        self.started = {}
        self.finished = {}
        self.work = {}
        self.events = []
        self.checks = 0
        self.repair_attempts = 0
        self.repair_moves = 0

    def log(self, kind, **entries):
        self.events.append(dict(time=self.now, kind=kind, **entries))

    def lag(self, m):
        a = self.machines[m]
        if a.active is None or a.down:
            return 0.
        return max(0., self.jobs[a.active].times[m] - a.service)

    def view(self):
        queues = [list(a.queue) for a in self.machines]
        waiting = {j: self.jobs[j] for q in queues for j in q}
        return View(self.now, waiting, queues, [not a.down for a in self.machines],
                    [self.lag(m) for m in range(N)], self.disturbed.copy())

    def place(self, j, source=None):
        job = self.jobs[j]
        eligible = [m for m, a in enumerate(self.machines) if not a.down and job.times[m] > 0]
        if eligible:
            def finish(m):
                return self.lag(m) + sum(self.jobs[k].times[m] for k in self.machines[m].queue) + job.times[m]
            dest = min(eligible, key=lambda m: (finish(m), m))
            self.machines[dest].queue.append(j)
        else:
            dest = None
            self.held.add(j)
        self.disturbed.add(j)
        if source is not None:
            self.repair_attempts += 1
            if source != "hold" or dest is not None:
                self.repair_moves += 1
        self.log("place", job=j, source=source, dest=dest)

    def dispatch(self):
        for m, a in enumerate(self.machines):
            if a.down or a.active is not None or not a.queue:
                continue
            j = a.queue.pop(0)
            if j in self.started:
                raise AssertionError("second start")
            a.active, a.service = j, 0.
            self.started[j] = (self.now, m)
            self.log("start", job=j, machine=m)

    def next_event(self):
        sc = self.scenario
        times = [sc.jobs[self.next_job].release] if self.next_job < len(sc.jobs) else []
        for m, a in enumerate(self.machines):
            if a.down:
                times.append(a.repair_at)
            elif a.active is not None:
                times.extend([self.now + self.lag(m), self.now + max(0., sc.life[m][a.cycle] - a.age)])
        return min(times, default=INF)

    def advance(self, t):
        if t < self.now - EPS:
            raise AssertionError("clock reversed")
        dt = max(0., t - self.now)
        for a in self.machines:
            if a.active is not None and not a.down:
                a.age += dt
                a.service += dt
                self.work[a.active] = self.work.get(a.active, 0.) + dt
        self.now = t

    def physical(self):
        sc = self.scenario
        # At a tie: complete service, register failures, finish repairs, admit, route, dispatch.
        reroute = []
        repaired = False
        for m, a in enumerate(self.machines):
            if a.down:
                continue
            if a.active is not None and self.lag(m) <= EPS:
                j = a.active
                self.finished[j] = self.now
                a.active, a.service = None, 0.
                self.log("finish", job=j, machine=m)
            if a.age >= sc.life[m][a.cycle] - EPS:
                a.down = True
                a.repair_at = self.now + sc.repair[m][a.cycle]
                invalid = a.queue[:]
                self.log("fail", machine=m, cycle=a.cycle, job=a.active, invalid_queue=invalid,
                         productive_age=a.age, constraint="unavailable_machine")
                reroute.extend((j, m) for j in invalid)
                a.queue.clear()
        for m, a in enumerate(self.machines):
            if a.down and a.repair_at <= self.now + EPS:
                a.down, a.repair_at, a.age = False, INF, 0.
                a.cycle += 1
                self.log("repair", machine=m, resumed=a.active)
                repaired = True
        for j, m in reroute:
            self.place(j, source=m)
        if repaired:
            held = sorted(self.held)
            self.held.clear()
            for j in held:
                self.place(j, source="hold")
        while self.next_job < len(sc.jobs) and sc.jobs[self.next_job].release <= self.now + EPS:
            job = sc.jobs[self.next_job]
            self.next_job += 1
            self.jobs[job.id] = job
            self.log("arrival", job=job.id)
            self.place(job.id)
        self.dispatch()
        self.check()

    def check(self):
        seen = list(self.finished) + list(self.held)
        for m, a in enumerate(self.machines):
            assert not (a.down and a.queue)
            if a.active is not None:
                assert self.started[a.active][1] == m and a.active not in self.finished
                seen.append(a.active)
            assert all(self.jobs[j].times[m] > 0 and j not in self.started for j in a.queue)
            seen.extend(a.queue)
        for j in self.held:
            assert all(a.down or self.jobs[j].times[m] == 0 for m, a in enumerate(self.machines))
        assert len(seen) == len(set(seen)) and set(seen) == self.jobs.keys()
        self.checks += 1
