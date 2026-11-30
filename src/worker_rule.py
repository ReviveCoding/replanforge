"""Choose among the runnable machine heads already filtered by the G7 shop."""

TOLERANCE = 1e-8


def last_worker_choice(plant, choices, original):
    if len(choices) < 2:
        return original
    assigned = sum(machine.active is not None for machine in plant.machines)
    if plant.worker_limit - assigned != 1:
        return original
    picked = plant.jobs[plant.machines[original].queue[0]]
    if picked.weight == 4:
        return original
    eligible = []
    for release, machine in choices:
        other = plant.jobs[plant.machines[machine].queue[0]]
        duration = other.times[machine]
        if (other.weight == 4 and other.due < picked.due - TOLERANCE
                and duration <= picked.times[original] + TOLERANCE):
            eligible.append((other.due, duration, release, machine))
    return min(eligible)[-1] if eligible else original
