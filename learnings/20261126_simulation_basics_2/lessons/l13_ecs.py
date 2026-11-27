"""Lesson 13: ECS (entity component system), a storage pattern for many entities.

Entity    = only an id number.
Component = plain data, stored in one table per kind (position, velocity, health, poison).
System    = one function that runs over every entity that has the components it needs.

Run: uv run --no-project python learnings/20261126_simulation_basics_2/lessons/l13_ecs.py
"""
from typing import Any

# COMPONENT TABLES: entity id -> data
position: dict[int, list[float]] = {}
velocity: dict[int, list[float]] = {}
health: dict[int, float] = {}
poison: dict[int, float] = {}              # damage per tick
names: dict[int, str] = {}
next_id = 0


TABLES: dict[str, dict[int, Any]] = {"position": position, "velocity": velocity, "health": health, "poison": poison}


def spawn(name: str, **components: Any) -> int:
    global next_id
    eid, next_id = next_id, next_id + 1
    names[eid] = name
    for kind, value in components.items():
        TABLES[kind][eid] = value          # an entity is only the rows that carry its id
    return eid


spawn("tree", position=[3.0, 4.0])                                   # no velocity, no health
spawn("villager", position=[0.0, 0.0], velocity=[1.0, 0.5], health=10.0)
spawn("wolf", position=[9.0, 9.0], velocity=[-1.0, -1.0], health=8.0)
spawn("rock", position=[5.0, 5.0], health=50.0)                       # health, but it never moves


# SYSTEMS: each one needs only some components
def movement_system() -> None:
    for eid in position.keys() & velocity.keys():
        position[eid][0] += velocity[eid][0]
        position[eid][1] += velocity[eid][1]


def poison_system() -> None:
    for eid in health.keys() & poison.keys():
        health[eid] -= poison[eid]
        if health[eid] <= 0:
            print(f"   {names[eid]} dies")
            for table in (position, velocity, health, poison):
                table.pop(eid, None)


for tick in range(1, 6):
    if tick == 2:
        poison[2] = 3.0                    # the wolf gets poisoned: ADD A COMPONENT, no new class
        print("   (tick 2: wolf is poisoned)")
    movement_system()
    poison_system()
    alive = ", ".join(f"{names[e]}@{position[e][0]:.0f},{position[e][1]:.1f}" for e in sorted(position))
    print(f"tick {tick}: {alive}")
