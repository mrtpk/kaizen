"""Lesson 11: a finite state machine, the method of Age of Empires units.

Run: uv run --no-project python learnings/20261126_simulation_basics_2/lessons/l11_state_machine.py
"""
TREE, CAMP = 5, 0              # positions on a 1-D line
state = "WALK_TO_TREE"         # the villager's STATE
pos = CAMP
carry = 0.0
stockpile = 0.0

for tick in range(30):
    if state == "WALK_TO_TREE":
        pos += 1
        if pos == TREE:
            state = "CHOP"             # TRANSITION
    elif state == "CHOP":
        carry += 2.5
        if carry >= 10:
            state = "WALK_TO_CAMP"
    elif state == "WALK_TO_CAMP":
        pos -= 1
        if pos == CAMP:
            state = "DROP"
    elif state == "DROP":
        stockpile += carry
        carry = 0.0
        state = "WALK_TO_TREE"
    print(f"tick {tick:2}: {state:13} pos={pos} carry={carry:4} wood={stockpile}")
