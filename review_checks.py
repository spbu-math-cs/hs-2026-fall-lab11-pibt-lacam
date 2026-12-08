"""Small assertion checks for the implementation stages of PIBT and LaCAM."""

import numpy as np


def check_collision_table(Map, CATable, compute_cost_timesteps, get_neighbors_timestep):
    assert compute_cost_timesteps(0, 0, 0, 0) == 1, "Waiting must cost one timestep."
    assert compute_cost_timesteps(0, 0, 0, 1) == 1
    for target in ((1, 1), (0, 2)):
        try:
            compute_cost_timesteps(0, 0, *target)
        except ValueError:
            continue
        raise AssertionError(f"An illegal move to {target} must raise ValueError.")

    table = CATable()
    table.add_trajectory(0, [(0, 1), (0, 0), (1, 0)])
    assert not table.check_move(1, 0, 0, 0, 0), "Detect vertex conflicts."
    assert not table.check_move(0, 0, 0, 1, 0), "Detect agents swapping cells."
    assert table.check_move(1, 1, 0, 1, 0), "An agent may enter a vacated cell."
    assert not table.check_move(1, 1, 1, 0, 9), "Reserve the final cell indefinitely."
    assert not table.is_safe_to_finish(0, 0, 0), "Check future visits to the goal."
    assert not table.is_safe_to_finish(0, 0, 1), "Check occupancy on arrival."
    assert table.is_safe_to_finish(0, 0, 2)
    assert not table.is_safe_to_finish(1, 0, 9), "A reserved goal stays occupied."

    grid = Map(np.array([[0, 0], [1, 0]], dtype=np.int8))
    assert set(get_neighbors_timestep(0, 0, 0, grid, CATable())) == {(0, 0), (0, 1)}
    assert not get_neighbors_timestep(0, 0, 0, grid, table)
    print("Collision table assertion checks passed.")


def _check_timed_path(result, expected_path):
    assert isinstance(result, tuple) and len(result) == 6
    found, current, steps, tree_size, opened, expanded = result
    assert found is True and current is not None
    assert isinstance(steps, int) and steps >= 0
    assert isinstance(tree_size, int) and tree_size >= 1
    assert opened is not None and expanded is not None
    for timestep in range(len(expected_path) - 1, -1, -1):
        assert current is not None, "The parent chain ends before the start."
        assert (current.i, current.j) == expected_path[timestep]
        assert current.g == timestep, "A node's g-value must equal its arrival time."
        current = current.parent
    assert current is None, "The start node must have no parent."


def check_astar_timesteps(Map, Node, CATable, manhattan_distance, SearchTreePQD, astar):
    assert Node(0, 0, g=0) != Node(0, 0, g=1), "Time is part of the search state."
    assert manhattan_distance(0, 0, 0, 0) == 0
    assert manhattan_distance(1, 2, 4, 6) == 7
    assert manhattan_distance(4, 6, 1, 2) == 7

    def run(grid, table, start, goal, budget=50):
        return astar(grid, table, *start, *goal, budget, manhattan_distance, SearchTreePQD)

    empty = Map(np.zeros((2, 3), dtype=np.int8))
    _check_timed_path(run(empty, CATable(), (0, 0), (0, 0)), [(0, 0)])
    _check_timed_path(
        run(empty, CATable(), (0, 0), (0, 2)), [(0, 0), (0, 1), (0, 2)]
    )

    corridor = Map(np.array([[0, 0, 0], [1, 0, 1]], dtype=np.int8))
    table = CATable()
    table.add_trajectory(0, [(1, 1), (0, 1), (1, 1)])
    _check_timed_path(
        run(corridor, table, (0, 0), (0, 2)), [(0, 0), (0, 0), (0, 1), (0, 2)]
    )
    result = run(empty, table, (0, 1), (0, 1))
    found, end, *_ = result
    assert found is True and end.g == 2, "The agent must leave and return to its goal."
    assert (end.i, end.j) == (0, 1)

    for grid, reservations, start, goal in (
        (empty, table, (0, 0), (1, 1)),
        (corridor, CATable(), (0, 0), (1, 0)),
        (empty, CATable(), (0, 0), (0, 2)),
    ):
        result = run(grid, reservations, start, goal, budget=1)
        assert len(result) == 6 and result[0] is False and result[1] is None
    assert run(empty, table, (1, 1), (0, 0))[0] is False, "Check the start at t = 0."
    print("Space-time A* assertion checks passed.")


def check_prioritized_planning(Map, manhattan_distance, prioritized_planning):
    starts = [(0, 0), (0, 1)]
    goals = [(0, 1), (0, 0)]

    def run(grid, starts, goals, order):
        return prioritized_planning(
            grid, starts, goals, 30, manhattan_distance, lambda *_: order
        )

    grid = Map(np.zeros((2, 2), dtype=np.int8))
    for first, second in ((0, 1), (1, 0)):
        result = run(grid, starts, goals, [first, second])
        assert isinstance(result, tuple) and len(result) == 5
        found, paths, steps, makespan, flowtime = result
        assert found is True and len(paths) == 2
        assert list(paths[first]) == [starts[first], goals[first]]
        assert list(paths[second]) == [
            starts[second],
            (1, starts[second][1]),
            (1, goals[second][1]),
            goals[second],
        ], "Reserve earlier paths and return paths in agent-ID order."
        assert isinstance(steps, int) and steps > 0
        assert (makespan, flowtime) == (3, 4)

    corridor = Map(np.zeros((1, 2), dtype=np.int8))
    assert run(corridor, starts, goals, [0, 1]) == (False, None, None, None, None)

    junction = Map(np.array([[0, 0, 0], [1, 0, 1]], dtype=np.int8))
    starts = [(1, 1), (0, 0)]
    goals = [(0, 1), (0, 2)]
    assert run(junction, starts, goals, [0, 1]) == (False, None, None, None, None)
    found, paths, _, makespan, flowtime = run(junction, starts, goals, [1, 0])
    assert found is True, "Planning through the junction first makes both paths possible."
    assert list(paths[0]) == [(1, 1), (1, 1), (0, 1)]
    assert (makespan, flowtime) == (2, 4)
    print("Prioritized planning assertion checks passed.")


def check_pibt_step(Map, goal_distances, pibt_step):
    grid = Map(np.zeros((1, 3), dtype=np.int8))
    current = ((0, 0), (0, 1))
    goals = ((0, 1), (0, 2))
    distances = goal_distances(grid, goals)
    assert pibt_step(grid, current, distances, [0, 1]) == goals, "Move the blocking agent first."

    blocked = Map(np.zeros((1, 2), dtype=np.int8))
    distances = goal_distances(blocked, current[::-1])
    assert pibt_step(blocked, current, distances, [0, 1]) == current, "Backtrack from a blocked swap."
    assert pibt_step(blocked, current, distances, [0, 1], ((0, current[1]),)) is None
    assert pibt_step(blocked, current, distances, [0, 1], ((0, current[1]), (1, current[0]))) is None

    square = Map(np.zeros((2, 2), dtype=np.int8))
    current = ((0, 0), (0, 1), (1, 1), (1, 0))
    goals = current[1:] + current[:1]
    distances = goal_distances(square, goals)
    order = list(range(len(current)))
    assert pibt_step(square, current, distances, order) == goals, "Allow a joint rotation."
    assert pibt_step(square, current, distances, order, tuple(enumerate(goals))) == goals
    assert pibt_step(square, current, distances, order, ((0, (1, 1)),)) is None
    assert pibt_step(square, current, distances, order, ((0, (0, 1)), (1, (0, 1)))) is None
    guided = pibt_step(square, current, distances, order, ((0, current[0]),))
    assert guided is not None and guided[0] == current[0], "Keep the forced wait."
    print("PIBT move assertion checks passed.")


def check_pibt(Map, check_paths, pibt):
    grid = Map(np.zeros((1, 3), dtype=np.int8))
    starts = [(0, 0), (0, 1)]
    goals = [(0, 1), (0, 2)]
    assert pibt(grid, starts, starts, 0) == (True, [[cell] for cell in starts], 0, 0, 0)
    assert pibt(grid, starts, goals, 0) == (False, None, None, None, None)
    result = pibt(grid, starts, goals, 1)
    assert type(result) is tuple and len(result) == 5
    found, paths, steps, makespan, flowtime = result
    assert found and check_paths(grid, starts, goals, paths)
    assert (steps, makespan, flowtime) == (1, 1, 2)

    detour = Map(np.array([[0, 1, 0], [0, 0, 0]], dtype=np.int8))
    found, paths, steps, makespan, flowtime = pibt(detour, [(0, 0)], [(0, 2)], 4)
    assert found and check_paths(detour, [(0, 0)], [(0, 2)], paths)
    assert (steps, makespan, flowtime) == (4, 4, 4)
    print("PIBT rollout assertion checks passed.")


def check_lacam(Map, check_paths, lacam, pibt):
    hall = Map(np.zeros((1, 2), dtype=np.int8))
    starts = [(0, 0), (0, 1)]
    assert lacam(hall, starts, starts, 0) == (True, [[cell] for cell in starts], 0, 0, 0)
    assert lacam(hall, starts, starts[::-1]) == (False, None, None, None, None)
    assert lacam(hall, [(0, 0)], [(0, 1)], 1) == (True, [[(0, 0), (0, 1)]], 1, 1, 1)

    pocket = Map(np.array([[0, 0, 0], [1, 0, 1]], dtype=np.int8))
    goals = [(0, 2), (0, 0)]
    assert pibt(pocket, starts, goals, 25)[0] is False, "The greedy rollout stalls here."
    assert lacam(pocket, starts, goals, 1) == (False, None, None, None, None)
    result = lacam(pocket, starts, goals, 100)
    assert type(result) is tuple and len(result) == 5
    found, paths, steps, makespan, flowtime = result
    assert found and check_paths(pocket, starts, goals, paths), "Explore an alternative using the side pocket."
    assert 1 < steps <= 100
    assert makespan == max(len(path) - 1 for path in paths)
    assert flowtime == sum(len(path) - 1 for path in paths)
    assert all(len(path) == 1 or path[-1] != path[-2] for path in paths), "Trim trailing waits."
    print("LaCAM assertion checks passed.")
