import heapq

def state_check(state):
    """Check the format of state, and return corresponding goal state.
    Do NOT edit this function."""
    non_zero_numbers = [n for n in state if n != 0]
    num_tiles = len(non_zero_numbers)
    if num_tiles == 0:
        raise ValueError('At least one number is not zero.')
    elif num_tiles > 9:
        raise ValueError('At most nine numbers in the state.')
    matched_seq = list(range(1, num_tiles + 1))
    if len(state) != 9 or not all(isinstance(n, int) for n in state):
        raise ValueError('State must be a list contain 9 integers.')
    elif not all(0 <= n <= 9 for n in state):
        raise ValueError('The number in state must be within [0,9].')
    elif len(set(non_zero_numbers)) != len(non_zero_numbers):
        raise ValueError('State can not have repeated numbers, except 0.')
    elif sorted(non_zero_numbers) != matched_seq:
        raise ValueError('For puzzles with X tiles, the non-zero numbers must be within [1,X], '
                         'and there will be 9-X grids labeled as 0.')
    goal_state = matched_seq
    for _ in range(9 - num_tiles):
        goal_state.append(0)
    return tuple(goal_state)


def get_manhattan_distance(from_state, to_state):
    """
    INPUT:
        Two states (The first one is current state, and the second one is goal state)
    RETURNS:
        A scalar that is the sum of Manhattan distances for all tiles.
    """
    distance = 0
    for i, tile in enumerate(from_state):
        if tile == 0:
            continue  # Ignore empty tiles
        goal_index = to_state.index(tile)
        distance += abs(i // 3 - goal_index // 3) + abs(i % 3 - goal_index % 3)
    return distance

def get_succ(state):
    """
    INPUT:
        A state (list of length 9)
    RETURNS:
        A list of all the valid successors in the puzzle (sorted in ascending order).
    """
    succ_states = []
    directions = [(-1, 0, -3), (1, 0, 3), (0, -1, -1), (0, 1, 1)]  # (row_change, col_change, index_change)
    side_length = 3

    # Find the empty tile positions
    empty_indices = [i for i, tile in enumerate(state) if tile == 0]

    for empty_index in empty_indices:
        row, col = divmod(empty_index, side_length)
        for row_change, col_change, index_change in directions:
            new_row, new_col = row + row_change, col + col_change
            if 0 <= new_row < side_length and 0 <= new_col < side_length:
                new_index = empty_index + index_change
                # Create a new state by swapping
                new_state = state[:]
                new_state[empty_index], new_state[new_index] = new_state[new_index], new_state[empty_index]
                # Check if the new state is the same as the current state
                if new_state != state and new_state not in succ_states:
                    succ_states.append(new_state)

    return sorted(succ_states)

def print_succ(state):
    """
    INPUT:
        A state (list of length 9)
    WHAT IT DOES:
        Prints the list of all the valid successors in the puzzle.
    """
    goal_state = state_check(state)  # Validate and get the goal state
    succ_states = get_succ(state)
    for succ_state in succ_states:
        print(succ_state, "h={}".format(get_manhattan_distance(succ_state, goal_state)))


def solve(state, goal_state=None):
    """
    INPUT:
        An initial state (list of length 9)
    WHAT IT DOES:
        Prints a path of configurations from the initial state to the goal state, along with
        h values, number of moves, and max queue number.
    """
    # Validate the initial state and get the goal state
    goal_state = state_check(state) if goal_state is None else tuple(goal_state)

    # Priority queue initialization (min-heap)
    pq = []
    visited = set()
    parents = {}
    max_length = 0

    # Initial state information
    g = 0
    h = get_manhattan_distance(state, goal_state)
    heapq.heappush(pq, (g + h, state, g))
    parents[tuple(state)] = None

    # Main loop
    while pq:
        max_length = max(max_length, len(pq))
        _, current_state, g = heapq.heappop(pq)

        # Convert to tuple for consistent comparisons
        current_state_tuple = tuple(current_state)

        # If already visited, skip
        if current_state_tuple in visited:
            continue

        # Mark the current state as visited
        visited.add(current_state_tuple)

        # Check if goal state is reached
        if current_state_tuple == goal_state:
            # Backtrack to reconstruct the path
            path = []
            while current_state_tuple is not None:
                h = get_manhattan_distance(current_state_tuple, goal_state)
                path.append((list(current_state_tuple), h, g))
                current_state_tuple = parents[current_state_tuple]
                g -= 1
            path.reverse()

            # Print solution path
            print(True)
            for state_info in path:
                print(state_info[0], f"h={state_info[1]}", f"moves: {state_info[2]}")
            print(f"Max queue length: {max_length}")
            return

        # Generate successors and add to the priority queue
        for succ in get_succ(current_state):
            succ_tuple = tuple(succ)
            if succ_tuple not in visited:
                succ_g = g + 1
                succ_h = get_manhattan_distance(succ, goal_state)
                heapq.heappush(pq, (succ_g + succ_h, succ, succ_g))
                # Update parent mapping only if not visited
                if succ_tuple not in parents:
                    parents[succ_tuple] = current_state_tuple

    # If no solution is found
    print(False)

if __name__ == "__main__":
    """
    Feel free to write your own test code here to examine the correctness of your functions.
    Note that this part will not be graded.
    """
    print_succ([2,5,1,4,0,6,7,0,3])
    print()
    solve([4,3,0,5,1,6,7,2,0])
    print()