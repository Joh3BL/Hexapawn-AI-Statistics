# This is a file containing code about Hexapawn AI, a project from IES
# It can generate data about how the AI will train and store it in a file
# for hexapawn_graphs to the use.
import copy
import random
import json
import os
import pprint
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from tqdm import tqdm

""" Example:
matchboxes = {
    "1A": [{"state": ..., "weight": 5}, {"state": ..., "weight": 2}],
    "2A": [{"state": ..., "weight": 2}, {"state": ..., "weight": 4}, {"state": ..., "weight": 5}],
    ...
} """

matchboxes  = {}
matchboxes2 = {}
count_matchboxes_at_depths  = {}
count_matchboxes_at_depths2 = {}
boardstate_to_matchbox  = {}
boardstate_to_matchbox2 = {}
starting_state = [
    [1, 1, 1],      # 1 means white (human (or in this case, computer algorithm))
    [0, 0, 0],      # 0 means empty
    [2, 2, 2]       # 2 means black (AI using matchboxes, semi-random that trains)
]
# General tweaks
weights = 1
break_after_unbeatable_plus_fifty = False

# Human playstyle tweaks
chance_for_deadly_move = 0.5
chance_for_scared_move = 0.1

# Summarizing tweaks
window = 10

"""
RmfeL.:             Remove (1 bead) for each loss
RmfeLaRmfeW.:       Remove (4 beads) for each loss and 
                    remove (1 bead, at least 1 left) for each win.
RmfeLaAfeW.:        Remove (2 beads) for each loss and 
                    add (1 bead) for each win.
BackpropMajority.:  Always choose the move with the highest weight, change 
                    the weights backwards depending on how if it won or lost.

(Lose):             Wins and losses are swapped, so it's training to lose
(AgainstAI):        Instead of training against a random human, it's training
                    against a copy of itself trying to do the same thing.
"""
training_method = "RmfeL."

# True if the AI is being trained to lose. Everything that scores the AI
# (has_anybody_won, the unbeatable check, point in play_game) then sees a
# swapped result, while the opponent and the board rules stay exactly the same.
LOSE_MODE = "(Lose)" in training_method
AGAINST_AI_MODE = "(AgainstAI)" in training_method

def append_state_to_file(state, i=""):
    with open("log_hexapawn.txt", "a") as f:
        f.write(str(i)+"\n")
        f.write(f"[{state[0]}\n {state[1]}\n {state[2]}]\n\n")

def _format(obj, indent=2, level=0, max_width=100):
    flat = json.dumps(obj, ensure_ascii=False, sort_keys=False)
    if len(flat) + indent * level <= max_width:
        return flat  # fits on one line

    pad = " " * (indent * (level + 1))
    end = " " * (indent * level)

    if isinstance(obj, dict):
        items = [
            f"{pad}{json.dumps(k, ensure_ascii=False)}: "
            f"{_format(v, indent, level + 1, max_width)}"
            for k, v in sorted(obj.items())
        ]
        return "{\n" + ",\n".join(items) + "\n" + end + "}"

    if isinstance(obj, list):
        items = [pad + _format(v, indent, level + 1, max_width) for v in obj]
        return "[\n" + ",\n".join(items) + "\n" + end + "]"

    return flat

def store_game_results(results, final_matchboxes):
    with open("game_results.json", "w", encoding="utf-8") as f:
        f.write("{\"results\": ")
        f.write(_format(results))
        f.write(",\n\n\"matchboxes\": ")
        f.write(_format(final_matchboxes))
        f.write("\n}\n")

def get_default_file_name(n_sessions, n_games):
    folder = Path("data") / training_method
    folder.mkdir(parents=True, exist_ok=True)
    if len(starting_state) == 3 and len(starting_state[0]) == 3:  # 3x3 board
        return folder / f"{weights}w_{n_sessions}s_{n_games}g"
    else:
        return folder / f"{len(starting_state)}x{len(starting_state[0])}{weights}w_{n_sessions}s_{n_games}g"


def mirror_of_board(state):
    return [row[::-1] for row in state]

def create_matchbox_id_name(depth, ai_nr=1):
    # Returns stuff like 1A or 2BC
    cmad = None
    if   ai_nr == 1: cmad = count_matchboxes_at_depths
    elif ai_nr == 2: cmad = count_matchboxes_at_depths2

    cmad[depth] = cmad.get(depth, 0) + 1
    n = cmad[depth]

    letters_at_end = ""
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters_at_end = chr(65 + rem) + letters_at_end
    return str(depth) + letters_at_end

def get_hashable_board(state):
    return tuple(tuple(row) for row in state)

def get_matchbox_id(state, ai_nr=1, raise_error=True):
    bstm = None
    if   ai_nr == 1: bstm = boardstate_to_matchbox
    elif ai_nr == 2: bstm = boardstate_to_matchbox2

    # Convert lists to tuples to use as dict keys
    hashable_board = get_hashable_board(state)
    if hashable_board in bstm.keys():
        return bstm[hashable_board]
    
    # Check if horizontally mirrored board exists instead
    mirrorboard = mirror_of_board(hashable_board)
    hashable_mirrorboard = get_hashable_board(mirrorboard)
    if hashable_mirrorboard in bstm.keys():
        return bstm[hashable_mirrorboard]
    
    # Nothing found, call for error
    if raise_error:
        # raise LookupError(state, 
        #                  hashable_board, 
        #                  mirrorboard, 
        #                  hashable_mirrorboard, 
        #                  pprint.pformat(bstm), 
        #                  ai_nr)
        pass
    return None


def create_matchbox(old_state, new_states, depth, ai_nr=1):
    # If matchbox for state already exists:
    if get_matchbox_id(old_state, ai_nr, raise_error=False): return False

    matchbox_id = create_matchbox_id_name(depth, ai_nr)
    new_matchbox = None

    if ai_nr == 1:
        matchboxes[matchbox_id] = []
        new_matchbox = matchboxes[matchbox_id]
        boardstate_to_matchbox[get_hashable_board(old_state)] = matchbox_id
    elif ai_nr == 2:
        matchboxes2[matchbox_id] = []
        new_matchbox = matchboxes2[matchbox_id]
        boardstate_to_matchbox2[get_hashable_board(old_state)] = matchbox_id
    
    states_added = []
    for state in new_states:
        # Ignore mirror versions, just pick one
        if mirror_of_board(state) in states_added:
            continue

        states_added.append(state)
        new_matchbox.append({"weight": weights, "state": state})
    return True


def find_all_possible_moves(state):
    human_end_states = []
    ai_end_states = []

    for i, row in enumerate(state):
        for j, cell in enumerate(row):
            if cell == 1:  # Human piece in two top rows
                # Super extra failsafe if in bottom row
                if i+1 >= len(state):
                    append_state_to_file(state)
                    print("Human piece in bottom row!")
                
                # Move down: (empty cell)
                if state[i+1][j] == 0:
                    new_state = copy.deepcopy(state)
                    new_state[i][j] = 0
                    new_state[i+1][j] = 1
                    human_end_states.append(new_state)
                # Take diagonal left:
                if j > 0 and state[i+1][j-1] == 2:
                    new_state = copy.deepcopy(state)
                    new_state[i][j] = 0
                    new_state[i+1][j-1] = 1
                    human_end_states.append(new_state)
                # Take diagonal right:
                if j+1 < len(row) and state[i+1][j+1] == 2:
                    new_state = copy.deepcopy(state)
                    new_state[i][j] = 0
                    new_state[i+1][j+1] = 1
                    human_end_states.append(new_state)

            if cell == 2:  # AI piece in two bottom rows
                # Super extra failsafe if in top row
                if i <= 0:
                    append_state_to_file(state)
                    print("AI piece in top row!")
                
                # Move up: (empty cell)
                if state[i-1][j] == 0:
                    new_state = copy.deepcopy(state)
                    new_state[i][j] = 0
                    new_state[i-1][j] = 2
                    ai_end_states.append(new_state)
                # Take diagonal left:
                if j > 0 and state[i-1][j-1] == 1:
                    new_state = copy.deepcopy(state)
                    new_state[i][j] = 0
                    new_state[i-1][j-1] = 2
                    ai_end_states.append(new_state)
                # Take diagonal right:
                if j+1 < len(row) and state[i-1][j+1] == 1:
                    new_state = copy.deepcopy(state)
                    new_state[i][j] = 0
                    new_state[i-1][j+1] = 2
                    ai_end_states.append(new_state)

    return human_end_states, ai_end_states

def get_physical_winner(state, turn=1):
    # Who actually won under the real hexapawn rules, whatever the AI is
    # trying to do. Returns 1 (Human), 2 (AI) or None (game still going).
    # Turn is 1 if Human should move now, 2 if AI should move.
    # Used for the opponent's behaviour: the Human always tries to win for real.
    turn = int(turn)
    if 1 in state[-1]: return 1  # Human reached the bottom row
    if 2 in state[0]:  return 2  # AI reached the top row
    # Check if a 'stalemate' in favour
    if not find_all_possible_moves(state)[turn-1]: return 3 - turn  # Other player has won
    return None

def has_anybody_won(state, turn=1):
    # The result as the AI is scored on it. Same as get_physical_winner(),
    # except that when the AI is training to lose, winner and loser swap:
    # returns 1 if the AI "lost" (point 0), 2 if the AI "won" (point 1),
    # None if the game is still going.
    # Anything that only asks "is the game over?" can keep using truthiness.
    winner = get_physical_winner(state, turn)
    if winner is None or not LOSE_MODE:
        return winner
    return 3 - winner

def generate_matchboxes(ai_nr=1, current_state=None, depth=1):
    if not current_state: 
        current_state = starting_state
    
    human_end_states, _ = find_all_possible_moves(current_state)
    
    # Playing human moves, generate a matchbox at the very start
    # and after every recursion (other AI move)
    if ai_nr == 2:
        create_matchbox(current_state, human_end_states, depth, ai_nr)

    for new_human_board in human_end_states:
        # If Human has won, ignore it and continue.
        if has_anybody_won(new_human_board, 2):
            continue

        # Find possible moves and create a matchbox.
        # There will be possible moves, otherwise somebody would have won.
        # create_matchbox() already handles existing matchboxes.
        _, ai_end_states = find_all_possible_moves(new_human_board)
        if ai_nr == 1:
            create_matchbox(new_human_board, ai_end_states, depth, ai_nr)

        # For every end state, let the Human play and then AI play again.
        # This is the same as just calling the function again.
        # It won't keep calling itself forever, since somebody will edventually
        # win and then it will not get far enough in the loop.
        for new_state in ai_end_states:
            # If AI has won now, don't continue playing.
            if has_anybody_won(new_state, 1):
                continue

            generate_matchboxes(ai_nr, new_state, depth+1)


class AI():

    def __init__(self, isAI2=False):
        self.isAI2 = isAI2
        if not matchboxes: generate_matchboxes(1)
        if isAI2 and not matchboxes2: generate_matchboxes(2)
        # AI specific matchboxes that will be updated
        self.game_matchboxes = copy.deepcopy(matchboxes)

    def only_one_bead_colour_left(self, matchbox_id):
        matchbox = self.game_matchboxes[matchbox_id]
        count_greater_than_zero = 0
        for possibility in matchbox:
            if possibility["weight"] > 0:
                count_greater_than_zero += 1
        return count_greater_than_zero == 1

    def increment_weight_in_matchbox(self, matchbox_id, index, increment=1, min_left=0):
        min_left = max(min_left, 0)  # There will never be negative beads.
        matchbox = self.game_matchboxes[matchbox_id]
        matchbox[index]["weight"] = max(increment+matchbox[index]["weight"], min_left)


    def ai_move(self, matchbox_id):
        matchbox = self.game_matchboxes[matchbox_id]
        
        if training_method.startswith("BackpropMajority."):
            # Always chose the move with the Majority weight
            best_index, best = max(enumerate(matchbox), key=lambda pair: pair[1]["weight"])
            return best["state"], best_index
        # Get a weighted probability for the beads and pick one randomly.
        # Removing or adding beads will be done later in play_game() function
        move_weights = [possible_result["weight"] for possible_result in matchbox]
        index = random.choices(range(len(move_weights)), weights=move_weights, k=1)[0]
        return matchbox[index]["state"], index

    def if_ai_lost(self, ai_moves):
        if "RmfeL" in training_method:
            # Removes beads if the AI lost playing this from
            # the last box it played. If the last box has only
            # one colour left, it starts taking from the box before.
            j = len(ai_moves) - 1

            # Ensure more than one bead colour left
            while j >= 0 and self.only_one_bead_colour_left(ai_moves[j][0]):
                j -= 1
            if j < 0:
                # Every box on the path was down to its last bead, so there
                # is nothing that can be removed. Skip instead of crashing.
                # Means that AI can not become unbeatable, so will show in results.
                return
            m_id, i = ai_moves[j]

            if training_method.startswith("RmfeL."):
                # Remove 1 bead
                self.increment_weight_in_matchbox(m_id, i, -1)
            elif training_method.startswith("RmfeLaAfeW."):
                # Remove 2 beads
                self.increment_weight_in_matchbox(m_id, i, -2)
            elif training_method.startswith("RmfeLaRmfeW"):
                # Remove 4 beads
                self.increment_weight_in_matchbox(m_id, i, -4)

        elif training_method.startswith("BackpropMajority."):
            # Remove 4 beads in current one, 2 in previous, and 1 in previous-previous, and so on.
            decrease = 4
            for i in range(len(ai_moves)-1, -1, -1):
                m_id, j = ai_moves[i]
                self.increment_weight_in_matchbox(m_id, j, -decrease)
                decrease /= 2

    def if_ai_won(self, ai_moves):
        if training_method.startswith("RmfeLaRmfeW."):
            # Removes one bead from every other box, but doesn't
            # take out the final bead
            m_id, i = ai_moves[-1]  # matchbox id and index of last move
            number_of_possibilities = len(self.game_matchboxes[m_id])

            for j in range(number_of_possibilities):
                if j == i: continue  # Don't take out of matchbox played
                self.increment_weight_in_matchbox(m_id, j, increment=-1, min_left=1)

        elif training_method.startswith("RmfeLaAfeW."):
            # Adds a bead into the current matchbox possibility
            m_id, i = ai_moves[-1]
            self.increment_weight_in_matchbox(m_id, i, increment=1)

        elif training_method.startswith("BackpropMajority."):
            # Add 2 beads in current one, 1 in previous, and so on.
            increase = 2
            for i in range(len(ai_moves)-1, -1, -1):
                m_id, j = ai_moves[i]
                self.increment_weight_in_matchbox(m_id, j, increase)
                increase /= 2



class Game():
    def __init__(self):
        if not matchboxes: 
            generate_matchboxes()
            # pprint.pprint(matchboxes)   
            # pprint.pprint(boardstate_to_matchbox)
        # Game specific matchboxes that the weights will be tweaked with
        self.ai = AI(False) # Create a new AI that will be trained as White
        if AGAINST_AI_MODE:
            # Training against an identical copy of itself.
            if not matchboxes2: 
                generate_matchboxes(2)
                # pprint.pprint(matchboxes2)
                # pprint.pprint(boardstate_to_matchbox2)
            self.ai2 = AI(True)

    def human_move(self, current_state):
        human_possible_moves, _ = find_all_possible_moves(current_state)

        # Choose a move that will make you win (trying to mimic looking ahead sometimes).
        # It still allows for bad plays that the AI can capitalize on and become better at.
        if random.random() < chance_for_deadly_move:
            for end_state in human_possible_moves:
                if get_physical_winner(end_state, 2):
                    return end_state
            
        # Choose a move that will not make you able to loose direcly after this or maybe deadly move
        # (trying to mimic building strategy and looking ahead slightly further).
        # It should allow the human to go further and remove the bad moves in longer games.
        if random.random() < chance_for_scared_move:
            for end_state in human_possible_moves:
                # Failsafe if it finds a deadly move, have the same chance
                # to use it or to just ignore it.
                if get_physical_winner(end_state, 2) == 1:
                    if random.random() < chance_for_deadly_move:
                        return end_state
                    else:
                        continue
                
                _, ai_next_moves = find_all_possible_moves(end_state)
                # If the AI can't win next turn, use that move then.
                if all(get_physical_winner(ai_move, 1) != 1
                    for ai_move in ai_next_moves):
                        return end_state

        # Choose a move at complete random
        return random.choice(human_possible_moves)

    def play_game(self):
        current_state = copy.deepcopy(starting_state)
        ai_moves = []
        ai2_moves = []  # Used for AGAINST_AI_MODE
        turn_number = 0.5
        who_should_play = 1

        while not has_anybody_won(current_state, who_should_play):
            append_state_to_file(current_state, turn_number)
            # Human's turn
            if who_should_play == 1:
                if AGAINST_AI_MODE:
                    matchbox_id = get_matchbox_id(current_state, ai_nr=2)
                    current_state, index_chosen = self.ai2.ai_move(matchbox_id)
                    ai2_moves.append((matchbox_id, index_chosen))
                else:
                    current_state = self.human_move(current_state)
            append_state_to_file(current_state, turn_number)
            # AI's turn
            if who_should_play == 2:
                matchbox_id = get_matchbox_id(current_state, ai_nr=1)
                if not matchbox_id:
                    thing = True
                current_state, index_chosen = self.ai.ai_move(matchbox_id)
                ai_moves.append((matchbox_id, index_chosen))
            # Increment turn number, .5 is Human's turn, .0 is AI's
            turn_number += 0.5
            who_should_play = (turn_number*2-1)%2+1
        
        # point = 0 if AI lost, 1 if AI won
        point = has_anybody_won(current_state, who_should_play)-1

        # Black regular AI
        if point == 0: self.ai.if_ai_lost(ai_moves)
        if point == 1: self.ai.if_ai_won(ai_moves)

        if AGAINST_AI_MODE: 
            # White AI
            if point == 1: self.ai2.if_ai_lost(ai2_moves)
            if point == 0: self.ai2.if_ai_won(ai2_moves)

        return {"point": point, "turn_number": turn_number, "ai_moves": ai_moves}

# Is the AI unbeatable?
# "Beaten" means point == 0: the Human wins normally, or in lose mode the AI
# accidentally wins for real. These functions go through has_anybody_won(),
# so the same code works in both modes.
def beads_ai_can_play(game_matchboxes, box_id):
    # Beads the AI could actually pick from this box right now.
    live_beads = [b for b in game_matchboxes[box_id] if b["weight"] > 0]
    if training_method.startswith("BackpropMajority.") and live_beads:
        # Always plays the highest weight. If several beads share the top
        # weight, any of them could be chosen, so all of them are kept.
        top = max(b["weight"] for b in live_beads)
        live_beads = [b for b in live_beads if b["weight"] == top]
    return live_beads

def human_reply_can_win(game_matchboxes, board, memo):
    # Board after a human move. True if this already beats the AI,
    # or the human can still force a beating from the box the AI faces next.
    outcome = has_anybody_won(board, 2)
    if outcome is not None:
        # Game is over: there is no box for this board, so don't look one up.
        return outcome == 1
    return box_can_lose(game_matchboxes, get_matchbox_id(board), memo)

def bead_can_lose(game_matchboxes, bead_state, memo):
    # Board after an AI move. True if some human reply leads to the AI being beaten.
    outcome = has_anybody_won(bead_state, 1)
    if outcome is not None:
        # Game is over after the AI's move.
        return outcome == 1
    human_moves, _ = find_all_possible_moves(bead_state)
    return any(human_reply_can_win(game_matchboxes, move, memo)
               for move in human_moves)

def box_can_lose(game_matchboxes, box_id, memo):
    # True if the AI could lose by picking any bead it can actually play
    # (any bead with weight, or only the heaviest in BackpropMajority).
    if box_id in memo:
        return memo[box_id]
    memo[box_id] = any(bead_can_lose(game_matchboxes, b["state"], memo)
                       for b in beads_ai_can_play(game_matchboxes, box_id))
    return memo[box_id]

def is_ai_unbeatable(game_matchboxes):
    memo = {}
    human_moves, _ = find_all_possible_moves(starting_state)
    return not any(human_reply_can_win(game_matchboxes, move, memo)
                   for move in human_moves)


def training_session(n_games):
    results = []
    game = Game()
    game_that_ai_is_unbeatable = -1

    for i in range(1, n_games+1):
        results.append(game.play_game())

        if game_that_ai_is_unbeatable < 0 and is_ai_unbeatable(game.ai.game_matchboxes):
            game_that_ai_is_unbeatable = i

        if not break_after_unbeatable_plus_fifty:
            continue
        if game_that_ai_is_unbeatable > 0 and i > game_that_ai_is_unbeatable + 50:
            break

    # print(is_ai_unbeatable(game.ai.game_matchboxes))
    # print(game_that_ai_is_unbeatable)
    # pprint.pprint(game.ai.game_matchboxes)
    return(results, game, game_that_ai_is_unbeatable)

def collect_data_from_training_session(n_games, detailed=True, window=10):
    """
    Returns a lot of data about a training session.
    If detailed:
     - return (game_that_ai_is_unbeatable, average_win_count,
               point_total, {matchbox_weights}, [point_gain],
               [last_ten_total], [last_ten_average_turn_count],
               {count_each_box_is_visited}, {count_each_box_is_won_to},
               {count_each_box_is_lost_to})
    If not detailed:
     - return (game_that_ai_is_unbeatable, average_win_count,
               point_total, {count_each_box_is_visited})
    """
    results, game_obj, game_that_ai_is_unbeatable = training_session(n_games)
    n = len(results)

    point_gain = np.array([r["point"] for r in results])  # points per entry
    # Turn number - 0.5 floored: 3.0 -> 2, 3.5 -> 3, 2.0 -> 1
    turns = np.floor(np.array([r["turn_number"] for r in results]) - 0.5).astype(int)

    matchbox_weights = {}
    for box_id, box_value in game_obj.ai.game_matchboxes.items():
        matchbox_weights[box_id] = [p_value["weight"] for p_value in box_value]

    def rolling_sum(a):
        # Sum of the last 'window' items at every position (partial window at the start).
        c = np.cumsum(a)
        c[window:] = c[window:] - c[:-window]
        return c

    point_total = int(point_gain.sum())
    average_win_count = point_gain.mean()

    count_each_box_is_visited = dict(
        Counter(box for r in results for box, _ in r["ai_moves"])
    )

    if detailed:
        # Lost to means that it is the last box in the "ai_moves" part
        # and that "point" = 0. Winning to it is the same, except "point" = 1
        count_each_box_is_won_to = dict(
            Counter(r["ai_moves"][-1][0] for r in results
                    if r["ai_moves"] and r["point"] == 1)
        )
        count_each_box_is_lost_to = dict(
            Counter(r["ai_moves"][-1][0] for r in results
                    if r["ai_moves"] and r["point"] == 0)
        )

        last_ten_total = rolling_sum(point_gain)
        last_ten_average_turn_count = rolling_sum(turns) / np.minimum(np.arange(1, n + 1), window)
        
        return (game_that_ai_is_unbeatable, average_win_count,
                point_total, matchbox_weights, point_gain,
                last_ten_total, last_ten_average_turn_count,
                count_each_box_is_visited, count_each_box_is_won_to,
                count_each_box_is_lost_to)
    # Undetailed data:
    return (game_that_ai_is_unbeatable, average_win_count,
            point_total, count_each_box_is_visited)


_DICT_NAMES = ("counts_visited_box", "counts_lost_to_box", "counts_won_to_box",
               "average_counts_visited_box", "average_counts_lost_to_box",
               "average_counts_won_to_box")

def _pack_dict(d, dtype):
    """dict[str, number] -> (keys array, values array). Plain arrays, no pickle."""
    keys = np.array(list(d.keys()), dtype=str)
    vals = np.array(list(d.values()), dtype=dtype)
    return keys, vals

def _init_worker():
    # Give every worker process its own random seed (see notes below)
    seed = int.from_bytes(os.urandom(4), "little")
    random.seed(seed)
    np.random.seed(seed)


def _run_one_session(s, n_games):
    # Must be a top-level function so it can be pickled
    return s, collect_data_from_training_session(n_games, detailed=True)

def compile_many_training_sessions(n_sessions, n_games, file_name=None, n_workers=None):
    """
    Runs multiple training sessions, aggregates them and saves everything
    to one compressed .npz file (see load_compiled_training_data to read it).
    Standard deviations are population st devs (ddof=0).
    Sessions where the AI never became unbeatable (None) are treated as NaN
    and ignored in the average / st dev of game_that_ai_is_unbeatable.

    Data stored in the file: (per_s means 'per session', st_dev means 'standard deviation')
     - game_that_ai_is_unbeatable_per_s  (1d np array, all the sessions combined)
     - average_game_that_ai_is_unbeatable
     - st_dev_game_game_that_ai_is_unbeatable
     - average_win_count_per_s    (1d np array, -:-)
     - st_dev_average_win_count
     - average_win_count_total
     - point_total_per_s          (1d np array, -:-)
     - average_point_total
     - st_dev_point_total
     - last_ten_totals            (2d np array, all the sessions and games combined)
     - average_last_ten_totals    (1d np array, all the sessions combined)
     - st_dev_last_ten_totas      (1d np array, all the sessions combined)
     - counts_visited_box         (dict, all the sessions combined)
     - counts_lost_to_box         (dict, all the sessions combined)
     - counts_won_to_box          (dict, all the sessions combined)
     - average_counts_visited_box (dict, all the sessions combined)
     - average_counts_lost_to_box (dict, all the sessions combined)
     - average_counts_won_to_box  (dict, all the sessions combined)
    """
    # Use default file name if none is provided
    if not file_name:
        file_name = get_default_file_name(n_sessions, n_games).with_suffix(".npz")
    
    unbeatable = np.full(n_sessions, np.nan)
    average_win_count_per_s = np.empty(n_sessions)
    point_total_per_s = np.empty(n_sessions, dtype=np.int64)
    last_ten_totals = np.empty((n_sessions, n_games), dtype=np.int16)

    visited, lost_to, won_to = Counter(), Counter(), Counter()

    with ProcessPoolExecutor(max_workers=n_workers or os.cpu_count(),
                             initializer=_init_worker) as pool:
        futures = [pool.submit(_run_one_session, s, n_games)
                   for s in range(n_sessions)]

        for fut in tqdm(as_completed(futures), total=n_sessions,
                        desc="Training sessions"):
            s, (game_unbeatable, average_win_count, point_total, _weights, _gain,
                last_ten_total, _turns, c_visited, c_won, c_lost) = fut.result()

            if game_unbeatable is not None and game_unbeatable is not False:
                unbeatable[s] = game_unbeatable
            average_win_count_per_s[s] = average_win_count
            point_total_per_s[s] = point_total
            last_ten_totals[s] = last_ten_total

            visited.update(c_visited)
            lost_to.update(c_lost)
            won_to.update(c_won)
    
    # Smallest integer type that fits the values (uint8 for window=10)
    last_ten_totals = last_ten_totals.astype(
        np.min_scalar_type(int(last_ten_totals.max())) if last_ten_totals.size else np.uint8)

    unbeatable_ignoring_beatable = np.where(unbeatable == -1, np.nan, unbeatable)
    all_nan = np.isnan(unbeatable_ignoring_beatable).all()
    avg_unbeatable = np.nan if all_nan else float(np.nanmean(unbeatable_ignoring_beatable))
    std_unbeatable = np.nan if all_nan else float(np.nanstd(unbeatable_ignoring_beatable))

    arrays = {
        "game_that_ai_is_unbeatable_per_s": unbeatable,
        "average_game_that_ai_is_unbeatable": np.float64(avg_unbeatable),
        "st_dev_game_that_ai_is_unbeatable": np.float64(std_unbeatable),
        "average_win_count_per_s": average_win_count_per_s,
        "st_dev_average_win_count": np.float64(average_win_count_per_s.std()),
        "average_win_count_total": np.float64(average_win_count_per_s.mean()),
        "point_total_per_s": point_total_per_s,
        "average_point_total": np.float64(point_total_per_s.mean()),
        "st_dev_point_total": np.float64(point_total_per_s.std()),
        "last_ten_totals": last_ten_totals,
        "average_last_ten_totals": last_ten_totals.mean(axis=0),
        "st_dev_last_ten_totals": last_ten_totals.std(axis=0),
    }

    # Dicts: stored as two parallel arrays (keys / values) each
    for name, counter in (("counts_visited_box", visited),
                          ("counts_lost_to_box", lost_to),
                          ("counts_won_to_box", won_to)):
        k, v = _pack_dict(counter, np.int64)
        arrays[name + "__keys"], arrays[name + "__vals"] = k, v
        k, v = _pack_dict({b: c / n_sessions for b, c in counter.items()}, np.float64)
        arrays["average_" + name + "__keys"], arrays["average_" + name + "__vals"] = k, v

    np.savez_compressed(file_name, **arrays)
    return file_name

if __name__ == "__main__":
    #                        n_session, n_games, n_threads
    compile_many_training_sessions(1000, 500, n_workers=min(os.cpu_count() - 2, 1))
    # training_session(10000)
