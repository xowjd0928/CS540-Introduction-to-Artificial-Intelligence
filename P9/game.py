import random
import copy

class TeekoPlayer:
    """ An object representation for an AI game player for the game Teeko. """
    board = [[' ' for j in range(5)] for i in range(5)]
    pieces = ['b', 'r']

    def __init__(self):
        """ Initializes a TeekoPlayer object by randomly selecting red or black as its piece color. """
        self.my_piece = random.choice(self.pieces)
        self.opp = self.pieces[0] if self.my_piece == self.pieces[1] else self.pieces[1]

    def run_challenge_test(self):
        return True

    def make_move(self, state):
        """ Selects a (row, col) space for the next move. """
        drop_phase = sum(row.count(' ') for row in state) > 17
        best_move = None
        best_value = float('-inf')

        # Evaluate all successors using minimax
        for successor, move in self.succ(state, self.my_piece, drop_phase):
            value = self.min_value(successor, 0, float('-inf'), float('inf'))
            if value > best_value:
                best_value = value
                best_move = move

        return best_move

    def opponent_move(self, move):
        """ Validates the opponent's next move against the internal board representation. """
        if len(move) > 1:
            source_row, source_col = move[1]
            if self.board[source_row][source_col] != self.opp:
                raise Exception("Illegal move: no opponent piece at source location")
            if abs(source_row - move[0][0]) > 1 or abs(source_col - move[0][1]) > 1:
                raise Exception("Illegal move: destination is not adjacent")
        if self.board[move[0][0]][move[0][1]] != ' ':
            raise Exception("Illegal move: destination is already occupied")
        self.place_piece(move, self.opp)

    def place_piece(self, move, piece):
        """ Modifies the board representation using the specified move and piece. """
        if len(move) > 1:
            self.board[move[1][0]][move[1][1]] = ' '
        self.board[move[0][0]][move[0][1]] = piece

    def succ(self, state, player, drop_phase):
        """ Generates successors along with their associated moves. """
        successors = []

        if drop_phase:  # Drop phase
            for i in range(5):
                for j in range(5):
                    if state[i][j] == ' ':
                        new_state = copy.deepcopy(state)
                        new_state[i][j] = player
                        successors.append((new_state, [(i, j)]))
        else:  # Move phase
            for i in range(5):
                for j in range(5):
                    if state[i][j] == player:
                        for x in range(max(0, i - 1), min(5, i + 2)):
                            for y in range(max(0, j - 1), min(5, j + 2)):
                                if state[x][y] == ' ':
                                    new_state = copy.deepcopy(state)
                                    new_state[i][j] = ' '
                                    new_state[x][y] = player
                                    successors.append((new_state, [(x, y), (i, j)]))

        return successors

    def max_value(self, state, depth, alpha, beta):
        if depth == 3 or self.game_value(state) != 0:
            return self.heuristic_game_value(state)
        v = float('-inf')
        for successor, _ in self.succ(state, self.my_piece, drop_phase=False):
            v = max(v, self.min_value(successor, depth + 1, alpha, beta))
            if v >= beta:
                return v
            alpha = max(alpha, v)
        return v

    def min_value(self, state, depth, alpha, beta):
        if depth == 3 or self.game_value(state) != 0:
            return self.heuristic_game_value(state)
        v = float('inf')
        for successor, _ in self.succ(state, self.opp, drop_phase=False):
            v = min(v, self.max_value(successor, depth + 1, alpha, beta))
            if v <= alpha:
                return v
            beta = min(beta, v)
        return v

    def heuristic_game_value(self, state):
        """ Evaluate non-terminal states heuristically. """
        value = 0

        for row in state:
            value += row.count(self.my_piece) - row.count(self.opp)
        for col in range(5):
            column = [state[row][col] for row in range(5)]
            value += column.count(self.my_piece) - column.count(self.opp)

        return value / 100  # Normalize between -1 and 1

    def game_value(self, state):
        """ Checks the current board status for a win condition. """
        # Horizontal and vertical wins
        for row in state:
            for i in range(2):
                if row[i] != ' ' and row[i] == row[i+1] == row[i+2] == row[i+3]:
                    return 1 if row[i] == self.my_piece else -1
        for col in range(5):
            for i in range(2):
                if state[i][col] != ' ' and state[i][col] == state[i+1][col] == state[i+2][col] == state[i+3][col]:
                    return 1 if state[i][col] == self.my_piece else -1

        # Diagonal wins
        for i in range(2):
            for j in range(2):
                if state[i][j] != ' ' and state[i][j] == state[i+1][j+1] == state[i+2][j+2] == state[i+3][j+3]:
                    return 1 if state[i][j] == self.my_piece else -1
                if state[i][j+3] != ' ' and state[i][j+3] == state[i+1][j+2] == state[i+2][j+1] == state[i+3][j]:
                    return 1 if state[i][j+3] == self.my_piece else -1

        # 2x2 box wins
        for i in range(4):
            for j in range(4):
                if state[i][j] != ' ' and state[i][j] == state[i][j+1] == state[i+1][j] == state[i+1][j+1]:
                    return 1 if state[i][j] == self.my_piece else -1

        return 0  # No winner yet
############################################################################
#
# THE FOLLOWING CODE IS FOR SAMPLE GAMEPLAY ONLY
#
############################################################################
def main():
    print('Hello, this is Samaritan')
    ai = TeekoPlayer()
    piece_count = 0
    turn = 0

    # drop phase
    while piece_count < 8 and ai.game_value(ai.board) == 0:

        # get the player or AI's move
        if ai.my_piece == ai.pieces[turn]:
            ai.print_board()
            move = ai.make_move(ai.board)
            ai.place_piece(move, ai.my_piece)
            print(ai.my_piece+" moved at "+chr(move[0][1]+ord("A"))+str(move[0][0]))
        else:
            move_made = False
            ai.print_board()
            print(ai.opp+"'s turn")
            while not move_made:
                player_move = input("Move (e.g. B3): ")
                while player_move[0] not in "ABCDE" or player_move[1] not in "01234":
                    player_move = input("Move (e.g. B3): ")
                try:
                    ai.opponent_move([(int(player_move[1]), ord(player_move[0])-ord("A"))])
                    move_made = True
                except Exception as e:
                    print(e)

        # update the game variables
        piece_count += 1
        turn += 1
        turn %= 2

    # move phase - can't have a winner until all 8 pieces are on the board
    while ai.game_value(ai.board) == 0:

        # get the player or AI's move
        if ai.my_piece == ai.pieces[turn]:
            ai.print_board()
            move = ai.make_move(ai.board)
            ai.place_piece(move, ai.my_piece)
            print(ai.my_piece+" moved from "+chr(move[1][1]+ord("A"))+str(move[1][0]))
            print("  to "+chr(move[0][1]+ord("A"))+str(move[0][0]))
        else:
            move_made = False
            ai.print_board()
            print(ai.opp+"'s turn")
            while not move_made:
                move_from = input("Move from (e.g. B3): ")
                while move_from[0] not in "ABCDE" or move_from[1] not in "01234":
                    move_from = input("Move from (e.g. B3): ")
                move_to = input("Move to (e.g. B3): ")
                while move_to[0] not in "ABCDE" or move_to[1] not in "01234":
                    move_to = input("Move to (e.g. B3): ")
                try:
                    ai.opponent_move([(int(move_to[1]), ord(move_to[0])-ord("A")),
                                    (int(move_from[1]), ord(move_from[0])-ord("A"))])
                    move_made = True
                except Exception as e:
                    print(e)

        # update the game variables
        turn += 1
        turn %= 2

    ai.print_board()
    if ai.game_value(ai.board) == 1:
        print("AI wins! Game over.")
    else:
        print("You win! Game over.")


if __name__ == "__main__":
    main()
