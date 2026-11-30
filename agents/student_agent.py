"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from constants import *
import numpy as np
import time
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES, state_key)


class StopSearch(Exception):    
    pass

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):

    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.DEPTHLIMIT = 3
        self.VERBOSE = True
        self.depthsReached = []
        self.WINVALUE = 1000000
        self.startTime = 0
        self.OPENING_SIZE = LARGE      # change to MEDIUM to A/B test
        self.tt = {}                   # transposition table: position key -> (remaining depth, value, flag, best move)
        self.TT_MAX = 300000           # entry cap; the table is cleared when full (memory limit)
        self.ttPlayer = None
        self.live = []                 # lines that do not cross the obstacle (set each turn in step)
        self.TT_EXACT, self.TT_LOWER, self.TT_UPPER = 0, 1, 2

        self.totalNodes = 0           
        self.depthNodes = {}     

    def checkSearch(self): 
        if time.perf_counter() > 1.6 + self.startTime: 
            raise StopSearch()

    def evaluate(self,board, player, opponent):
        owners, size = top_view(board)
        owners = owners.tolist()
        size = size.tolist()
        total = 0 
        for win in self.live: 
            p = 0 
            o = 0
            playermult = 1 
            opponentmult = 1
            add = 0 
            sub = 0 
            for (r,c) in win: 
                if owners[r][c] == player: 
                    #int8 array to small causing overflow
                    playermult += int(size[r][c])
                    p += 1 
                if owners[r][c] == opponent: 
                    o += 1 
                    opponentmult += int(size[r][c])


            if p==2: 
                add +=1 
            elif p==3: 
                add += 10 
            add*=playermult
            if o == 2: 
                sub -= 1
            elif o == 3: 
                sub -= 10
            sub*=opponentmult
            total += add + sub
                
        return total




    def openingMove(self, board, reserves, player):
        """First move of the game: one piece on the square with the most winnable lines."""
        owners, _ = top_view(board)
        # only when nothing but the obstacle is on the board
        if np.any((owners == PLAYER_1) | (owners == PLAYER_2)):
            return None
        size = self.OPENING_SIZE
        if reserves[player, size] < 1:
            return None
        live = [win for win in LINES[WIN_LENGTH]
                if not any(owners[a][b] == OBSTACLE for (a, b) in win)]
        best, bestCell = (-1, -1), None
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if owners[r][c] == OBSTACLE:
                    continue
                mine = [win for win in live if (r, c) in win]
                cross = sum(1 for win in mine for other in live
                            if other is not win and any(cell in other for cell in win))
                score = (len(mine), cross)
                if score > best:
                    best, bestCell = score, (r, c)
        return Move(None, bestCell, size)

    def ttStore(self, key, remaining, value, flag, move, depth):
        if len(self.tt) >= self.TT_MAX:
            self.tt.clear()
        # win/loss scores are stored relative to this node so they stay correct at any depth
        if value > self.WINVALUE - 100:
            value += depth
        elif value < -self.WINVALUE + 100:
            value -= depth
        self.tt[key] = (remaining, value, flag, move)

    def searchNode(self, board, a, b, depth, reserves, player, opponent, maximizing):
        """Alpha-beta value from the root player's point of view.
        maximizing is True when it is the root player's turn, False when it is the opponent's."""
        self.totalNodes += 1
        self.checkSearch()
        remaining = self.DEPTHLIMIT - depth
        if remaining == 0:
            return self.evaluate(board, player, opponent)
        mover = player if maximizing else opponent
        key = state_key(board, reserves, mover)
        ttMove = None
        entry = self.tt.get(key)
        if entry is not None:
            rem, val, flag, ttMove = entry
            if rem >= remaining:
                if val > self.WINVALUE - 100:
                    val -= depth
                elif val < -self.WINVALUE + 100:
                    val += depth
                if (flag == self.TT_EXACT
                        or (flag == self.TT_LOWER and val >= b)
                        or (flag == self.TT_UPPER and val <= a)):
                    return val
        alphaOrig, betaOrig = a, b
        moves = get_valid_moves(board, reserves, mover)
        # Move ordering 
        
        moves.sort(key=lambda m: -m.size)
        if ttMove is not None and ttMove in moves:
            moves.remove(ttMove)
            moves.insert(0, ttMove)
            
        best = float('-inf') if maximizing else float('inf')
        bestMove = None
        for move in moves:
            nboard, nreserves = copy_state(board, reserves)
            execute_move(nboard, nreserves, mover, move)
            winner = check_winner(nboard, mover)
            if maximizing and winner == player:
                return self.WINVALUE - depth
            if not maximizing and winner == opponent:
                return -(self.WINVALUE - depth)
            if winner == player:
                val = self.WINVALUE - depth
            elif winner == opponent:
                val = -(self.WINVALUE - depth)
            else:
                val = self.searchNode(nboard, a, b, depth + 1, nreserves, player, opponent, not maximizing)
            if maximizing:
                if val > best:
                    best, bestMove = val, move
                a = max(a, best)
            else:
                if val < best:
                    best, bestMove = val, move
                b = min(b, best)
            if a >= b:
                break
        if best <= alphaOrig:
            flag = self.TT_UPPER
        elif best >= betaOrig:
            flag = self.TT_LOWER
        else:
            flag = self.TT_EXACT
        self.ttStore(key, remaining, best, flag, bestMove, depth)
        return best

    def startSearch(self, board, reserves, player, opponent):
        self.totalNodes += 1 
        self.checkSearch()
        self.lastBestVal = float('-inf')
        bestMove = None
        bestval = float('-inf')
        moves = list(get_valid_moves(board, reserves, player))

        
        moves.sort(key=lambda m: -m.size)
        if self.prevBest in moves:
            moves.remove(self.prevBest)
            moves.insert(0, self.prevBest)
            
        for move in moves:
            nboard, nreserves = copy_state(board, reserves)
            execute_move(nboard, nreserves, player, move)
            winner = check_winner(nboard, player)
            if winner == player:
                self.lastBestVal = self.WINVALUE
                return move
            elif winner == opponent:
                val = -self.WINVALUE
            else:
                val = self.searchNode(nboard, bestval, float('inf'), 1, nreserves, player, opponent, False)
            if val > bestval:
                bestMove = move
                bestval = val
        if bestMove is None:
            return random_move(board, reserves, player)
        self.lastBestVal = bestval
        if bestMove is None:
            return random_move(board, reserves, player)
        return bestMove

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        self.startTime = time.perf_counter()
        if self.ttPlayer != player:      # table values are from one player's point of view
            self.tt.clear()
            self.ttPlayer = player
        obs, _ = top_view(board)
        self.live = [win for win in LINES[WIN_LENGTH]
                     if not any(obs[r][c] == OBSTACLE for (r, c) in win)]
        opening = self.openingMove(board, reserves, player)
        if opening is not None:
            return opening

        self.prevBest = None
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        bestMove = None 
        completedDepth = 0
        nodesBefore = self.totalNodes


        for d in range(2,10): 
            self.DEPTHLIMIT = d
            try:
                bestMove = self.startSearch( board, reserves, player, opponent)
                completedDepth = d    
                self.prevBest = bestMove

                self.depthNodes.setdefault(d, []).append(self.totalNodes - nodesBefore)

            except StopSearch: 
                break

            if self.lastBestVal > self.WINVALUE - 50:    # a forced win was found
                if self.VERBOSE:
                    plies = int(self.WINVALUE - self.lastBestVal) + 1
                    past = self.depthsReached + [d]
                    avg = sum(past) / len(past)
                    if plies > 1: 
                        print(f"[{self.name}] turn {len(past)}: winning move found, "
                            f"(depth {d}, avg depth {avg:.2f}), total nodes visited: {self.totalNodes}")
                        stats = ", ".join(f"d{k}: {sum(v)/len(v):.0f} avg over {len(v)} turns"
                                          for k, v in sorted(self.depthNodes.items()))
                        print(f"  Average nodes per depth: {stats}")
                break

        self.depthsReached.append(completedDepth)
        avg = sum(self.depthsReached) / len(self.depthsReached)

        if bestMove is None:
            return random_move(board, reserves, player)
        return bestMove