import numpy as np


POINTS   = [11, 0, 10, 0, 0, 0, 0, 2, 3, 4]
STRENGTH = [ 9, 0,  8, 1, 2, 3, 4, 5, 6, 7]

def rank(c): return c % 10 #valore
def suit(c): return c // 10 #seme

def hand_winner(first, second, briscola_suit):
    """True se vince chi ha aperto la mano."""
    if suit(first) == suit(second):
        return STRENGTH[rank(first)] > STRENGTH[rank(second)]
    if suit(second) == briscola_suit:
        return False
    return True


class Deck:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.card = list(range(40))
        rng.shuffle(self.card)
    def pick(self):
        return self.card.pop()
    def remaining(self):
        return len(self.card)

    def last_card(self):
        return self.card[0]


class Player:
    def __init__(self):
        self.hand = []
        self.points = 0


class Briscola:
    def __init__(self, seed):
        self.deck = Deck(seed)
        self.players = [Player(), Player()]
        self.semi = ["Denari", "Coppe", "Spade", "Bastoni"]

        for _ in range(3):
            for p in self.players:
                p.hand.append(self.deck.pick())

        self.briscola_card = self.deck.last_card()
        self.briscola_suit = suit(self.briscola_card)
        self.briscola = self.semi[self.briscola_suit]
        self.turn = 0
        self.table_card = None
        self.seen = np.zeros(40)


    def end(self):
        if self.players[0].hand or self.players[1].hand:
            return None
        a, b = self.players[0].points, self.players[1].points
        if a > b:
            return 0
        if b > a:
            return 1
        return -1

    def legal_actions(self):
        mask = np.zeros(40, dtype=bool)
        mask[self.players[self.turn].hand] = True
        return mask

    def step(self, card):
        p = self.turn

        self.players[p].hand.remove(card)
        self.seen[card] = 1

        if self.table_card is None:
            self.table_card = card
            self.turn = 1 - p
            return 0.0, False

        opener = 1 - p
        first_wins = hand_winner(self.table_card, card, self.briscola_suit)
        winner = opener if first_wins else p
        self.players[winner].points += POINTS[rank(self.table_card)] + POINTS[rank(card)]
        self.table_card = None

        for q in (winner, 1 - winner):
            if self.deck.remaining() > 0:
                self.players[q].hand.append(self.deck.pick())

        self.turn = winner

        result = self.end()
        done = result is not None
        reward = 0.0
        if done:
            reward = 1.0 if result == 0 else -1.0 if result == 1 else 0.0
        return reward, done
