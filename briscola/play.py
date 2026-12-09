# GUI per giocare contro la rete
# python play.py                  usa briscola_model_V4.npz
# python play.py altro_modello.npz
import sys
import random
import tkinter as tk
import numpy as np

from nn.network import MLP
from briscola_gioco.game import Briscola
from controll_functions import agent_nn

SEMI = ["Denari", "Coppe", "Spade", "Bastoni"]
VALORI = ["Asso", "2", "3", "4", "5", "6", "7", "Fante", "Cavallo", "Re"]
COLORI = ["#f4d35e", "#ee6055", "#8ecae6", "#90be6d"]
RETRO = "#555b6e"
VUOTO = "#e6e6e6"

PAUSA_RETE = 700
PAUSA_PRESA = 1600


def carica_modello(path):
    NN = MLP(163, 40)
    d = np.load(path)
    NN.layer_1.W, NN.layer_1.b = d["W1"], d["b1"]
    NN.layer_2.W, NN.layer_2.b = d["W2"], d["b2"]
    NN.layer_3.W, NN.layer_3.b = d["W3"], d["b3"]
    return NN


def testo_carta(c):
    return f"{VALORI[c % 10]}\n{SEMI[c // 10]}"


class App:
    def __init__(self, root, NN):
        self.root = root
        self.NN = NN
        root.title("Briscola: Tu vs Rete")
        root.configure(padx=16, pady=12)

        self.lbl_info = tk.Label(root, font=("Helvetica", 12), justify="left")
        self.lbl_info.pack(anchor="w")
        self.lbl_score = tk.Label(root, font=("Helvetica", 12, "bold"))
        self.lbl_score.pack(anchor="w", pady=(0, 8))

        # mano della rete (carte coperte)
        self.fr_nn = tk.Frame(root)
        self.fr_nn.pack(pady=4)

        # tavolo
        self.fr_table = tk.Frame(root, pady=10)
        self.fr_table.pack()
        self.slot = {}
        for chi, nome in (("rete", "Rete"), ("tu", "Tu")):
            col = tk.Frame(self.fr_table, padx=14)
            col.pack(side="left")
            tk.Label(col, text=nome).pack()
            lbl = self._carta_label(col)
            lbl.pack()
            self.slot[chi] = lbl

        self.lbl_msg = tk.Label(root, font=("Helvetica", 13, "italic"), height=2)
        self.lbl_msg.pack()

        # mano umana
        self.fr_hand = tk.Frame(root)
        self.fr_hand.pack(pady=4)

        tk.Button(root, text="Nuova partita", command=self.new_game).pack(pady=(10, 0))

        self.new_game()

    def _carta_label(self, parent, carta=None, coperta=False):
        if coperta:
            bg, txt = RETRO, ""
        elif carta is None:
            bg, txt = VUOTO, ""
        else:
            bg, txt = COLORI[carta // 10], testo_carta(carta)
        return tk.Label(parent, text=txt, bg=bg, width=9, height=5,
                        relief="raised" if carta is not None or coperta else "sunken",
                        bd=3, font=("Helvetica", 11, "bold"))

    def new_game(self):
        self.game = Briscola(None)
        self.nn = random.randint(0, 1)
        self.human = 1 - self.nn
        self.trick = []
        self.can_play = False
        self.over = False
        self.refresh()
        self.root.after(300, self.next)

    def next(self):
        if self.over:
            return
        if self.game.turn == self.nn:
            self.lbl_msg.config(text="La rete sta pensando...")
            self.root.after(PAUSA_RETE, self.nn_move)
        else:
            self.can_play = True
            self.lbl_msg.config(text="Tocca a te: clicca una carta")
            self.refresh()

    def nn_move(self):
        carta = int(np.argmax(agent_nn(self.game, self.NN, self.nn)))
        self.play(self.nn, carta)

    def on_click(self, carta):
        if not self.can_play or self.over:
            return
        self.can_play = False
        self.play(self.human, carta)

    def play(self, chi, carta):
        self.trick.append((chi, carta))
        reward, done = self.game.step(carta)

        if self.game.table_card is None:
            vincitore = self.game.turn
            self.lbl_msg.config(
                text="Hai preso tu!" if vincitore == self.human else "Prende la rete.")
            self.refresh()
            self.root.after(PAUSA_PRESA, lambda: self.fine_presa(done))
        else:
            self.refresh()
            self.next()

    def fine_presa(self, done):
        self.trick = []
        if done:
            self.over = True
            self.refresh()
            self.mostra_risultato()
        else:
            self.refresh()
            self.next()

    def mostra_risultato(self):
        pu = self.game.players[self.human].points
        pr = self.game.players[self.nn].points
        if pu > pr:
            esito = "Hai vinto!"
        elif pr > pu:
            esito = "Ha vinto la rete."
        else:
            esito = "Pareggio."
        self.lbl_msg.config(text=f"{esito}  ({pu} a {pr})")

    def refresh(self):
        g = self.game
        b = g.briscola_card
        self.lbl_info.config(
            text=f"Briscola: {VALORI[b % 10]} di {SEMI[b // 10]}"
                 f"     Carte nel mazzo: {g.deck.remaining()}")
        self.lbl_score.config(
            text=f"Tu: {g.players[self.human].points}     "
                 f"Rete: {g.players[self.nn].points}")

        # carte coperte della rete
        for w in self.fr_nn.winfo_children():
            w.destroy()
        for _ in g.players[self.nn].hand:
            self._carta_label(self.fr_nn, coperta=True).pack(side="left", padx=4)

        # tavolo
        giocate = {chi: c for chi, c in self.trick}
        for chi, key in ((self.nn, "rete"), (self.human, "tu")):
            c = giocate.get(chi)
            if c is None:
                self.slot[key].config(text="", bg=VUOTO, relief="sunken")
            else:
                self.slot[key].config(text=testo_carta(c), bg=COLORI[c // 10],
                                      relief="raised")

        # mano umana
        for w in self.fr_hand.winfo_children():
            w.destroy()
        for c in sorted(g.players[self.human].hand):
            lbl = self._carta_label(self.fr_hand, carta=c)
            lbl.pack(side="left", padx=4)
            lbl.bind("<Button-1>", lambda e, c=c: self.on_click(c))
            if self.can_play:
                lbl.config(cursor="hand2")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "briscola_model_V4.npz"
    root = tk.Tk()
    App(root, carica_modello(path))
    root.mainloop()