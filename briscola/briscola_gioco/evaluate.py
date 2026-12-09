from briscola_gioco.game import Briscola
from briscola_gioco.my_test import Test
from briscola_gioco.NPC import agente_euristico
from briscola_gioco.NPC import  agente_casuale

def convert(card):
    semi = ["Denari", "Coppe", "Spade", "Bastoni"]
    valori = [
    "Asso", "2", "3", "4", "5",
    "6", "7", "Fante", "Cavallo", "Re"
]

    n = (card  )// 10
    seme = semi[n]
    m = card % 10
    valore = valori[m]
    return seme,valore




def play_game(bot_1, bot_2,seed = None ):
    game = Briscola(seed)

    briscola = game.briscola
    done = False
    turno = False
    bol = True


    while not done:
       if len(game.deck.card) == 1:
           turno = True



       # scelta della carta

       if game.turn == 0:
           carta_scelta = bot_1(game, 0)
       else :
           carta_scelta = bot_2(game, 1)

       # controllo di fine partita
       bol = Test(game.players[0].points + game.players[1].points,game.deck.card,game.players[0].hand,game.players[0].hand,briscola,turno,bol)
       (reward,done) = game.step(carta_scelta)
    return [game.players[0].points,game.players[1].points]


def evaluate_agent(agent,agent_test,n):
    punteggio = [0,0]
    pareggi = 0
    for i in range(n):
        [p1,p2] = play_game(agent,agent_test)

        if p1>p2:
            punteggio = [punteggio[0]+1,punteggio[1]]
        elif p2>p1:
            punteggio = [punteggio[0],punteggio[1]+1]

        else :
            pareggi = pareggi + 1

    for j in range(n):
        [p1,p2] = play_game(agent_test,agent)

        if p1>p2:
            punteggio = [punteggio[0],punteggio[1]+1]
        elif p2>p1:
            punteggio = [punteggio[0]+1,punteggio[1]]

        else :
            pareggi = pareggi + 1
    win_rate = punteggio[0] / (punteggio[0]+punteggio[1] + pareggi)
    pareggi = pareggi / (punteggio[0]+punteggio[1] + pareggi)

    return win_rate,pareggi


if __name__ == "__main__":
    win_rate,pareggi = evaluate_agent(agente_euristico,agente_casuale,500)
    print(f'{win_rate} vs {pareggi}')
