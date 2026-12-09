import random


def rank(c): return c % 10 #valore
def suit(c): return c // 10 #seme
POINTS   = [11, 0, 10, 0, 0, 0, 0, 2, 3, 4]
STRENGTH = [ 9, 0,  8, 1, 2, 3, 4, 5, 6, 7]



def briscola_find(briscola,card):
    n,m = convert(card)
    if n == briscola :
        return True
    else :
        return False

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


def agente_euristico(game,posto):
    mano = game.players[posto].hand
    briscola = game.briscola
    terra = game.table_card
    mano2 = []
    for i in mano:
        j = i % 10

        if briscola_find(briscola,i) == True:
            mano2.append([STRENGTH[j] + 4,i])
        else :
            mano2.append([STRENGTH[j],i])
    mano2.sort(key=lambda riga: riga[0])

    if game.table_card is not None:
        for carta in mano:
            if STRENGTH[carta %10] > STRENGTH[terra %10] and carta // 10 == terra //10 :
                return carta
            if briscola_find(briscola,terra) == False  and STRENGTH[terra % 10] > 7 and briscola_find(briscola,carta) == True:
                return carta

        return mano2[0][1]
    else :
        return mano2[0][1]

def agente_casuale(game,posto):
    mano = game.players[posto].hand
    return random.choice(mano)



def agente_euristico_plus(game, posto):
    # come l'euristico ma tiene conto del punteggio e non spreca briscole per prese povere
    mano = game.players[posto].hand
    avversario = 1 - posto
    briscola_suit = game.briscola_suit
    terra = game.table_card
    punti_miei = game.players[posto].points
    punti_suoi = game.players[avversario].points
    diff = punti_miei - punti_suoi

    def e_briscola(c):
        return suit(c) == briscola_suit

    def punti_carta(c):
        return POINTS[rank(c)]

    def forza_carta(c):
        f = STRENGTH[rank(c)]
        if e_briscola(c):
            f += 10
        return f

    def puo_vincere(carta, terra_card):
        if suit(carta) == suit(terra_card):
            return STRENGTH[rank(carta)] > STRENGTH[rank(terra_card)]
        if e_briscola(carta):
            return True
        if e_briscola(terra_card):
            return False
        return False

    # secondo di mano
    if terra is not None:
        punti_terra = punti_carta(terra)
        vincenti = [c for c in mano if puo_vincere(c, terra)]

        if vincenti:
            # se posso prendo senza briscola
            vincenti_non_briscola = [c for c in vincenti if not e_briscola(c)]
            if vincenti_non_briscola:
                return min(vincenti_non_briscola,
                           key=lambda c: (punti_carta(c), STRENGTH[rank(c)]))

            briscole_vincenti = [c for c in vincenti if e_briscola(c)]
            scarti = [c for c in mano if not e_briscola(c)]
            vale_la_pena = (punti_terra >= 10) or (diff < -10)

            if vale_la_pena or not scarti:
                return min(briscole_vincenti, key=forza_carta)
            return min(scarti, key=lambda c: (punti_carta(c), STRENGTH[rank(c)]))

        # non prendo: scarto la carta peggiore
        non_briscola = [c for c in mano if not e_briscola(c)]
        if non_briscola:
            return min(non_briscola,
                       key=lambda c: (punti_carta(c), STRENGTH[rank(c)]))
        return min(mano, key=forza_carta)

    # primo di mano
    else:
        if diff > 15:
            non_briscola = [c for c in mano if not e_briscola(c)]
            if non_briscola:
                return min(non_briscola,
                           key=lambda c: (punti_carta(c), STRENGTH[rank(c)]))

        non_briscola_forti = [c for c in mano
                              if not e_briscola(c) and STRENGTH[rank(c)] >= 7]
        if non_briscola_forti:
            return max(non_briscola_forti,
                       key=lambda c: (STRENGTH[rank(c)], punti_carta(c)))

        # se sono sotto provo con una briscola bassa
        if diff < -10:
            briscole = [c for c in mano if e_briscola(c)]
            if briscole:
                return min(briscole, key=forza_carta)

        non_briscola = [c for c in mano if not e_briscola(c)]
        if non_briscola:
            return min(non_briscola,
                       key=lambda c: (punti_carta(c), STRENGTH[rank(c)]))
        return min(mano, key=forza_carta)
