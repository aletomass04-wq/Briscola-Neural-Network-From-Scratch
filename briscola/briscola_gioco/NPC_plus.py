import random
from briscola_gioco.game import POINTS, STRENGTH, hand_winner, rank, suit

#parametri
LAMBDA = 0.5            # quanto pesa spendere una carta buona
BETA = 0.0              # bonus se prendo la mano, provato ma non aiuta
BONUS_BRISCOLA = 16.0
PESO_FORZA_NORMALE = 0.4
PESO_FORZA_BRISCOLA = 0.8
USA_FINALE_ESATTO = True


#  valore carte
def _valori_carte(bs):
    # quanto mi costa giocare ogni carta
    val = []
    for c in range(40):
        r = rank(c)
        if suit(c) == bs:
            v = BONUS_BRISCOLA + POINTS[r] + PESO_FORZA_BRISCOLA * STRENGTH[r]
        else:
            v = POINTS[r] + PESO_FORZA_NORMALE * STRENGTH[r]
        val.append(v)
    return val


#risposta
def _utilita_risposta(c, T, bs, val):
    punti = POINTS[rank(T)] + POINTS[rank(c)]
    vinco = not hand_winner(T, c, bs)
    swing = punti if vinco else -punti
    return swing - LAMBDA * val[c] + (BETA if vinco else 0.0)


def _risposta(mano, T, bs, val):
    miglior, migliori = None, []
    for c in mano:
        u = _utilita_risposta(c, T, bs, val)
        if miglior is None or u > miglior + 1e-9:
            miglior, migliori = u, [c]
        elif abs(u - miglior) <= 1e-9:
            migliori.append(c)
    return random.choice(migliori)


#apertura
def _carte_non_uscite(game, posto):
    # carte che l'avversario puo' avere in mano
    mia = set(game.players[posto].hand)
    pool = [c for c in range(40) if not game.seen[c] and c not in mia]
    if game.deck.remaining() > 0:

        pool = [c for c in pool if c != game.briscola_card]
    return pool


def _apertura(game, posto, mano, bs, val, n_campioni):
    pool = _carte_non_uscite(game, posto)
    k = min(len(game.players[1 - posto].hand), len(pool))
    punteggi = {c: 0.0 for c in mano}

    for _ in range(n_campioni):
        mano_avv = random.sample(pool, k)
        for c in mano:
            r = _risposta(mano_avv, c, bs, val)
            punti = POINTS[rank(c)] + POINTS[rank(r)]
            vinco = hand_winner(c, r, bs)
            punteggi[c] += (punti if vinco else -punti) + (BETA if vinco else 0.0)

    for c in mano:
        punteggi[c] = punteggi[c] / n_campioni - LAMBDA * val[c]

    miglior = max(punteggi.values())
    return random.choice([c for c in mano if punteggi[c] >= miglior - 1e-9])


#  finale esatto
def _valori_mosse(mine, theirs, table, me_to_move, bs, memo):
    # valore di ogni carta = miei punti futuri - suoi punti futuri (minimax)
    hand = mine if me_to_move else theirs
    out = {}
    for c in hand:
        resto = tuple(x for x in hand if x != c)
        nm, nt = (resto, theirs) if me_to_move else (mine, resto)
        if table is None:
            out[c] = _solve(nm, nt, c, not me_to_move, bs, memo)
        else:
            punti = POINTS[rank(table)] + POINTS[rank(c)]
            apre_io = not me_to_move
            apritore_vince = hand_winner(table, c, bs)
            vince_io = apre_io if apritore_vince else me_to_move
            gain = punti if vince_io else -punti
            out[c] = gain + _solve(nm, nt, None, vince_io, bs, memo)
    return out


def _solve(mine, theirs, table, me_to_move, bs, memo):
    if not mine and not theirs and table is None:
        return 0
    key = (mine, theirs, table, me_to_move)
    if key not in memo:
        v = _valori_mosse(mine, theirs, table, me_to_move, bs, memo)
        memo[key] = max(v.values()) if me_to_move else min(v.values())
    return memo[key]


def _finale_esatto(game, posto, mano, bs, val):
    mia = set(mano)
    avv = [c for c in range(40) if not game.seen[c] and c not in mia]
    if len(avv) != len(game.players[1 - posto].hand):
        return None
    v = _valori_mosse(tuple(sorted(mano)), tuple(sorted(avv)),
                      game.table_card, True, bs, {})
    miglior = max(v.values())
    # a parita' gioco la carta che vale meno
    candidate = [c for c in mano if v[c] >= miglior]
    return min(candidate, key=lambda c: val[c])


# agente
def agente_forte(game, posto, n_campioni=40, eps=0):
    # eps = probabilita' di giocare a caso, per non renderlo troppo prevedibile in training
    mano = list(game.players[posto].hand)
    if len(mano) == 1:
        return mano[0]
    if eps > 0 and random.random() < eps:
        return random.choice(mano)

    bs = game.briscola_suit
    val = _valori_carte(bs)

    if USA_FINALE_ESATTO and game.deck.remaining() == 0:
        scelta = _finale_esatto(game, posto, mano, bs, val)
        if scelta is not None:
            return scelta

    if game.table_card is not None:
        return _risposta(mano, game.table_card, bs, val)
    return _apertura(game, posto, mano, bs, val, n_campioni)