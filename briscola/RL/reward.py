def potenziale(game, learn):
    # valore delle briscole in mano, conta di piu' a inizio partita
    STRENGTH = [9, 0, 8, 1, 2, 3, 4, 5, 6, 7]
    seme_briscola = game.briscola_suit

    valore_briscole = 0.0
    for carta in game.players[learn].hand:
        if carta // 10 == seme_briscola:
            valore_briscole += 0.5 + 0.5 * STRENGTH[carta % 10] / 9

    fase = game.deck.remaining() / 34

    return fase * valore_briscole


def reward_3(game, learn, pt, carta_mia,nu):
    POINTS = [11, 0, 10, 0, 0, 0, 0, 2, 3, 4]

    diff_learn = game.players[learn].points - pt[learn]
    punti_mia = POINTS[carta_mia % 10]

    # dopo step() il turno passa a chi ha vinto la presa
    vinto = (game.turn == learn)

    if vinto:
        guadagno = diff_learn - punti_mia
    else:
        guadagno = -punti_mia

    if len(game.players[learn].hand) == 0 and len(game.players[1 - learn].hand) == 0 and game.players[learn].points - game.players[1 - learn].points != 0:
        ind = (game.players[learn].points - game.players[1 - learn].points) / abs(game.players[learn].points - game.players[1 - learn].points)
        return (guadagno / 11)*(1-nu) + ind*nu
    else:
        return (guadagno / 11)*(1-nu)
