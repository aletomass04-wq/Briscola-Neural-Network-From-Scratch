import numpy as np



def vectorize(game,sit):
# mano NN
    vec= np.zeros(40)
    vec[game.players[sit].hand] = True
# carta in tavola
    table = np.zeros(40)
    if game.table_card is not None:
        table[game.table_card] = True

# briscola
    briscola_vet = np.zeros(40)
    briscola_vet[game.briscola_card] = True

# carte uscite
    if len(game.deck.card) != 40:
        seen_card = game.seen.copy()
        seen_card2= game.seen.copy()
        if game.table_card is not None:
            seen_card[game.table_card] = False
    else:
        seen_card = np.zeros(40)
        seen_card2 = np.zeros(40)

    p_ML = game.players[sit].points / 120
    p_Train = game.players[1-sit].points /120
    Ndeck_cards =(40 - np.sum(seen_card2)-len(game.players[sit].hand)-len(game.players[1-sit].hand)) / 40

    vector  = np.hstack((vec,table,briscola_vet,seen_card,p_ML,p_Train,Ndeck_cards))
    return np.reshape(vector,(1,163))

def vectorize_for_critic(game,sit,flag_bot):
    # mano players
    vec_p = np.zeros(40)
    vec_p[game.players[sit].hand] = True
    # mano avversario
    vec_t = np.zeros(40)
    vec_t[game.players[1-sit].hand] = True

    table = np.zeros(40)
    if game.table_card is not None:
        table[game.table_card] = True

    briscola_vet = np.zeros(40)
    briscola_vet[game.briscola_card] = True

# carte uscite
    if len(game.deck.card) != 40:
        seen_card = game.seen.copy()
        seen_card2= game.seen.copy()
        if game.table_card is not None:
            seen_card[game.table_card] = False
    else:
        seen_card = np.zeros(40)
        seen_card2 = np.zeros(40)

    p_ML = game.players[sit].points / 120
    p_Train = game.players[1-sit].points /120
    Ndeck_cards =(40 - np.sum(seen_card2)-len(game.players[sit].hand)-len(game.players[1-sit].hand)) / 40

    # tipo di avversario
    opp_id = np.zeros(3)
    opp_id[flag_bot] = True


    vector  = np.hstack((vec_p,table,briscola_vet,seen_card,p_ML,p_Train,Ndeck_cards,vec_t,opp_id))
    return np.reshape(vector,(1,206))
