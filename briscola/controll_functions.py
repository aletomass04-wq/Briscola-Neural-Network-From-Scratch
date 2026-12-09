import numpy as np
from nn.network import MLP
from RL.game_to_vector import vectorize,vectorize_for_critic

def agent_nn(game,NN,posto):
    X = vectorize(game,posto)
    mask = np.reshape(game.legal_actions(),(1,40))
    chosen_card = NN.forward(X,mask) # probabilita' delle 40 carte
    return chosen_card



def match_history(game,posto,vector_l,vector_t,flag_bot):
    X = vectorize(game,posto)
    vector_l.append(X.tolist())
    vector_t.append(vectorize_for_critic(game,posto,flag_bot).tolist())
    return vector_l,vector_t


def forward_history(game,posto,vector):
    vec= np.zeros(40)
    vec[game.players[posto].hand] = True
    vector.append(vec.tolist())
    return  vector

def past_net(net_list, NN, max_size=10):
    opp = MLP(163, 40)
    opp.layer_1.W = NN.layer_1.W.copy()
    opp.layer_1.b = NN.layer_1.b.copy()
    opp.layer_2.W = NN.layer_2.W.copy()
    opp.layer_2.b = NN.layer_2.b.copy()
    opp.layer_3.W = NN.layer_3.W.copy()
    opp.layer_3.b = NN.layer_3.b.copy()
    net_list.append(opp)
    if len(net_list) > max_size:
        net_list.pop(0)
    return net_list
