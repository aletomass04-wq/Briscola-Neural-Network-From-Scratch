import numpy as np
from nn.network import MLP,Value_Net
from briscola_gioco.game import Briscola
from RL.game_to_vector import vectorize,vectorize_for_critic
from RL.reward import potenziale,reward_3
from briscola_gioco.evaluate import evaluate_agent
from briscola_gioco.NPC import agente_euristico,agente_casuale,agente_euristico_plus
from briscola_gioco.NPC_plus import agente_forte
from controll_functions import agent_nn,match_history,forward_history
rng = np.random.default_rng()

NN = MLP(163,40)
dati = np.load("briscola_model_V4.npz")
NN.layer_1.W = dati["W1"]
NN.layer_1.b = dati["b1"]
NN.layer_2.W = dati["W2"]
NN.layer_2.b = dati["b2"]
NN.layer_3.W = dati["W3"]
NN.layer_3.b = dati["b3"]

np.savez(
   "briscola_model_H.npz",
    W1=NN.layer_1.W,
    b1=NN.layer_1.b,
    W2=NN.layer_2.W,
    b2=NN.layer_2.b,
    W3=NN.layer_3.W,
    b3=NN.layer_3.b,


    )






OPPONENTS = []

_opp_files = ["briscola_model.npz","briscola_model_H.npz","briscola_pool_0.npz","briscola_model_pool_1.npz"]
for _f in _opp_files:
    _opp = MLP(163, 40)
    _dati = np.load(_f)
    _opp.layer_1.W = _dati["W1"]; _opp.layer_1.b = _dati["b1"]
    _opp.layer_2.W = _dati["W2"]; _opp.layer_2.b = _dati["b2"]
    _opp.layer_3.W = _dati["W3"]; _opp.layer_3.b = _dati["b3"]
    OPPONENTS.append(_opp)
    print(f"caricato avversario: {_f}")


def pick_opponent():

    return OPPONENTS[rng.integers(len(OPPONENTS))]

VN = Value_Net(206)
dati = np.load("velue_model_206_V4.npz")
VN.layer_1.W = dati["W1"]
VN.layer_1.b = dati["b1"]
VN.layer_2.W = dati["W2"]
VN.layer_2.b = dati["b2"]
VN.layer_3.W = dati["W3"]
VN.layer_3.b = dati["b3"]




print(f"VN input shape: {VN.layer_1.W.shape[0]}")




def play_self_game(learner,flag_bot,Nu,training = True,seed = None):
    game = Briscola(seed)
    game_H = []
    game_T = []
    forward_H = []
    card_H = []
    done = False
    reward_step = []
    old_probs_H=[]
    old_values_H =[]
    episode_length = 0
    pt = [game.players[0].points,game.players[1].points]

    i = 0
    opp = pick_opponent()
    phi = potenziale(game, learner)
    while not done:
        if game.turn == learner:
            if training is not True:
                carta_scelta = np.argmax(agent_nn(game, NN, learner))
            else:
                match_history(game, learner, game_H, game_T,flag_bot)
                forward_history(game, learner, forward_H)
                X = vectorize(game, learner)
                mask = np.reshape(game.legal_actions(), (1, 40))
                probs = NN.forward(X, mask)[0]
                carta_scelta = rng.choice(40, p=probs)

                # salva prob e value al momento della raccolta
                old_probs_H.append(float(probs[carta_scelta]))
                T_vec = vectorize_for_critic(game, learner,flag_bot)
                old_values_H.append(float(VN.forward(T_vec)[0, 0]))

                card_H.append(carta_scelta)
                episode_length += 1
        else:
            X = vectorize(game, 1 - learner)
            mask = np.reshape(game.legal_actions(), (1, 40))
            probs = opp.forward(X, mask)[0].astype(np.float64)
            T_temp = 1.2
            probs = np.where(probs > 0, probs ** (1.0 / T_temp), 0.0)
            probs = probs / probs.sum()
            carta_scelta = int(rng.choice(40, p=probs))


        if game.turn == learner:
            carta_mia = carta_scelta

        (reward, done) = game.step(carta_scelta)
        if i % 2 == 1:
            r = reward_3(game, learner, pt, carta_mia,Nu)

            reward_step.append(r )
            pt = [game.players[0].points, game.players[1].points]
        i += 1


    reward_step = np.array(reward_step)
    Y_n = np.zeros_like(reward_step)
    gamma = 0.99
    n = 5
    for t in range(len(reward_step)):
        Y_n[t]= 0
        for k in range(n):
            if t + k < len(reward_step):
                Y_n[t] += (gamma ** k) * reward_step[t + k]
            else:
                break



    return forward_H, game_H, Y_n, card_H, game_T, old_probs_H, old_values_H, episode_length,reward_step

def play_game(learner,bot,flag_bot,Nu,training = True,seed = None,p_finale = 0.5):
    game = Briscola(seed)


    if rng.random() < p_finale:
        while game.deck.remaining() > 0:
            p_ff = agent_nn(game, NN, game.turn)[0].astype(np.float64)
            p_ff = p_ff / p_ff.sum()
            game.step(int(rng.choice(40, p=p_ff)))
    game_H = []
    game_T = []
    forward_H = []
    card_H = []
    done = False
    reward_step = []
    old_probs_H=[]
    old_values_H =[]
    episode_length = 0
    pt = [game.players[0].points,game.players[1].points]

    i = 0
    phi = potenziale(game,learner)
    while not done:
        if game.turn == learner:
            if training is not True:
                carta_scelta = np.argmax(agent_nn(game, NN, learner))
            else:
                match_history(game, learner, game_H, game_T,flag_bot)
                forward_history(game, learner, forward_H)
                X = vectorize(game, learner)
                mask = np.reshape(game.legal_actions(), (1, 40))
                probs = NN.forward(X, mask)[0]
                carta_scelta = rng.choice(40, p=probs)

                # salva prob e value al momento della raccolta
                old_probs_H.append(float(probs[carta_scelta]))
                T_vec = vectorize_for_critic(game, learner,flag_bot)
                old_values_H.append(float(VN.forward(T_vec)[0, 0]))

                card_H.append(carta_scelta)
                episode_length += 1
        else:
            carta_scelta = bot(game, 1 - learner)
        if game.turn == learner:
            carta_mia = carta_scelta

        (reward, done) = game.step(carta_scelta)
        if i % 2 == 1:
            r = reward_3(game, learner, pt, carta_mia,Nu)
            reward_step.append(r )
            pt = [game.players[0].points, game.players[1].points]
        i += 1


    reward_step = np.array(reward_step)
    Y_n = np.zeros_like(reward_step)
    gamma = 0.99
    n = 5
    for t in range(len(reward_step)):
        Y_n[t]= 0
        for k in range(n):
            if t + k < len(reward_step):
                Y_n[t] += (gamma ** k) * reward_step[t + k]
            else:
                break



    return forward_H, game_H, Y_n, card_H, game_T, old_probs_H, old_values_H, episode_length,reward_step

def agent_eval(game, posto):
    return int(np.argmax(agent_nn(game, NN, posto)))
POOL_NET = MLP(163, 40)
_dati_pool = np.load("briscola_model.npz")
POOL_NET.layer_1.W = _dati_pool["W1"]
POOL_NET.layer_1.b = _dati_pool["b1"]
POOL_NET.layer_2.W = _dati_pool["W2"]
POOL_NET.layer_2.b = _dati_pool["b2"]
POOL_NET.layer_3.W = _dati_pool["W3"]
POOL_NET.layer_3.b = _dati_pool["b3"]


def agent_eval_pool(game, posto):
    return int(np.argmax(agent_nn(game, POOL_NET, posto)))




def update_with_A2C(N_match, nu, beta, nu_vn,Nu, epoch=4, eps_clip=0.2,
                    gamma=1, lam=0.95, flag_bot=2):
    X, M, Y, C, T = [], [], [], [], []
    OLD_PROBS, OLD_VALUES, EP_LENGTHS, R_STEP = [], [], [], []

    for i in range (N_match):


        learner = i%2
        if flag_bot == 0:
            output= play_game(learner,agente_forte,flag_bot,Nu)
        elif flag_bot == 1:
            output  = play_self_game(learner,flag_bot,Nu)
        elif flag_bot == 2:
            output  = play_game(learner,agente_euristico,flag_bot,Nu)
        else:
            output  = play_self_game(learner,flag_bot,Nu)

        forward_H, game_H, Y_n, card_H, game_T, old_probs_H, old_values_H, ep_len,reward_step = output




        # maschere, stati (163) ed esiti di tutte le partite
        M.extend(forward_H)
        X.extend(game_H)
        Y.extend(Y_n)
        C.extend(card_H)
        OLD_VALUES.extend(old_values_H)
        R_STEP.extend(reward_step)

        T.extend(game_T)
        EP_LENGTHS.append(ep_len)
        OLD_PROBS.extend(old_probs_H)



    M = np.array(M)
    X = np.array(X)
    X = X.reshape(-1, 163)
    Y = np.array(Y)
    C = np.array(C)
    a = np.array(C)  # vettore delle mosse
    T = np.array(T)
    R_STEP = np.array(R_STEP, dtype=np.float64)
    T = T.reshape(-1,206)
    OLD_PROBS = np.array(OLD_PROBS, dtype=np.float64)
    OLD_VALUES = np.array(OLD_VALUES, dtype=np.float64)


    P = NN.forward(X,M)
    N = X.shape[0]

    V = VN.forward(T)
    V = V.flatten()

    # GAE
    N = X.shape[0]
    rows = np.arange(N)
    advantages = np.zeros(N)
    indx = 0

    for ep_len in EP_LENGTHS:
        ep_r = R_STEP[indx:indx + ep_len]
        ep_V = OLD_VALUES[indx:indx + ep_len]
        ep_V_next = np.append(ep_V[1:], 0.0)
        deltas = ep_r + gamma * ep_V_next - ep_V
        adv = 0.0
        for t in reversed(range(ep_len)):
            adv = deltas[t] + gamma * lam * adv
            advantages[indx + t] = adv
        indx += ep_len



    returns = advantages + OLD_VALUES
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # aggiornamento PPO
    N = X.shape[0]
    rows = np.arange(N)
    a = np.array(C)

    for ep in range(epoch):
        P = NN.forward(X,M)
        new_probs = P[rows,a]
        ratio = new_probs / (OLD_PROBS + 1e-8)

        surr1 = ratio * advantages
        surr2 = np.clip(ratio, 1 - eps_clip, 1 + eps_clip) * advantages

        use_unclipped = (surr1 <= surr2)
        weight = np.where(use_unclipped, -advantages * ratio, 0.0)

        delta = np.zeros_like(P)
        delta[rows, a] = weight / (N * (new_probs + 1e-8))
        # entropia
        entropy = (beta / N) * np.log(P + 1e-12) * M
        delta = delta + entropy

        V = VN.forward(T).flatten()
        delta_v = (2 * (V - returns) / N).reshape(-1, 1)

        VN.backward(nu_vn, delta_v)
        NN.backward(nu, delta)

    V_final = VN.forward(T).flatten()
    mse_final = float(np.mean((V_final - returns) ** 2))
    return float(R_STEP.sum() / N_match), mse_final, float(np.var(returns)), returns














def training_A2C(nu ,beta ,nu_vn ,warm_up = False):


    n =3000
    arr = np.array([0]*(int(n*0.4)) + [1]*(int(n*0.6)) + [2]*(int(n*0)))
    np.random.shuffle(arr)
    Nu = 0.1
    for i in range (3000):
        Nu = min(1.0, 0.1 + 0.9*(i / n))

        beta_t = beta * max(0.1, 1 - i / (0.75 * n))
        w0 = np.linalg.norm(NN.layer_1.W)
        Ym, Mv, Vy, Y = update_with_A2C(1024, nu, beta_t, nu_vn,Nu, epoch=2, flag_bot=int(arr[i]))
        if i%100 == 0:
            print(f"iter {i}: R={Ym:.3f}  MSE_V={Mv:.3f}  VarY={Vy:.3f}  β={beta_t:.4f} ")
            print(f"|W1| {w0:.4f} -> {np.linalg.norm(NN.layer_1.W):.4f}")

        if i % 500 == 0:

            w,p = evaluate_agent(agent_eval,agent_eval_pool,5000)
            w1,p1 = evaluate_agent(agent_eval,agente_euristico,5000)
            w3,p3  =evaluate_agent(agent_eval,agente_forte,5000)
            print(f'{w} win rate vs pool')
            print(f'{w1} win rate vs euristico')
            print(f'{w3} win rate vs forte')


        if i == 200:
            np.savez(
                    "briscola_pool_0.npz",
                    W1=NN.layer_1.W,
                    b1=NN.layer_1.b,
                    W2=NN.layer_2.W,
                    b2=NN.layer_2.b,
                    W3=NN.layer_3.W,
                    b3=NN.layer_3.b
                    )
        if i == 2400:
                    np.savez(
                            "briscola_model_pool_1.npz",
                            W1=NN.layer_1.W,
                            b1=NN.layer_1.b,
                            W2=NN.layer_2.W,
                            b2=NN.layer_2.b,
                            W3=NN.layer_3.W,
                            b3=NN.layer_3.b
                            )








    w1,p = evaluate_agent(agent_eval,agente_casuale,10000)
    if w1 > 0  :

        np.savez(
        "briscola_model_V4.npz",
        W1=NN.layer_1.W,
        b1=NN.layer_1.b,
        W2=NN.layer_2.W,
        b2=NN.layer_2.b,
        W3=NN.layer_3.W,
        b3=NN.layer_3.b
        )
    np.savez(
    "velue_model_206_V4.npz",
    W1=VN.layer_1.W,
    b1=VN.layer_1.b,
    W2=VN.layer_2.W,
    b2=VN.layer_2.b,
    W3=VN.layer_3.W,
    b3=VN.layer_3.b,


    )
def test():
    training_A2C(4e-4, 0.02, 4e-4, True)
    w,p = evaluate_agent(agent_eval,agente_casuale,10000)
    w1,p1 = evaluate_agent(agent_eval,agente_euristico_plus,10000)
    print(w,w1)

if __name__ == "__main__":
    test()
