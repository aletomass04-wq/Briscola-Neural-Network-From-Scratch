# Briscola RL

An agent that plays two-player Briscola (a traditional Italian card game), trained with PPO. The neural network, backpropagation and the Adam optimizer are all written by hand in NumPy, with no PyTorch or similar frameworks.


## Results

Model `briscola_model_V4.npz`, always playing the most probable card. The starting player alternates; percentages are over all games played, draws included.

| Opponent | Games | Wins | Draws |
|---|---:|---:|---:|
| Random | 2000 | 92.7% | 0.5% |
| Heuristic | 2000 | 74.3% | 1.9% |
| Heuristic plus | 2000 | 79.1% | 1.6% |
| Strong agent | 1000 | 64.0% | 2.4% |

## How to try it

```bash
git clone https://github.com/aletomass04-wq/Briscola-Neural-Network-From-Scratch.git
cd Briscola-Neural-Network-From-Scratch
pip install -r requirements.txt
cd briscola
python play.py
```

Commands must be run from inside `briscola/`, because imports are resolved from there. On Linux the GUI may require `sudo apt install python3-tk`.

Other commands:

```bash
python play.py briscola_model_H.npz    # play against another model
python -m briscola_gioco.evaluate      # heuristic vs random
python train_partita.py                # training on the full game
python train_finale.py                 # training on the endgame only
```

Both training scripts start from `briscola_model_V4.npz` and the critic `velue_model_206_V4.npz`, and overwrite them when they finish.

## How it works

**State.** The actor receives 163 inputs: four 40-dim one-hot vectors (hand, card on the table, trump card, cards already played), plus both players' points and the fraction of the deck still remaining. The critic receives 206 inputs, because it also sees the opponent's hand and which type of opponent it is facing. Since the critic is only used during training, it can "cheat" without the final policy taking advantage of it.

**Networks.** The actor is an MLP 163 → 256 → 256 → 40 with a softmax masked to the cards in hand. The critic is an MLP 206 → 128 → 128 → 1. The backward pass and Adam live in `nn/`, and `nn/gradient_check.py` compares them against finite differences (relative error around 1e-10).

**Reward.** At each trick the reward equals the points won or lost divided by 11, and a ±1 is added at the end of the game. During training the weight gradually shifts from per-trick points to the final outcome. I did this because, with the original reward function, the model tended to spend trump threes and aces to grab a few points early in the game. With this schedule, towards the end of training the signal comes almost entirely from winning or losing, which helped fix the problem.

**Training.** 3000 iterations of 1024 games each, with GAE advantages and PPO updates with clipping at 0.2 and a decaying entropy bonus.

After 3000 iterations training only against a bot that plays randomly, the model beat it about 85% of the time. I then switched to a pool of different opponents: older versions of the network and three heuristic bots.

Finally, I noticed that it made a few mistakes in the endgame, where with three cards in hand the game becomes deterministic. So I trained it on the endgame only (`train_finale.py`) against the strong agent, which improved its win rate against the strong agent by about 1.5 percentage points.


## Files

```
briscola/
├── briscola_gioco/   rules (game.py), baseline agents, evaluation
├── nn/               layers, networks, Adam, gradient check
├── RL/               state encoding and reward
├── train_partita.py  PPO training on the full game
├── train_finale.py   PPO training on the endgame only
├── play.py           GUI
└── *.npz             weights (V4 is the final model, briscola_model.npz the first, smaller version)
```

## Limitations

- Two-player Briscola only.
- Against the strong agent it wins 64% of games: there is room for improvement, especially in the opening.

## License

MIT
