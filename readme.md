# Briscola RL

Un agente che gioca a Briscola a due, addestrato con PPO. Rete neurale, backpropagation e Adam li ho scritti a mano in NumPy, senza PyTorch o simili.


## Risultati

Modello `briscola_model_V4.npz`, che gioca sempre la carta più probabile. Chi inizia si alterna; la percentuale è sul totale delle partite, pareggi compresi.

| Avversario | Partite | Vittorie | Pareggi |
|---|---:|---:|---:|
| Casuale | 2000 | 92,7% | 0,5% |
| Euristico | 2000 | 74,3% | 1,9% |
| Euristico plus | 2000 | 79,1% | 1,6% |
| Agente forte | 1000 | 64,0% | 2,4% |

## Come provarlo

```bash
git clone https://github.com/aletomass04-wq/Briscola-Neural-Network-From-Scratch.git
cd Briscola-Neural-Network-From-Scratch
pip install -r requirements.txt
cd briscola
python play.py
```

I comandi vanno lanciati da dentro `briscola/`, perché gli import partono da lì. Su Linux per la GUI può servire `sudo apt install python3-tk`.

Altri comandi:

```bash
python play.py briscola_model_H.npz    # gioca contro un altro modello
python -m briscola_gioco.evaluate      # euristico contro casuale
python train_partita.py                # training sulla partita intera
python train_finale.py                 # training solo sul finale
```

Entrambi i training ripartono da `briscola_model_V4.npz` e dal critico `velue_model_206_V4.npz`, e alla fine li sovrascrivono.

## Come funziona

**Stato.** L'attore riceve 163 numeri: quattro one-hot da 40 (mano, carta in tavola, briscola, carte uscite), più i punti dei due giocatori e quanta parte del mazzo resta. Il critico ne riceve 206, perché vede anche la mano dell'avversario e che tipo di avversario sta affrontando. Siccome serve solo in training, può "barare" senza che la policy finale ne approfitti.

**Reti.** L'attore è un MLP 163 → 256 → 256 → 40 con softmax mascherata sulle carte in mano. Il critico è un MLP 206 → 128 → 128 → 1. Il backward e Adam sono in `nn/`, e `nn/gradient_check.py` li confronta con le differenze finite (errore relativo intorno a 1e-10).

**Reward.** A ogni presa la reward vale i punti presi o persi divisi per 11, e a fine partita si aggiunge ±1. Durante il training il peso si sposta gradualmente dai punti della singola presa al risultato finale. L'ho fatto perché, a causa della reward function, il modello tendeva a usare tre e assi di briscola per prendere pochi punti a inizio partita. Con questa soluzione, verso fine training il segnale viene quasi esclusivamente da vittoria o sconfitta, e questo ha aiutato a risolvere il problema.

**Training.** Ci sono 3000 iterazioni da 1024 partite, con vantaggi GAE e aggiornamento PPO con clip a 0.2 e bonus di entropia decrescente.

Dopo 3000 iterazioni in cui il modello si è allenato solo contro il bot che gioca casualmente, lo batteva circa l'85% delle volte. Dopodiché sono passato a un pool di avversari diversi, tra versioni vecchie della rete e tre bot euristici.

Alla fine ho notato che sul finale sbagliava qualche mossa che, con tre carte in mano, diventa deterministica. Allora l'ho allenato solo sul finale (`train_finale.py`) contro l'agente forte: il miglioramento è stato di circa 1,5 punti percentuali di win rate contro l'agente forte.


## File

```
briscola/
├── briscola_gioco/   regole (game.py), agenti di confronto, valutazione
├── nn/               layer, reti, Adam, gradient check
├── RL/               codifica dello stato e reward
├── train_partita.py  training PPO sulla partita intera
├── train_finale.py   training PPO solo sul finale
├── play.py           GUI
└── *.npz             pesi (V4 è il modello finale, briscola_model.npz la prima versione più piccola)
```

## Limiti

- Solo Briscola a due.
- Contro l'agente forte vince il 64% delle partite: c'è margine, soprattutto in apertura.

<!-- Prossimi passi, se ne hai -->

## Licenza

MIT
