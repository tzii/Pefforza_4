# Prestazioni, Limiti, Miglioramenti Futuri e Glossario

> 🇬🇧 [English version](../limitations_and_future.md)

Questo modulo riassume il lavoro sulle prestazioni di Pefforza, i limiti
attuali, la roadmap di miglioramento e un glossario dei termini del progetto.

---

## 1. Prestazioni e scalabilità

1. **Bitboard**: `BitPosition` memorizza una posizione come due interi (sette
   bit per colonna, uno sentinella). Vittorie, minacce e mosse legali sono
   pochi shift e maschere invece di scansioni di array, e questo rende il
   livello `hard` un ordine di grandezza più veloce della baseline a matrice
   a cui è vincolato.
2. **Lookup dell'opening book**: il book è un array ordinato di 661k chiavi
   canoniche (1,06 MiB compressi, caricato una volta) che copre tutte le
   posizioni lungo le linee dell'IA fino al ply 17 e tutte le posizioni
   raggiungibili fuori book fino al ply 8; un lookup è una ricerca binaria,
   risolta in molto meno di un millisecondo.
3. **Dimostrazioni alternate alla radice**: oltre il book, `solve_root` dà a
   ogni mossa radice non ancora risolta un budget di nodi che cresce
   geometricamente, così una dimostrazione di vittoria economica non resta
   bloccata dietro confutazioni costose. Sulle linee di gioco dell'oracolo
   la dimostrazione più lenta è scesa da 9,5 s a meno di 3 s.
4. **Transposition table canonica per simmetria**: una posizione e la sua
   speculare condividono un'unica voce di una tabella a dimensione fissa,
   compattata in array di interi paralleli.
5. **Superficie della scacchiera in cache in Pygame**: la scacchiera statica
   viene pre-renderizzata una volta per mossa; le animazioni di caduta
   copiano solo quella superficie più un cerchio per frame, eliminando lo
   sfarfallio.
6. **Ordinamento delle mosse dal centro**: le ricerche provano
   `[3, 2, 4, 1, 5, 0, 6]` (poi per numero di "spot" vincenti), così
   l'alpha-beta taglia presto i rami peggiori.

---

## 2. Limiti noti

1. **Posizioni fuori dal book**: il book copre ogni posizione fino al ply 8
   (incluse tutte le 67.557 posizioni del database a 8 ply di John Tromp) e
   ogni posizione che l'IA `impossible` può raggiungere lungo le proprie
   linee fino al ply 17. Se entra in una partita già iniziata oltre il ply 8
   fuori dalle proprie linee (ad esempio su una scacchiera fisica ai ply
   9-12), alcune posizioni possono non rientrare nel budget e la mossa è il
   ripiego tatticamente sicuro. Le tabelle del README, generate da
   `benchmarks/scorecard.json`, riportano i dati del runner di CI, comprese
   le 3.000 posizioni fuori dal book del set held-out. Ogni mossa di ripiego
   viene registrata nel log a livello INFO
   (`impossible: no proof within ... s at ply ...`), così una partita mostra
   quando il livello non stava giocando una mossa dimostrata.
2. **Senza la ricerca compilata, le dimostrazioni dipendono dalla CPU**:
   oltre il book una mossa è dimostrata solo se la dimostrazione rientra nel
   budget di 3 s. Con la ricerca compilata la mossa più lenta delle linee di
   gioco dell'oracolo richiede 0,019 s sul runner di CI e la più lenta del
   set held-out 0,24 s (`benchmarks/scorecard.json`). La ricerca in Python
   puro, usata quando l'estensione non è stata compilata o con
   `PEFFORZA_PURE_PYTHON=1`, è molto più lenta: prima che la 0.7.0
   migliorasse la tabella delle trasposizioni, una posizione delle linee di
   gioco (`444443333147667773`, circa 7 ms in C) richiedeva lì 4,3 s su un
   Ryzen 5 5600X e finiva al ripiego, e sul runner di CI 27 delle 1.000
   posizioni held-out perdevano il valore.
3. **La vittoria più rapida oltre il book richiede la ricerca compilata**:
   dopo aver dimostrato una vittoria o una sconfitta, `impossible` usa il
   budget residuo della mossa per trovare la vittoria più rapida o la
   sconfitta più lenta, conservando la mossa dimostrata in caso di timeout.
   La ricerca in Python puro è troppo lenta per farlo e si ferma alla
   dimostrazione vittoria / pareggio / sconfitta: ogni partita vinta resta
   vinta, ma non sempre per la via più breve (`strong=True` su `ExactAgent`
   forza il raffinamento).
4. **La visione è testata su scene disegnate**: localizzazione e adattamento
   alla luce sono verificati su scacchiere sintetiche con prospettiva,
   disordine e luce fioca, ma il repository non contiene ancora foto reali
   della webcam (la suite le testa automaticamente quando vengono aggiunte
   in `tests/fixtures/vision/`).
5. **Ipotesi della localizzazione**: la calibrazione automatica si aspetta
   una cornice blu con almeno l'~85% dei fori visibili; occlusioni pesanti o
   un colore insolito della scacchiera richiedono la calibrazione manuale a
   quattro click.
6. **Movimenti di camera o scacchiera**: la rilocalizzazione automatica
   (`BoardDetector.relocalize`, attiva di default in `pefforza-physical`,
   disattivabile con `--no-auto-relocalize`) rileva gli spostamenti e
   aggiorna la matrice prospettica automaticamente quando la cornice blu è
   visibile; scacchiere non blu o calibrate solo a mano richiedono comunque
   un riavvio se spostate.
7. **Il livello neurale è un'imitazione**: la CNN è distillata dalle
   etichette esatte del solver ed è molto più forte della vecchia policy
   PPO, ma non è perfetta (vedi il README per il suo punteggio sul set
   held-out) e di proposito non è avvolta dalla safety net, così mostra ciò
   che la rete ha davvero imparato. Non viene valutata sull'oracolo, su una
   parte del quale è stata addestrata: il set held-out non ha posizioni in
   comune con il suo insieme di addestramento.
8. **Avvio del modello**: importare Stable-Baselines3/PyTorch per un
   checkpoint `.zip` del livello `neural` aggiunge circa 1-2 s all'avvio.
   Esportare il checkpoint con `python -m pefforza.agent.onnx_export` e
   passare `--model ...onnx` (con l'extra opzionale `onnx`) esegue
   l'inferenza tramite `onnxruntime` senza importare PyTorch.

---

## 3. Roadmap

| Priorità | Miglioramento | Perché | File | Rischio |
|:---|:---|:---|:---|:---|
| **P1** | **Foto reali della webcam nei test** | Verificare la visione su luce, riflessi e scacchiere reali, non solo su scene disegnate. | `tests/fixtures/vision/` | Basso |

Completati rispetto alla roadmap precedente: copertura dell'opening book
fuori linea fino al ply 8 (100% del database a 8 ply di Tromp), export ONNX
e inferenza neurale senza PyTorch (`pefforza.agent.onnx_export`), gioco
perfetto nel browser (opening book e bitboard solver in `website/`),
soluzione forte oltre il book (`strong=True`), rilocalizzazione continua,
calibrazione automatica dei colori (adattamento alla luce), rilevamento
automatico degli angoli della scacchiera, addestramento neurale guidato
dal solver e opening book esatto.

---

## 4. Glossario

| Termine | Significato | Dove |
|:---|:---|:---|
| **Bitboard** | Posizione codificata come interi, un bit per cella, così le regole diventano operazioni sui bit. | `agent/search/bitboard.py` |
| **Opening book** | Tabella precalcolata di mosse perfette per le posizioni iniziali, generata offline da un solver nativo. | `agent/search/book.py` |
| **Oracolo** | Posizioni con il punteggio esatto di ogni colonna, usate per valutare gli agenti mossa per mossa. | `agent/oracle.py` |
| **Mossa che conserva il valore** | Mossa che mantiene l'esito teorico (una partita vinta resta vinta, una patta resta patta). | `agent/oracle.py` |
| **Mossa esattamente ottimale** | Mossa che conserva il valore e vince nel modo più rapido o perde nel modo più lento. | `agent/oracle.py` |
| **Soluzione debole / forte** | Calcolare solo vittoria/pareggio/sconfitta oppure la distanza esatta dalla fine. | `agent/search/perfect.py` |
| **Transposition table** | Cache dei risultati di ricerca indicizzata per posizione, condivisa tra ordini di mosse diversi. | `agent/search/perfect.py` |
| **Negamax** | Minimax per giochi a somma zero basato su max(a, b) = -min(-a, -b). | `agent/minimax.py`, `agent/search/` |
| **Tactical safety net** | Protezione deterministica a 1 ply: prendi una vittoria immediata, altrimenti blocca una minaccia immediata. | `agent/minimax.py` |
| **Distillazione** | Addestrare una rete a imitare un insegnante più forte (qui le etichette del solver esatto). | `agent/train.py` |
| **PPO** | Proximal Policy Optimization, l'algoritmo di reinforcement learning usato per il fine-tuning. | `agent/train.py` |
| **Gymnasium** | Successore mantenuto di OpenAI Gym, l'API standard per ambienti RL. | `envs/connect4_env.py` |
| **Warp prospettico / omografia** | Trasformazione 3 x 3 che porta la vista inclinata della camera a un rettangolo frontale. | `vision/board_detector.py` |
| **Reticolo dei fori** | Griglia 6 x 7 dei centri dei fori usata per localizzare la scacchiera automaticamente. | `vision/board_detector.py` |
