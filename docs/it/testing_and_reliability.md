# Strategia di Test, Gestione degli Errori e Affidabilità

> 🇬🇧 [English version](../testing_and_reliability.md)

Come vengono testate le funzionalità di Pefforza, come vengono contenuti gli
errori a runtime e le considerazioni di affidabilità e sicurezza del design.

---

## 1. Strategia di test

La suite usa `pytest` con la copertura (`pytest-cov`). Ogni test è
**headless**: non servono webcam, dispositivi audio, display o modelli
addestrati. Pygame gira con il driver SDL "dummy", l'input umano è simulato
e la camera è sostituita da finti oggetti o da scacchiere disegnate nel
codice.

```bash
python -m pytest --cov=pefforza
```

La CI esegue la suite su Python 3.10-3.13 (Ubuntu) e su Windows e macOS; un
solo job esegue ruff, e mypy per Python 3.12+ e ognuno di quei sistemi; i job
3.10 e 3.11 eseguono mypy per conto proprio, con la NumPy meno recente che
installano. La CI
impone una soglia minima di copertura (`fail_under` in `pyproject.toml`, un
"cricchetto" che può solo salire). Ogni job deve
compilare il nucleo di ricerca in C; uno (Ubuntu, Python 3.10) esegue
invece l'intera suite sulla ricerca in Python puro
(`PEFFORZA_PURE_PYTHON=1`). Un job separato costruisce la wheel, la
installa in un venv pulito e verifica i console script, il checkpoint
incluso, l'opening book e il nucleo compilato contro la ricerca Python
(`scripts/check_csolver.py`), e installa anche la sdist senza un
compilatore C funzionante per verificare che il ripiego in Python puro si
installi e giochi. Il job `wheels` costruisce le wheel di rilascio con
cibuildwheel su Linux (x86_64, aarch64), Windows e macOS (arm64, x86_64)
ed esegue lo stesso controllo su ciascuna.

### File di test

| File di test | Area | Cosa verifica |
|:---|:---|:---|
| [test_rules.py](../../tests/test_rules.py) | Logica pura | Vittorie in ogni direzione, colonne piene, cambio di prospettiva. |
| [test_connect4_env.py](../../tests/test_connect4_env.py) | Ambiente Gymnasium | `step()`, penalità per mosse illegali, vittorie e pareggi. |
| [test_minimax.py](../../tests/test_minimax.py) | Baseline a matrice | Ricerca a profondità fissa, budget di tempo, iterative deepening. |
| [test_bitboard_search.py](../../tests/test_bitboard_search.py) | Motore `hard` | Test differenziali contro la baseline (stesso punteggio e mossa), con/senza TT, con specchiatura. |
| [test_perfect_solver.py](../../tests/test_perfect_solver.py), [test_exact_agent.py](../../tests/test_exact_agent.py) | Solver esatto | Punteggi esatti, potatura delle minacce, simmetria, garanzie di `solve_root`. |
| [test_csolver.py](../../tests/test_csolver.py) | Nucleo di ricerca compilato | Stessi punteggi **e stesso numero di nodi** della ricerca Python su posizioni dell'oracolo e held-out (con una tabella da 2^10 con collisioni e una da 2^16), stesse decisioni di `analyze` e `solve_root`, limiti di nodi, scadenze, rilascio del GIL e rifiuto delle chiamate concorrenti, validazione degli argomenti, scelta del backend, un'estensione non caricabile segnalata nel log. Viene saltato senza l'estensione, salvo con `PEFFORZA_REQUIRE_CSOLVER=1` (impostato in CI). |
| [test_opening_book.py](../../tests/test_opening_book.py) | Opening book | Formato, lookup specchiati, file corrotti, **chiusura** (seguendo il proprio book l'IA non ne esce mai prima del ply 17, qualunque cosa giochi l'avversario), integrazione nel livello. |
| [test_oracle.py](../../tests/test_oracle.py) | Oracolo esatto | Insieme ben formato, **ogni mossa del book esattamente ottimale** contro punteggi indipendenti, `impossible` perfetto sul finale, CLI. |
| [test_tromp.py](../../tests/test_tromp.py) | Verità esterna | I checksum dei dataset sono imposti (un file modificato viene rifiutato), il decoder `.Z` fa il giro completo e rifiuta flussi corrotti, il parsing delle righe rifiuta pedine sospese e posizioni già vinte, le 67.557 posizioni di Tromp sono esattamente l'insieme generato dalle regole di Pefforza, il book concorda con ogni etichetta che copre, e un valore sbagliato del book o una dimostrazione sbagliata vengono contati. Le etichette delle mosse ricavate a ritroso dal database concordano con una ricerca semplice e con il book. |
| [test_pons.py](../../tests/test_pons.py) | Verità esterna | I set di Pons sono fissati tramite checksum e non inclusi; il parsing delle sequenze di mosse rifiuta partite illegali o già finite; il download viene verificato, messo in cache, riscaricato se la cache è corrotta e rifiutato se i byte differiscono (contro un server HTTP locale, senza internet); le metriche per set contano le dimostrazioni esatte, sbagliate e non completate (su set sintetici, perché i file reali non possono essere ridistribuiti). |
| [test_scorecard.py](../../tests/test_scorecard.py) | Scorecard | Intervalli di Wilson, perft contro OEIS A212693, provenienza delle mosse di `impossible`, ogni regola di confronto (deterministica, dipendente dal clock, metriche rimosse e ritirate), generazione del README e `--check`, la CLI da capo a fondo. |
| [test_heldout.py](../../tests/test_heldout.py) | Controllo di leakage | Nessuna posizione held-out, a meno di simmetria speculare, sta sulle linee del book, nel training set della rete o nell'oracolo, e il set registra book, oracolo, training set e modello inclusi; ogni tipo di sovrapposizione, un riferimento non aggiornato e una rete riaddestrata vengono tutti rilevati; il formato del file delle chiavi di training; `evaluate --oracle-set heldout`. |
| [test_blocks_threats.py](../../tests/test_blocks_threats.py) | Sicurezza tattica | `medium`, `hard` e `impossible` bloccano sempre un tris o prendono una vittoria immediata. |
| [test_difficulty.py](../../tests/test_difficulty.py), [test_evaluate.py](../../tests/test_evaluate.py), [test_full_game_sim.py](../../tests/test_full_game_sim.py) | Livelli e harness | Registro, ripieghi, partite simulate complete. |
| [test_train.py](../../tests/test_train.py) | Pipeline neurale | Forme della CNN, target del teacher, la distillazione impara, salvataggio/caricamento, wrapper a due colori, PPO di prova. |
| [test_board_detector.py](../../tests/test_board_detector.py) | Classificazione | Scacchiere sintetiche a varie risoluzioni, confidenze. |
| [test_vision_auto.py](../../tests/test_vision_auto.py) | Localizzazione e luce | Scacchiere disegnate in scene disordinate e in prospettiva: angoli trovati entro il 15% di una cella, griglia letta esattamente; scacchiere parziali scartate; la luce fioca rompe le soglie di default e l'adattamento le recupera; le foto reali etichettate in `tests/fixtures/vision/` vengono testate automaticamente. |
| [test_board_validation.py](../../tests/test_board_validation.py) | Validazione | Gravità, conteggi, esiti, transizioni, nuova partita. |
| [test_play_physical.py](../../tests/test_play_physical.py) | Assistente AR | Percorso decisionale, filtro di stabilità, ciclo principale con camera finta. |
| [test_game_loops.py](../../tests/test_game_loops.py) | CLI e GUI | Partite complete end to end, diagnostica del watchdog. |
| [test_gui.py](../../tests/test_gui.py), [test_gui_game.py](../../tests/test_gui_game.py) | Gioco desktop | Ogni comando durante la ricerca, l'animazione e a fine partita; annulla, suggerimenti, celle vincenti; il vero processo worker: annullamento, crash, risposte illegali o in ritardo, tempo extra all'avvio. |
| [test_lessons.py](../../tests/test_lessons.py) | Lezioni di tattica | Ogni posizione è raggiungibile e l'insieme delle risposte è completo, provando ogni mossa e ogni replica. |
| [test_camera_reliability.py](../../tests/test_camera_reliability.py), [test_terminal_game.py](../../tests/test_terminal_game.py), [test_search_inputs.py](../../tests/test_search_inputs.py) | Casi di errore | Nessun risultato vecchio disegnato su una scacchiera più recente, dispositivi rilasciati, agenti isolati dalla scacchiera reale, scacchiere malformate rifiutate. |
| [test_cli.py](../../tests/test_cli.py), [test_diagnose.py](../../tests/test_diagnose.py), [test_voice.py](../../tests/test_voice.py) | Entrypoint, diagnostica, voce | Smoke test di `--help`, ciclo diagnostico, ciclo di vita della coda vocale. |

### Misurare il gioco perfetto

Battere avversari più deboli dice poco su un giocatore quasi perfetto, quindi
il livello `impossible` viene valutato contro un **oracolo esatto**: 686
posizioni distinte con il punteggio del solver nativo per ogni colonna
(`pefforza/agent/data/oracle_positions.json`). Per ogni posizione la mossa
dell'agente **conserva il valore** se mantiene l'esito teorico della partita
ed è **esattamente ottimale** se ha anche il punteggio migliore (vittoria più
rapida / sconfitta più lenta):

```bash
python -m pefforza.agent.evaluate --oracle --difficulty impossible
```

### La scorecard

`python -m pefforza.scorecard` misura tutte le affermazioni in una volta e
scrive `scorecard.json`: il perft confrontato con
[OEIS A212693](https://oeis.org/A212693), regole, opening book, solver
esatto e mosse d'apertura confrontati con il database a 8 ply di John Tromp (UCI #26, incluso
senza modifiche in `pefforza/scorecard/ground-truth/uci-connect-4/` con la
nota di licenza CC BY 4.0 e il checksum), solver esatto e book confrontati
con i sei set di benchmark di Pascal Pons (scaricati al primo utilizzo e
verificati con checksum fissati, perché non possono essere ridistribuiti),
ogni livello tranne `neural` sull'oracolo e ogni livello sul set held-out
(con dimensione del campione, intervalli di Wilson al 95%, le posizioni che
ogni livello sbaglia e, per `impossible`, quante mosse vengono dal book, da
una dimostrazione completata, dal ripiego a budget scaduto o dalla safety
net, più i percentili di latenza), insieme a comando, commit git, macchina
e checksum dei dati. Il set held-out
(`pefforza/agent/data/heldout_positions.json`, 3.000 posizioni di
mediogioco fuori dal book) viene verificato a ogni esecuzione: nessuna sua
posizione, a meno di simmetria speculare, sta sulle linee del book, nel
training set della rete o nell'oracolo. `neural` viene valutato solo lì,
perché la sua rete è stata addestrata su parte dell'oracolo. La CI esegue
la scorecard su ogni pull request, la mostra accanto alla baseline
versionata `benchmarks/scorecard.json` e fallisce a ogni regressione,
compreso ogni controllo che fallisce, nuovo o no, e un solo valore perso
sulle linee di gioco dell'oracolo
(`oracle.line.impossible.every_move_preserving`); le
tabelle di forza, held-out e di verità esterna del README sono generate da
quel file
(`python -m pefforza.scorecard render README.md`). Regole e procedura di
aggiornamento: [benchmarks/README.md](../../benchmarks/README.md) (in
inglese).

---

## 2. Gestione degli errori e casi limite

1. **Audio fail-soft**: l'inizializzazione di `pyttsx3` è protetta; senza
   driver audio (comune su Linux headless o Docker) viene registrato un
   warning e la voce si disattiva. Un errore di riproduzione nel worker
   disattiva i tentativi successivi senza raggiungere il thread di gioco.
2. **Validazione dell'input**: CLI e GUI controllano ogni mossa umana prima
   che arrivi a `Connect4Env` (che terminerebbe l'episodio con una penalità)
   e chiedono di ripetere.
3. **Letture della camera non affidabili**: `BoardStateValidator` scarta le
   letture che violano gravità, ordine dei turni, coerenza dell'esito o
   storia, quindi una mano sulla scacchiera non diventa mai una posizione;
   `--watch` richiede inoltre che la lettura resti stabile per più frame.
   Se dopo un'occlusione ricompare la stessa posizione, la fotocamera può
   ricalibrare i colori senza avviare un'altra ricerca o ripetere l'annuncio.
4. **Adattamento auto-verificato**: le nuove soglie di colore vengono
   adottate solo se riproducono esattamente la lettura validata.
5. **Sanificazione delle mosse dell'IA**: un agente che restituisce una
   colonna illegale viene corretto con una legale; il livello neurale
   esclude già le colonne piene dalla propria policy. La valutazione ONNX
   richiede una singola riga di sette punteggi finiti in virgola mobile.
   Un risultato non valido interrompe la valutazione. Durante una partita
   l'interfaccia segnala il passaggio all'euristica di livello medio.
6. **Ripieghi**: un checkpoint `neural` mancante o illeggibile (o
   `stable-baselines3` assente) ripiega sull'euristica; un opening book
   mancante o corrotto registra un warning e il solver esatto gioca
   l'apertura con il suo ripiego tatticamente sicuro; una localizzazione non
   sicura restituisce `None` e l'utente clicca gli angoli.

---

## 3. Sicurezza, privacy e affidabilità

* **Privacy**: il video è elaborato in memoria, in locale. Nessun frame
  viene caricato online o salvato su disco, tranne lo snapshot
  `vision_debug.png` che l'utente salva esplicitamente con `s` nello
  strumento di diagnostica.
* **Caricamento dei modelli**: i checkpoint Stable-Baselines3 sono file zip
  che possono contenere oggetti serializzati con pickle; caricare solo
  checkpoint fidati (quello incluso è prodotto da `scripts/` +
  `pefforza.agent.train` di questo repository). L'opening book è un semplice
  file di array compresso, validato al caricamento.
* **Prevenzione dei crash**: voce e rendering girano in contesti isolati; i
  blocchi `finally` rilasciano camera, finestre e Pygame su ogni percorso
  d'uscita.
* **Supply chain**: la CI fissa le action di terze parti per SHA del commit e
  gira con permessi di sola lettura; le release vengono compilate e
  verificate dalla CI e pubblicate come release su GitHub. La
  pubblicazione su PyPI è disattivata; se attivata usa il Trusted
  Publishing, senza token salvati, e attende l'approvazione del
  maintainer.
