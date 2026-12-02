# hgnn_v2

```
python -m hgnn_v2.cli all       --config configs/example.yaml                    # train + infer + evaluate
python -m hgnn_v2.cli all       --config c.yaml --method samu_style              # une seule méthode, sans graphe
python -m hgnn_v2.cli extract   --config c.yaml                                  # features + vecteurs texte seulement
python -m hgnn_v2.cli graph     --config c.yaml                                  # + graphe de référence
python -m hgnn_v2.cli train     --config c.yaml --seed 0
python -m hgnn_v2.cli evaluate  --config c.yaml [--date 2026-11-25]              # recharge model.pt du run existant
python -m hgnn_v2.cli aggregate --config c.yaml                                  # moyenne ± écart-type sur les seeds
python -m pytest hgnn_v2/tests -q                                                # tests CPU synthétiques
```

Sorties : `runs/<dataset>/<method>/<date>_<hash>_<name>/seed<k>/{config.resolved.yaml,model.pt,last.pt,history.json,results/}`,
caches par contenu dans `runs/cache/{features,text,whisper,graph}`, index global `runs/runs_index.csv`.

Méthodes : `hgnn` (graphe, orphelins), `ablation_nohgnn` (InfoNCE, 0 couche), `samu_style` / `sense_style` (cosinus, 0 couche,
sans graphe), `cascade` (Whisper + encodeur texte, sans entraînement). Seul `hgnn` construit le graphe.

## Ré-inférer un run existant (avec / sans extension du graphe)

```
python -m hgnn_v2.cli evaluate --config bati_ext.yaml --run-dir runs/bati/hgnn/<run>/seed0 --tag ext
python -m hgnn_v2.cli evaluate --config bati.yaml     --run-dir runs/bati/hgnn/<run>/seed0 --tag base
```
Le modèle du run est réutilisé ; seules les sections `inference` et `evaluation` du YAML donné s'appliquent.
Les résultats vont dans `results_<tag>/`, sans écraser `results/`.

## Test complet sur SLURM

```
bash hgnn_v2/slurm/submit_all.sh          # prep -> 31 expériences (2 GPU en parallèle) -> agrégation
sbatch hgnn_v2/slurm/run_everything.sbatch   # variante un seul job, 2 GPU
python hgnn_v2/experiments.py list --config hgnn_v2/configs/bati.yaml
```
Chaque expérience entraîne un modèle puis évalue ses variantes d'inférence (`results_<tag>/`). Relance sans risque :
les expériences terminées sont ignorées. Résultats : `runs/runs_aggregate.csv` et `runs/runs_index.csv`.

## Mise à jour : loss sur h0 et 3 seeds
- `train.loss.h0_weight` (0 par défaut) : ajoute `h0_weight · InfoNCE(h0)` à la loss du HGNN, h0 = vecteur de départ des audios.
  Expériences `hgnn_h0loss` (XLS-R+LaBSE) et `hgnn_w2v_bge_h0loss` (w2v-BERT+BGE-M3), 31 expériences au total.
- Les 7 comparaisons clés (`KEY_VARIANTS` dans experiments.py) tournent sur 3 seeds (0,1,2) par défaut ; les autres sur 1 seed.
  `SEEDS="0 1 2"` force toutes les variantes. Les seeds déjà faites sont ignorées, les nouvelles rejoignent le dossier existant.
- Correction : `runs_aggregate.csv` regroupe désormais bien les seeds (moyenne ± écart-type, `n_seeds`).
- `hgnn_w2v_bge_h0loss_a2a_only` (arêtes audio→audio seules) et `..._t2a_only` (texte→audio seules) : ablation des types d'arêtes, 3 seeds.

## Plusieurs datasets, transfert et extension (configs/fleurs_bantu.yaml)
- Un dataset avec seulement `test:` est évalué sans jamais être entraîné ni validé (transfert) ; ses scores sortent par dataset.
- `extend_variants: {nom: [ {name, csv, columns}, ... ]}` : une variante d'inférence `refine_<nom>` par entrée, qui ajoute ces CSV
  (plusieurs datasets possibles) au graphe de référence, sans réentraîner. Un avertissement signale tout texte commun avec valid/test.

## Vérification des chemins, plusieurs datasets, noms de jobs
- `python hgnn_v2/experiments.py check --config c.yaml` : CSV présents, nombre de lignes, échantillon d'audios. Un chemin peut être une liste de candidats (le premier qui existe est pris).
- `bash hgnn_v2/slurm/submit_many.sh c1.yaml c2.yaml ...` : soumet plusieurs datasets (`PAR=1` : 1 GPU par dataset ; `CHAIN=1` : l'un après l'autre).
- Les jobs s'appellent `<nom de la config>_pre|exp|agg` ; `export SQUEUE_FORMAT="%.10i %.9P %.28j %.8u %.2t %.10M %.5D %R"` pour voir les noms en entier.
- configs/multimed_{french,german,vietnamese,chinese}.yaml : MultiMed-ST, un dataset par langue.

## Extension contre réentraînement (croissance des données)

Question : ajouter des données au graphe de référence, *sans réentraîner*, récupère-t-il l'effet d'un réentraînement ?

1. `python hgnn_v2/make_growth_yamls.py hgnn_v2/configs/bati.yaml hgnn_v2/configs/oromo.yaml --fractions 25 50 75`
   crée `configs/<dataset>_f<pct>.yaml` : entraînement sur `pct` % des phrases (`train_fraction`, tirage stable par hash de la
   phrase, `train_seed`), et variante d'inférence `refine_rest<pct>` = le complément (`train_part: rest`) ajouté au graphe.
2. `bash hgnn_v2/slurm/submit_growth.sh bati oromo` (2 expériences par YAML : `hgnn_w2v_bge_h0loss` et `ablation_nohgnn_w2v_bge`, 3 seeds).
3. Lecture dans `runs_aggregate.csv` (colonnes `bati_f25/test:R@1`, etc.) :
   - **plancher** : `bati_f25` isolated / refine (25 % des données) ;
   - **extension** : `bati_f25 … #refine_rest25` (25 % entraînés + 75 % ajoutés au graphe) ;
   - **plafond** : le modèle `bati` entraîné sur 100 % (runs déjà faits) ;
   - `ablation_nohgnn_w2v_bge` donne le même plancher sans graphe (il ne peut pas être étendu).
Clés YAML optionnelles : `variants: [noms]` (restreint les expériences), `infer_variants: [noms]` (restreint les inférences).

## Contrôle kNN (sans HGNN)
`inference.mode: knn` : voisins = audios de référence les plus proches en h0 ; agrégation fixe (moyenne des textes voisins
pondérée par la similarité), `q' = norm(a*q + (1-a)*moy)`, `inference.knn_alpha` (0 = texte des voisins seul). Variantes :
`knn_a05`, `knn_a0` (train seul) et, avec `extend_variants`, `knn_<ext>`, `knn0_<ext>`, `refine_<ext>_k10/_k20`.

### Variantes avec Whisper et mode `attach`
- `use_asr: true` (avec `mode: knn` ou `attach`) ajoute l'hypothèse Whisper comme un voisin texte de poids 1 : variantes `knn_a05_w`, `knn_a0_w`, `attach_w`
  (avec extension : `knnw_<ext>`, `attachw_<ext>`). Elles ne tournent que si Whisper est activé dans le YAML.
- Le mode `knn` (avec ou sans `use_asr`) fonctionne aussi sur un modèle sans graphe (`layers: 0`, `ablation_nohgnn_w2v_bge`) : il n'utilise
  que h0. Variantes : `knn_a05`, `knn_a0`, `knn_a05_w`, `knn_a0_w` et `knn_<ext>`, `knn0_<ext>`, `knnw_<ext>`. `attach`/`refine` y restent `isolated`.
  Grille de α (sélection sur valid) : `knn_a0`, `knn_a025`, `knn_a05`, `knn_a075` (+ `_w`) et, avec extension, `knn0_`, `knn25_`, `knn_`, `knn75_<ext>` (+ `knnw…_<ext>`) ; α=1 est `isolated`. Les modèles `ablation_nohgnn` (XLS-R+LaBSE, index 17) et `ablation_nohgnn_w2v_bge` (index 18) les calculent.
- `inference.mode: attach` : voisins choisis comme en kNN (audio-audio, h0 seul, top_k, min_sim), mais la requête est insérée dans le graphe :
  arêtes t->a depuis le texte propre de chaque voisin et a->a depuis ces audios (poids = similarité), puis propagation par le GNN entraîné.
  Différence avec `refine` : refine choisit des groupes par le score max (similarité texte de h0, similarité audio) et relie tous les textes et
  audios du groupe. Variantes : `attach`, `attach_w` (avec extension : `attach_<ext>`).
- Le hash d'un run ignore `knn_alpha`, `use_asr`, `attach_alpha` ; `run_dir` retrouve aussi les dossiers créés avec l'ancien hash (knn_alpha inclus),
  donc relancer ne réentraîne rien.


## Diagnostics et grilles (oracle, k/delta du kNN, tau)
- **Oracle** (`inference.neighbors: oracle`, `oracle_frac`) : les k voisins sont les audios de référence dont le texte est le plus proche du
  texte gold de la requête (phrase identique exclue). Les poids restent les cosinus audio. Variantes : `knn_a05_or`, `knn_a0_or`,
  `knn_a05_or50`, `knn_a0_or50` (modèle sans graphe et HGNN de base), `attach_or`, `attach_or50` (HGNN de base). Compare l'agrégation fixe
  (kNN) et l'agrégation HGNN (attach) à voisins identiques : sélection (induction) ou propagation ?
- **Grille k / delta du kNN** (modèle sans graphe w2v-BERT+BGE-M3, indice 18) : `knn_{a05,a05_w,a0_w}_k{1,3,10,20}` et `_d{0.0,0.1,0.5,0.7}`.
- **Grille tau de l'InfoNCE** {0.03, 0.05, 0.1, 0.2} (0.07 = base) : indices 31-34 (sans graphe), 35-38 (HGNN, jeu d'inférences réduit).
- `select_hparams.py` : hyperparamètres choisis sur les datasets à découpage officiel (MM-vi, MM-fr, MM-de) ; alpha par dataset.
