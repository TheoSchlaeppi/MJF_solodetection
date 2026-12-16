# MJF_solodetection

Projet CS-433 : détecter **quand un solo commence et finit** dans des vidéos de concerts du
Montreux Jazz Festival (1970–2020).

## Principe

```
vidéo .mp4 ─┬─ audio ─► MERT, PANNs (figés) ──────────────┐                                  ┌─► p(solo)
            │                                             ├─► 1 ligne de features / 0,5 s ─► BiGRU ─┤             ─► solos : début, fin, instrument
            └─ image ─► YOLO-Pose + tracking + CLIP ──────┘        (même grille pour tout)           └─► p(instrument)
```

- **Extracteurs pré-entraînés figés** : avec ~200 solos annotés, entraîner ces gros modèles mènerait au
  surapprentissage. On calcule leurs features **une seule fois** et on les met en cache.
- **Grille commune de 0,5 s** (`features/windowing.py`) : audio, vidéo et labels ont une ligne par fenêtre,
  la fenêtre k couvre `[k·0,5 ; (k+1)·0,5)` s.
- **Petit modèle temporel** entraîné sur ces features, avec *Modality Dropout* (apprendre à se passer
  d'une modalité absente ou peu fiable, ex. vieilles vidéos floues).

## Ce qu'on a testé (résumé)

Chiffre principal : **F1 des solos avec le bon instrument**, semi-HMM réglé sur 4 folds et évalué sur le 5e (« fold par
fold »), 76 vidéos de dev, 180 solos. **Un même modèle réentraîné varie de ±0,02 à ±0,03** d'une graine à l'autre :
un écart plus petit ne permet pas de conclure. Les détails sont dans les sections plus bas.

**Référence : BiGRU mert + panns + vidéo, 3 graines : 0,607 ± 0,017** (règles 0,546, AP fenêtres 0,833).

| Essai | Résultat | Verdict | Où |
|---|---|---|---|
| Régression logistique sans modèle temporel | 0,487 contre 0,585 pour le BiGRU (anciennes annotations) | lire le temps est utile | `train_baseline.py` |
| Décodage semi-HMM au lieu des règles | +0,03 à +0,05 sur 2 entraînements | **gardé** (décodage par défaut) | `inference/semi_hmm.py` |
| Modalité `panns_ctx` (contraste au morceau, voix) | 0,537 → 0,542 après redécodage, sous la base | non retenu (option) | `--modalities ...,panns_ctx` |
| Audio normalisé par morceau (`--song-norm`) | 0,534 contre 0,585 | non retenu (option) | `--song-norm` |
| Modèle choisi sur l'AP au lieu de la loss | AP 0,790 → 0,816 mais F1 0,585 → 0,535 | non retenu | `train.select_on` |
| Vidéo coupée à l'inférence | sans vidéo : 0,635 → 0,585, baisse dans 5 folds sur 5 | la vidéo sert ; deux modèles séparés : écarté | branche `bigru-songcenter` |
| Intros : modalité `pos` + 25 % d'extraits au début, 3 graines | 0,589 ± 0,004 (règles +0,02) ; intros prises 8,7 contre 8 en moyenne | non concluant (option) | `--modalities ...,pos --start-crop-p 0.25` |
| Règle de score intro/solo (prédiction au début qui ne touche aucun solo) | +0,02 (0,635 → 0,654) | **gardé** comme 2e score, à côté du strict | `evaluation/metrics.py` |
| **TCN** au lieu du BiGRU, 3 graines | 0,590 ± 0,025 (règles 0,572 contre 0,546), pas plus stable | à égalité, **gardé en option** | `--temporal tcn` |
| Juge XGBoost : noter des solos candidats entiers (voir plus bas) | 0,601 (sortie du BiGRU) et 0,552 (+ features) contre 0,633 pour le semi-HMM | négatif, **code retiré** | — |
| 71 vidéos MJF de YouTube ajoutées au train, 1 graine | 0,599 = base de même graine (règles 0,548 → 0,626) | à confirmer sur 2 autres graines | `youtube_candidates.py`, split `train` |
| Frontières : centre des trous courts gardé + poids ×3 près des solos (`--gap-weight`) | 0,581 → 0,578, solos fusionnés 36 → 41, 1 graine | négatif, **code retiré** | — |
| Nouveauté de Foote comme bonus d'enchaînement du semi-HMM (voir plus bas) | aucun gain sur 4 runs (IC 95 % autour de 0) | négatif, **code retiré** | — |
| Modalité `video_rel` (instrument à l'image, relatif), 3 graines | 0,599 contre 0,602, plus instable | négatif, pas dans main | branche `bigru-video-rel` |
| Audio + écart au morceau (`mert_c`, `panns_c`) | sonde linéaire AP 0,711 → 0,733, jamais entraîné avec le BiGRU | pas testé, pas dans main | branche `bigru-songcenter` |
| Identité des musiciens (`pid`, ArcFace + DINOv2) et tête frontière | F1 0,574 → 0,545 ; 0 paire du même instrument séparée sur 15 | négatif, pas dans main | branche `bigru-boundary` |
| Niveaux des stems Demucs | 0,555 contre 0,491 et 0,601 sans (2 entraînements) | non concluant, pas dans main | branche `bigru-stems` |

**Erreurs restantes du meilleur modèle** (`diagnose_errors.py`) : les frontières d'abord (29 solos fusionnés avec un
voisin, 14 mal découpés), puis les solos courts (< 30 s : 15 trouvés sur 51) et 23 solos que le réseau n'entend pas.

## Données

Aucune donnée n'est versionnée. Deux emplacements, résolus par `src/solodetection/utils/paths.py` :

```
$MJF_DATA_ROOT/                     données BRUTES, toujours HORS du repo
  raw/video/                        99 vidéos de concerts (.mp4)
  raw/audio/                        .mp4.wav inutilisables (AAC dans un conteneur WAV) → l'audio est lu dans les .mp4
  raw/solos_timecodes_split.csv     210 solos annotés + split
  features/                         cache de features (si pas de copie dans le repo)

MJF/data/features/                  copie locale du cache (optionnelle, ignorée par git)
  mert/MERT-v1-95M/  panns/Cnn14/  pose/  video/
```

**Comment le code trouve les dossiers** (chacun choisit son organisation, sans toucher au code) :

| Fonction | Renvoie | Ordre de recherche |
|---|---|---|
| `data_root()` | données brutes | 1. variable d'environnement `MJF_DATA_ROOT` · 2. ligne `MJF_DATA_ROOT=...` du `.env` (non versionné, voir `.env.example`) · 3. `C:\MJF_DATA_ROOT` · 4. erreur explicite |
| `features_root()` | cache de features | 1. `MJF/data/features/` s'il existe · 2. sinon `data_root()/features` |
| `feature_file(dir, extracteur, vidéo)` | un fichier de features | `<dir>/<extracteur>/<nom de la vidéo>.npz` |

- **Garde-fou** : `data_root()` refuse un dossier situé dans le repo, pour qu'aucune vidéo ne parte sur GitHub.
  Seul le cache de features (dérivé, sans image ni son) peut être copié dans `data/features/`.
- **Avec la copie locale**, tout le travail sur les features (analyse, entraînement,
  `extract_video_features.py --features-only`) se fait dans le repo, sans accès aux vidéos.
  Les vidéos ne servent qu'à l'extraction.

**Split** (`scripts/make_splits.ps1`, graine 42, copie de référence dans `annotations/`) :
20 vidéos de **test**, jamais utilisées pendant le développement, + 5 **folds** de validation croisée
(15-17 vidéos chacun). Choix :
- découpage **par concert** (`recording_key`) : deux vidéos d'un même concert restent ensemble, sinon le
  modèle reconnaîtrait la salle ou le musicien au lieu du solo ;
- stratifié par **période** (1970-89, 1990-99, 2000-09, 2010+) et équilibré en nombre et en durée de solos ;
- pas de genre : il n'est pas dans le CSV.

**Corrections des annotations (décembre 2026)**, faites à la main dans `annotations/solos_timecodes_split.csv`, dev
seulement (76 vidéos, 176 solos). `solos_timecodes.csv` garde les annotations d'origine : **ne pas relancer
`make_splits.ps1`**, il effacerait ces corrections et changerait les folds.
- **6 solos ajoutés**, 1 fin corrigée (piano de « St. James Infirmary »), avec un commentaire dans le CSV. Biais à
  garder en tête : seuls des passages où le modèle voyait un solo ont été réécoutés, par une seule personne, ce qui
  avantage un peu le modèle.
- **3 vidéos écartées** (`split` = `exclu`) : Gary Clark Jr. « Catfish Blues » et « Our Love » (solos annotés après la fin
  du fichier), Michael White Quartet (début et fin des solos indécidables à l'écoute).

Les scores de ce README datent d'avant ces corrections, sauf mention contraire.

`configs/default.yaml → split.val_fold` choisit le fold de validation (`null` = tout le dev en train).

## Audio — `features/audio/`

L'audio est décodé directement depuis les .mp4 avec ffmpeg (`io.py`).

| Extracteur | Sortie par fenêtre de 0,5 s | Ce que ça capte |
|---|---|---|
| **MERT** v1-95M (`mert.py`) | `emb` : (13 couches, 768) | modèle spécialisé musique : timbre, jeu, style |
| **PANNs** Cnn14 (`panns.py`) | `probs` : 527 classes AudioSet, `emb` : 2048 | quels instruments jouent, chant, applaudissements |

Choix :
- **MERT** : on garde **toutes les couches**, la meilleure sera choisie à l'entraînement (les couches
  intermédiaires sont souvent les plus utiles en musique). Version du modèle figée (`mert_revision`) pour
  la reproductibilité. Audio traité par morceaux de 10 s avec 2,5 s de contexte de chaque côté.
- **PANNs** : chaque fenêtre est vue avec **2 s de contexte** (`panns_context_s`), car Cnn14 a été entraîné
  sur des extraits de 10 s. Ses classes d'instruments pourront être croisées avec les instruments vus à
  l'image.

## Vidéo — `features/video/`

Une seule passe sur la vidéo (`pose_tracking.py`), à ~10 images/s :
1. **YOLO-Pose** (`yolo11n-pose`) : personnes + 17 points du corps.
2. **Tracking** ByteTrack (ou BoT-SORT) : un identifiant stable par personne dans un plan.
3. **Cuts** : différence d'histogrammes de couleur ; le tracker est remis à zéro à chaque cut.
4. *(option `--instruments`)* **CLIP** sur la personne principale, ~2 fois/s : « que joue ce musicien ? ».

Puis `video_features.py` produit **24 features brutes** (non normalisées) par fenêtre de 0,5 s :

| Groupe | Features |
|---|---|
| Cadrage (7) | `person_present`, `n_persons`, `main_area`, `main_dominance`, `cut_in_window`, `zoom_rate`, `main_id_stable` |
| Cinématique (7) | `main_wrist_speed`, `motion_share_top`, `wrist_speed_max`, `main_wrists_raised`, `n_moving_persons`, `main_hands_near_face`, `main_wrist_asym` |
| Fiabilité (3) | `main_kpt_conf`, `motion_valid`, `main_track_age` |
| Instruments (7) | `main_person_has_inst`, `inst_saxophone`, `inst_cuivres`, `inst_guitare`, `inst_basse`, `inst_claviers`, `inst_batterie` |

Choix :
- **Personne principale** = la plus grande personne aux épaules visibles, en ignorant les têtes du public
  en bas de l'image : en concert, le réalisateur filme le soliste en gros plan.
- **Vitesses relatives au corps** (poignet − milieu des épaules, ÷ taille du corps) : un panoramique ou un
  zoom de caméra ne crée pas de faux mouvement, et gros plan / plan large ont la même échelle. Taille du corps
  = max(largeur des épaules, 0,8 × torse, 1,6 × tête) : la largeur des épaules seule s'effondre de profil et
  faisait exploser les vitesses (corrigé dans `features/video_v2/`).
- **Jamais de vitesse à travers un cut**, points lissés sur 3 images, points peu fiables ignorés.
- **Seuil de détection à 0,1 pour le tracking** : ByteTrack utilise les détections faibles pour garder les
  identifiants (avec 0,25, les IDs changeaient en plein plan).
- **CLIP sur le musicien entier plutôt que YOLO-World** : YOLO-World confondait flûte et guitare, sampler et
  piano ; CLIP juge la posture + l'instrument. Pas de « taille de l'instrument » (une batterie est toujours
  plus grosse qu'un sax, ce serait trompeur).
- **Retirées** car trompeuses : `time_since_cut` (encode surtout l'époque : plans longs dans les années 70) et
  la vitesse du torse (ambiguë).

## Sorties

Même convention pour tous les extracteurs : `features/<extracteur>/<nom de la vidéo>.npz`, écrit par
`features/store.py` (tableaux + métadonnées JSON : `source`, `recording_key`, `window_s`...).

| Dossier | Contenu |
|---|---|
| `features/mert/MERT-v1-95M/` | `emb` (fenêtres, 13, 768) |
| `features/panns/Cnn14/` | `probs` (fenêtres, 527), `emb` (fenêtres, 2048) |
| `features/pose/` | squelettes bruts suivis (long à calculer, réutilisés) |
| `features/video/` | `X` (fenêtres, 24) + `feature_names` dans les métadonnées |

L'audio et la vidéo peuvent différer d'une ou deux fenêtres en fin de vidéo : couper à la plus courte au
chargement.

## Commandes

```powershell
pip install -r requirements.txt          # + ffmpeg dans le PATH pour l'audio

python scripts/extract_audio_features.py --extractor mert  --limit 1
python scripts/extract_audio_features.py --extractor panns --limit 1
python scripts/extract_video_features.py --instruments --limit 1
python scripts/extract_video_features.py --features-only           # recalculer les 24 features sans YOLO

python scripts/visualize_pose.py --index 0                         # vérifier squelettes et IDs à l'œil
python scripts/visualize_instruments.py --index 0 --clip-person    # vérifier les instruments

pytest                                                              # tests sur données synthétiques
```

Sans `--limit`, tout le dataset est traité ; une vidéo déjà faite est sautée (`--overwrite` pour refaire).

Les 3 extractions (MERT, PANNs, vidéo sur GPU) peuvent tourner en parallèle avec un seul script ; la sortie
de chacune va dans `outputs/logs/<nom>.log` (progression tqdm dans `<nom>.err.log`) :

```powershell
.\scripts\extract_all.ps1 -Limit 1      # test sur 1 vidéo
.\scripts\extract_all.ps1               # tout le dataset ; options : -Overwrite, -Device cpu
```

## Environnement de l'extraction de référence

Les features partagées dans l'équipe (`features/` de `$MJF_DATA_ROOT`) ont été calculées le 29.11.2026
sur cette machine, avec `scripts/extract_all.ps1` (les 3 extractions en parallèle) :

| Matériel / système | |
|---|---|
| CPU | AMD Ryzen 7 9800X3D (8 cœurs) |
| RAM | 32 Go |
| GPU | NVIDIA GeForce RTX 5070 Ti, 16 Go (Blackwell), pilote 610.88 |
| OS | Windows 11 Famille 10.0.26200 |
| ffmpeg | 9.1 (build gyan.dev, `winget install Gyan.FFmpeg`) |

| Logiciel | Version |
|---|---|
| Python | 3.12.13 (venv `.venv` créé avec uv 0.11.14) |
| torch / torchaudio / torchvision | 2.11.0+cu128 / 2.11.0+cu128 / 0.26.0+cu128 (CUDA 12.8, cuDNN 9.19) |
| transformers | 4.57.6 |
| ultralytics | 8.4.220 |
| numpy / scipy | 2.5.5 / 1.18.1 |
| librosa / nnAudio | 1.0.1 / 0.3.4 |
| opencv-python / lap | 5.1.0 / 0.5.14 |

| Modèle | Version |
|---|---|
| MERT | `m-a-p/MERT-v1-95M`, révision `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5` |
| PANNs | `Cnn14_mAP=0.431.pth` (Zenodo 3987831) |
| YOLO-Pose | `yolo11n-pose.pt`, imgsz 640, 10 img/s, tracker ByteTrack (`configs/trackers/bytetrack_mjf.yaml`) |
| CLIP | `ViT-B/32` (ultralytics/CLIP) |

**Temps de calcul** (99 morceaux, 12,0 h d'audio, 7,4 min en moyenne) :

| Extraction | Durée | Détail |
|---|---|---|
| PANNs | ~2 min | GPU |
| MERT | ~30 min | GPU, morceaux de 10 s |
| Vidéo (YOLO-Pose + tracking + CLIP) | ~2 h 08 | 78 s par morceau en moyenne (15 s à 3 min 20), 72 img/s en moyenne (25 à 102) |
| **Total (en parallèle)** | **~2 h 10** | la vidéo fixe la durée |

Taille du cache : MERT ~1,67 Go, PANNs ~0,43 Go, pose ~0,2 Go, vidéo quelques Mo (~2,2 Go au total).

**Installer PyTorch avec CUDA** (une carte Blackwell / RTX 50xx exige CUDA ≥ 12.8 ; un `pip install torch`
simple installe la version CPU). ultralytics tire `torchvision` depuis PyPI, qui peut remplacer torch CUDA par
la version CPU : réinstaller les trois paquets ensemble à la fin.

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -e .
uv pip install --python .venv\Scripts\python.exe --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Structure

```
configs/              default.yaml, trackers/ (ByteTrack, BoT-SORT)
scripts/              extraction (extract_all.ps1 = les 3 en parallèle), visualiseurs, make_splits.ps1
src/solodetection/
  data/               annotations, splits
  features/
    windowing.py      grille de 0,5 s      store.py   lecture/écriture .npz
    audio/            io (ffmpeg), MERT, PANNs
    video/            pose_tracking, framing, kinematics, instruments, video_features
  data/               + dataset (séquences pour le BiGRU), instruments (7 familles), labels
  models/             projections, Modality Dropout, BiGRU, SoloDetector (2 têtes)
  training/           boucle d'entraînement, checkpoints
  inference/          décodage en solos, ensemble des folds, extraction d'une nouvelle vidéo
  evaluation/         métriques (fenêtres, segments, instrument), rapport
  baselines/          instrument zero-shot (PANNs + CLIP), régression logistique sans modèle temporel
  utils/              paths ($MJF_DATA_ROOT), config
annotations/          CSV de référence (versionné)
tests/                tests sur données synthétiques
```

## Limites connues

- Features vidéo **faibles prises une par une** (AUC solo / hors solo sur le train du fold 0 : 0,45 à 0,66 ;
  meilleure : `main_person_has_inst`). Le contexte aide (0,66 → 0,75 en moyenne glissante sur 16 s), la
  normalisation par vidéo dégrade. Le mouvement est un signal inversé (moins de mouvement pendant les solos).
- Vieilles vidéos (basse résolution) : points du corps et instruments moins fiables ; les features de
  fiabilité le signalent au modèle.
- Le réalisateur coupe souvent vers le soliste avec 1-3 s de retard : le BiGRU bidirectionnel doit le compenser.

## Traitement des features vidéo (fait)

L'audio porte l'essentiel du signal ; la vidéo sert d'appui. Elle est donc gardée **simple et propre** :
`features/video/processing.py`, lancé par `scripts/build_video_dataset.py`.

```powershell
.\.venv\python.exe scripts/build_video_dataset.py --report   # fold du config ; --fold 2 pour un autre
```

**Ce que fait le traitement** (les seuils, moyennes et écarts-types sont appris sur le **train uniquement**,
puis appliqués tels quels à la validation et au test) :

| Étape | Pourquoi |
|---|---|
| Retirer `zoom_rate`, `main_id_stable` | aucun signal (AUC 0,50 dans toutes les versions). Faciles à remettre si une ablation avec le BiGRU montre qu'ils servent en séquence |
| Vitesse inconnue (`motion_valid = 0`) → valeur manquante | « pas d'info » ≠ « immobile » ; une valeur manquante devient la moyenne du train |
| Vitesses : coupure au 99e percentile puis log(1 + x) ; comptages : log(1 + x) | distributions très étalées ; un GRU sature avec de grandes valeurs |
| Contexte : moyennes glissantes centrées sur **4 s et 16 s** de 8 features (`has_inst`, `main_area`, `dominance`, sax, cuivres, `n_persons`, `n_moving_persons`, vitesse) | un solo dure ~1 min : la tendance compte plus que l'instant. Calculées sur la vidéo entière, elles donnent aussi du contexte au-delà des morceaux de 60 s vus à l'entraînement |
| Normalisation : moyenne 0, écart-type 1 | échelles comparables ; `cut_in_window` reste 0/1 |
| ~~Normalisation par vidéo~~ | testée : enlève de l'information utile (AUC moyenne en baisse), écartée |

**Labels** (`data/labels.py`) : une fenêtre vaut 1 si son centre est dans un solo. La loss ignore ±1 s autour
de chaque début et fin de solo (`mask`), car les timecodes annotés sont approximatifs.

**Sortie** : `data/processed/video_fold<k>.npz` (dans le repo, ignoré par git). Pour chaque split
(`train`, `val`, `test`) : `X` (fenêtres, **38** = 22 de base + 16 de contexte), `y`, `mask`, et `offsets` (la
vidéo i occupe les lignes `offsets[i] : offsets[i+1]`, pour retrouver les séquences du BiGRU).

**Vérification des features** (pas un résultat de modèle : AUC de chaque colonne seule, calculée sur le train
du fold 0) : meilleures colonnes `main_person_has_inst_ctx16s` **0,75**,
`main_area_ctx16s` 0,61, `main_dominance_ctx16s` 0,59. Les vitesses passent à ~0,50 une fois les valeurs
manquantes traitées : leur signal « inversé » venait surtout des fenêtres sans vitesse, une information que
garde `motion_valid`. Rappel : l'AUC regarde une colonne et une fenêtre à la fois ; seule l'ablation avec le
modèle dira ce qui sert vraiment.

**À vérifier une fois le BiGRU en place** (ablations sur la validation) :

| Test | Question |
|---|---|
| 38 colonnes vs 22 de base | le BiGRU voit déjà les instants voisins : le contexte 4 s / 16 s lui sert-il encore ? Si non, le retirer (les 22 de base sont les premières colonnes) |
| Remettre `zoom_rate`, `main_id_stable` | servent-ils en séquence, même avec une AUC de 0,50 seuls ? |
| Vidéo seule / audio seul / les deux | ce que la vidéo apporte vraiment en plus de l'audio |

Précautions contre le surapprentissage (63 vidéos de train) : arrêt de l'entraînement quand la validation ne
s'améliore plus, dropout + Modality Dropout, modèle petit.

## Modèle BiGRU — solos + instrument

**But** : pour une vidéo de concert, la liste des solos avec leur début, leur fin et la famille de l'instrument.

```powershell
.venv\Scripts\python.exe scripts/train.py                       # 1 fold (split.val_fold), pour itérer vite
.venv\Scripts\python.exe scripts/train.py --folds all           # 5 folds : chiffres de validation croisée + modèle final
.venv\Scripts\python.exe scripts/train.py --folds all --modalities mert,panns --name audio_seul   # ablation
.venv\Scripts\python.exe scripts/train.py --folds all --config configs/regularized.yaml --name bigru_reg   # modèle plus petit
.venv\Scripts\python.exe scripts/retune.py --run outputs/runs/bigru_mert_panns_video   # rechoisir le décodage sans réentraîner
.venv\Scripts\python.exe scripts/train_baseline.py --folds all --modalities mert,panns,video                 # baseline : chaque fenêtre seule
.venv\Scripts\python.exe scripts/train_baseline.py --folds all --modalities mert,panns,video --context-s 16  # baseline + moyenne ±8 s
.venv\Scripts\python.exe scripts/predict.py --run outputs/runs/bigru_mert_panns_video --video "C:\...\concert.mp4"
.venv\Scripts\python.exe scripts/evaluate.py --run outputs/runs/bigru_mert_panns_video   # TEST : une seule fois, à la fin
```

`train.py` lit les features du cache (`video_v2` pour la vidéo, réglable dans `data.video_features`) ; il ne
charge jamais le test. `predict.py` accepte un .mp4 quelconque (features calculées dans `outputs/predict_cache/`)
ou le nom d'une vidéo du dataset, et écrit `outputs/predictions/<vidéo>.json` / `.csv`.

**Modèle** (`models/fusion.py`, ~360 000 paramètres) :

| Élément | Choix | Pourquoi |
|---|---|---|
| MERT | moyenne pondérée **apprise** des 13 couches (chaque couche normalisée) | la meilleure couche n'est pas connue d'avance ; les poids appris sont dans `report.json` |
| Projections | une par modalité, LayerNorm → Linear → 64 valeurs | échelles comparables, pas de statistiques à calculer pour l'audio |
| Modality Dropout | chaque modalité masquée avec p = 0,3 par extrait (au moins une gardée) | robustesse aux vidéos floues ; permet de prédire sans vidéo |
| BiGRU | 2 couches, 64 par direction, séquences « packées » | voit avant et après chaque instant ; le padding ne fausse pas le sens arrière. Alternative en test : TCN (voir « Piste TCN » plus bas) |
| 2 têtes | p(solo) par fenêtre + p(instrument) par fenêtre | la tête instrument n'apprend que sur les fenêtres de solo : « si c'est un solo, lequel ? » |

**Modalité `panns_ctx`** (`features/audio/context.py`, 21 valeurs, calculées au chargement depuis les probas PANNs
du cache, sans ré-extraction) : ajoutée après l'analyse des erreurs du 1er run. Les solos ratés étaient presque
toujours les mêmes (67 en commun entre deux runs, 36 attendus par hasard), et les faux positifs souvent des
passages chantés. Elle donne au modèle :
- le **contraste au morceau** : chaque famille d'instrument comparée à son niveau habituel dans la vidéo entière
  (z-score borné à ±5). Le BiGRU, entraîné sur des extraits de 2 min, ne connaît pas ce niveau. La famille qui
  ressort le plus, lissée sur 16 s, a une AUC solo / pas solo de **0,765** seule ;
- la **voix** : probabilités PANNs de chant et de parole. « Singing » seule a une AUC de **0,78** (inversée).

Pas de LayerNorm d'entrée pour cette modalité (valeurs déjà à l'échelle). Ablation : `--modalities mert,panns,video`.

**Instrument** : 7 familles (`data/instruments.py`) : guitare, saxophone, claviers (piano, synthé, orgue), cuivres,
basse (dont contrebasse), batterie (dont percussions), autre (flûte, violon, clarinette, harmonica). Avec 4 flûtes ou
2 clarinettes, des classes plus fines ne s'apprendraient pas. Ce sont les familles des features vidéo CLIP.

**Entraînement** (`training/trainer.py`) : extraits aléatoires de 2 min, validation sur les vidéos entières.
Loss = BCE(solo) sur les fenêtres non masquées + 0,5 × CE(instrument) sur les fenêtres de solo, avec des poids de
classe ∝ 1/√fréquence (65 guitares contre 4 flûtes). AdamW, arrêt après 20 époques sans progrès de la validation.
La meilleure époque est choisie sur la loss de validation (`train.select_on`). Essayé : la choisir sur l'AP de
p(solo) améliore l'AP des fenêtres (0,790 → 0,816) mais dégrade le F1 des solos avec instrument (0,585 → 0,535).

**Décodage** (`inference/postprocess.py`) : lissage de p(solo), seuil **à hystérésis**, trous courts comblés, zones
courtes retirées. Hystérésis : une zone s'étend tant que p(solo) ≥ `low` et n'est gardée que si elle atteint `threshold`
au moins une fois. Un seuil unique ne gardait souvent que le milieu d'un solo (bords à p ≈ 0,4) : le run `panns_ctx`
avait 33 de ces fragments (IoU < 0,5), contre 13 pour la base.
Ensuite, chaque zone est **découpée là où l'instrument change** : 33 des 111 paires de solos consécutifs s'enchaînent sans
pause (sax puis guitare), une seule zone « solo » en contient alors plusieurs. Un morceau d'instrument plus court que
`min_part_s` est fusionné avec son voisin. Ce seuil est séparé de `min_solo_s` : avant, un solo de sax de 15 s au milieu
d'une zone était absorbé quand `min_solo_s` = 22 s, même quand la tête instrument voyait le changement.
Les 7 paramètres (seuils haut et bas, lissages, durées minimales) sont choisis par grille sur la validation, en maximisant
le F1 avec le bon instrument. `low` et `min_part_s` valent `null` par défaut (= ancien comportement), donc les anciens
`decode_params.json` restent valides. **Résultat (redécodage CV)** : la grille ne retient ni l'hystérésis ni
`min_part_s` pour le modèle de base (F1 avec instrument 0,585, inchangé). Pour `panns_ctx`, elle garde seulement
`min_part_s` = 15 s et un lissage plus fort (0,537 → 0,542). Le décodage n'est donc pas le goulot.

**Décodage semi-HMM** (`inference/semi_hmm.py`) : utilisé d'office par `predict.py` et `evaluate.py` quand le run a un
`semihmm_params.json` (`--decoder regles` pour revenir aux règles ci-dessus). Au lieu d'appliquer des règles l'une après
l'autre, il cherche le meilleur découpage du morceau **entier** en « pas de solo » / « solo de guitare » / « solo de
sax »..., en combinant p(solo), p(instrument), la durée habituelle d'un solo et les enchaînements observés dans les
annotations. 4 réglages au lieu de 7, pas de réentraînement. `train.py` le règle à la fin quand il y a plusieurs folds ;
pour un run existant :

```powershell
.venv\Scripts\python.exe scripts/eval_semihmm.py --run outputs/runs/bigru_mert_panns_video
```

**Résultat (CV, modèle de base)**, pour deux entraînements du même modèle (A = `bigru_mert_panns_video`, B = le même
réentraîné avec une autre graine) :

| | A, règles | A, semi-HMM | B, règles | B, semi-HMM |
|---|---|---|---|---|
| F1 avec instrument, réglages choisis sur 4 folds et évalués sur le 5e | 0,547 | 0,601 | 0,463 | 0,491 |
| F1 avec instrument, réglages choisis et évalués sur les mêmes vidéos (protocole de `cv_report.json`, optimiste) | 0,585 | 0,628 | 0,522 | 0,567 |
| Solos enchaînés (≤ 3 s) fusionnés, sur 35 | 13 | 7 | 12 | 14 |

Le semi-HMM a un meilleur F1 que les règles sur les deux entraînements (+0,05 et +0,03), mais il ne sépare mieux les
solos enchaînés que sur A. Et **0,601 n'est pas une référence fiable** : entre A et B, le F1 change de 0,08 (règles) à
0,11 (semi-HMM), plus que le gain du semi-HMM. Un écart de quelques centièmes entre deux modèles entraînés une seule
fois ne permet donc pas de conclure, y compris pour les autres comparaisons de ce README.

`cv_report.json` garde les scores des règles ; ceux du semi-HMM sont dans `semihmm_report.json`.

**Modèle final = ensemble des 5 folds** (`inference/predictor.py`) : moyenne des probabilités des 5 modèles, décodage
avec les paramètres choisis sur toutes les prédictions hors-fold. Pas de réentraînement sur tout le dev : il
faudrait deviner le nombre d'époques sans validation, et la moyenne de 5 modèles est plus stable.

**Métriques** (`evaluation/`) :

| Niveau | Mesure |
|---|---|
| Fenêtres | AUC, AP, F1 de p(solo) (fenêtres à ±1 s d'une borne ignorées) |
| Solos | un solo prédit et un solo annoté se correspondent si IoU ≥ 0,5 : précision, rappel, F1, **F1 avec le bon instrument** (le chiffre principal), erreur médiane sur le début et la fin |
| Instrument seul | sur les solos **annotés** : tête apprise vs **baseline zero-shot**, exactitude et exactitude équilibrée |

**Baseline zero-shot** (`baselines/zero_shot.py`, aucun entraînement) : probabilités AudioSet de PANNs + CLIP de la
vidéo, regroupées par famille. PANNs entend tout le groupe (le piano qui accompagne un sax reste fort) : chaque famille
est donc comparée à son niveau habituel dans le morceau, et la famille qui « monte » pendant le segment est retenue.

**Baseline régression logistique** (`baselines/logistic.py`, `scripts/train_baseline.py`, CPU, quelques secondes
par fold) : mêmes features, mêmes folds, même décodage et mêmes fichiers de sortie que le BiGRU, mais **sans modèle
temporel**. Une régression logistique pour p(solo), une autre (multinomiale, classes équilibrées) pour l'instrument ;
MERT = moyenne des 13 couches. Deux variantes :
- `logreg_mert_panns_video` : chaque fenêtre de 0,5 s est classée seule ;
- `logreg_ctx16_mert_panns_video` (`--context-s 16`) : on ajoute la moyenne des features sur ± 8 s.

La comparaison avec le BiGRU (`cv_report.json`) dit ce qu'apporte la lecture du temps. Si la variante `ctx16`
rattrape le BiGRU, c'est le contexte qui compte, pas l'architecture récurrente.

**Normalisation de l'audio par morceau** (option `--song-norm` de `train.py` et `train_baseline.py`, ou
`data.song_norm: true`) : MERT et PANNs sont centrés-réduits sur chaque vidéo (moyenne et écart-type sur toute la
vidéo, par dimension). Il ne reste que ce qui change par rapport au reste du morceau, et les différences
d'enregistrement entre concerts (1974 vs 2019) disparaissent. Sans ré-extraction, et applicable à une nouvelle vidéo.
L'option est enregistrée dans le modèle et réappliquée par `predict.py` / `evaluate.py`. Les runs prennent le
suffixe `_songnorm`. Ordre conseillé : baseline d'abord (quelques minutes), BiGRU ensuite si elle progresse.
**Résultat (CV)** : moins bien que la base, F1 avec instrument 0,534 contre 0,585. Les faux positifs passent de 34
à 55 et les fragments de 26 à 46. Le modèle apprend plus vite et sur-apprend plus tôt (meilleures époques 2 à 4
contre 5 à 13). Les enregistrements récents (2010-2029) progressent (35 → 43 solos sur 66), mais les anciens
(1970-1989) reculent (22 → 18 sur 43). Mettre chaque dimension à variance 1 dans un vieil enregistrement peu
contrasté amplifie ses petites variations (bruit, public), que le modèle prend pour des solos.

```powershell
.venv\Scripts\python.exe scripts/train_baseline.py --folds all --modalities mert,panns,video --song-norm
.venv\Scripts\python.exe scripts/train.py --folds all --modalities mert,panns,video --song-norm
```

**Intros prises pour des solos** (branche `bigru-introduction`, `scripts/intro_report.py`). Run de référence
`bigru_mert_panns_video`, semi-HMM fold par fold, annotations corrigées (76 vidéos, 180 solos) : 111 trouvés,
43 faux positifs, 69 ratés, F1 avec instrument 0,635. « Début » = les 15 premières secondes de la vidéo.
- **10 des 43 faux positifs sont des intros** : aucun solo annoté à cet endroit, 8 sur 10 durent de 18 à 35 s
  (Sade *Smooth Operator*, Muddy Waters, Marcus Miller *Panther*...). Sur 58 vidéos qui ne commencent pas par un
  solo, le modèle en prend une intro pour un solo dans 10. À réécouter : quelques-unes sont peut-être des solos non annotés.
- 7 autres faux positifs commencent au début mais touchent un vrai solo (intro collée au solo, solos fusionnés).
- Les **18 solos annotés au début** sont bien vus : 14 trouvés, 3 mal découpés, 1 seul pas vu (T-Bone Walker).

Cause probable : le BiGRU apprend sur des extraits de 2 min tirés au hasard, dont la mémoire part de zéro comme au
vrai début d'une vidéo ; et un extrait tiré uniformément couvre rarement les premières secondes. Il ne peut donc
pas apprendre qu'un début de morceau est souvent une intro.

Essayé, **non retenu** : un semi-HMM qui connaît le début de vidéo (probabilité de commencer par un solo, 24 %, et
durée propre à ces solos, ~100 s contre 52 s). Résultat : 43 → 42 faux positifs, les 10 intros restent. Le réseau
donne p(solo) ≈ 0,87 sur ces intros : ~30 points de score pour « solo » contre ~2 pour le début de vidéo. Le décodage
ne corrige pas un réseau aussi sûr de lui sans règle forcée (retirer les solos de moins de ~40 s au début : 43 → 37).

**Piste modèle, testée (non concluante, voir le résumé en haut)** :
- modalité **`pos`** (commit de `bigru-boundary`, jamais évaluée) : 4 valeurs par fenêtre, distance au début et à la
  fin de la vidéo sur 30 s et 120 s, calculées sur la vidéo entière (justes aussi dans un extrait) ;
- **extraits qui commencent au début** (`train.start_crop_p`, `--start-crop-p`) : 25 % des extraits d'entraînement
  partent de 0:00, pour que le modèle voie des intros. 0 = tirages identiques à avant.

**Plan de comparaison : 3 graines, à graine égale.** Un entraînement seul varie de 0,08 à 0,11 en F1 : une paire de
runs ne permet pas de conclure. Le lanceur entraîne donc, pour les graines 1, 2 et 3, la **base** (sans `pos`) et
**pos + 25 % d'extraits au début**, en les alternant (une paire comparable dès les deux premiers runs). Puis il
compare les deux groupes (`scripts/compare_runs.py` : F1 avec instrument fold par fold, règles et semi-HMM, et AP,
moyenne ± écart-type) et compte les intros (`scripts/intro_report.py`). Tout se refait avec les annotations
actuelles : pas besoin du run de référence `bigru_mert_panns_video`, entraîné avant les corrections.

| Runs (`-Only` / arguments) | Pour |
|---|---|
| 1, 3, 5 : `bigru_mert_panns_video_seed{1,2,3}` | la base, sans `pos` |
| 2, 4, 6 : `bigru_mert_panns_video_pos_start25_seed{1,2,3}` | la piste complète |
| 7, 8, 9 (pas lancés par défaut) : `bigru_mert_panns_video_pos_seed{1,2,3}` | `pos` seul, à faire seulement si la piste complète aide |

```powershell
.\scripts\train_intro.ps1                          # Windows (GPU NVIDIA pris d'office) : les 6 runs, puis les rapports
.\scripts\train_intro.ps1 -Folds 0 -MaxEpochs 1 -Suffix _essai -Only 1,2    # essai rapide avant (quelques minutes)
.\scripts\train_intro.ps1 -Only 7,8,9              # ensuite, si utile : pos seul
```
```bash
./scripts/train_intro.sh                           # macOS / Linux, mêmes runs (garde le Mac éveillé)
```
`train.py` prend par défaut `cuda`, sinon `mps` (GPU des Mac Apple Silicon), sinon le CPU. Un run terminé
(`semihmm_report.json` présent) est sauté : on peut relancer après une interruption. Résultats :
`outputs/logs/intro_compare.log` (tableau des moyennes) et `outputs/logs/intro_report.log` (intros).
Les runs de base `bigru_mert_panns_video_seed{1,2,3}` sont les mêmes que ceux des branches `bigru-songcenter` et
`tcn` (même code, mêmes graines) : déjà calculés ailleurs, il suffit de copier leurs dossiers dans `outputs/runs/`
pour qu'ils soient sautés.

À juger sur le nombre d'**intros prises** (10 pour la référence) et les **solos du début trouvés** (14 sur 18), puis
sur le F1 moyen : un écart plus petit que les écarts-types ne permet pas de conclure. La modalité `pos` est en
opt-in : `model.modalities` du config ne change pas.

### Deux scores : strict et avec la règle intro/solo

**Constat.** On a réécouté les fausses alarmes du début des vidéos : ce sont des **intros qu'on peut confondre avec
un solo** (un instrument seul au premier plan avant le thème), ou des **solos non annotés**. Ce sont des
ambiguïtés d'annotation plus que des erreurs du modèle, et ni le modèle (`pos`, extraits au début) ni le décodage
(semi-HMM qui connaît le début) n'arrivent à les distinguer.

**Règle intro/solo** (`INTRO_START_S = 15` dans `evaluation/metrics.py`). Un solo prédit est une **« intro/solo »** si :
1. il **commence dans les 15 premières secondes** de la vidéo ;
2. il n'est **apparié à aucun** solo annoté (IoU < 0,5 avec tous) ;
3. il ne **chevauche aucun** solo annoté.

Dans le score **« avec intros »**, une intro/solo n'est **pas une fausse alarme** (elle est retirée des solos
prédits). Rien d'autre ne change.

**Limites, choisies pour que le score reste honnête :**
- **Le score strict reste le score principal.** Il ne change pas, et c'est **lui qui sert à régler le décodage**
  (`tune_params`, choix du semi-HMM fold par fold). Le score « avec intros » est une **deuxième lecture des mêmes
  prédictions**, jamais un objectif : sinon le décodage apprendrait que prédire un solo au début est gratuit.
- **C'est un changement de règle de comptage, pas une amélioration du modèle.** Les deux scores sont toujours
  donnés ensemble, avec le **nombre de prédictions non comptées**.
- **À sens unique** : un vrai solo du début **raté** compte toujours comme raté. Seules les prédictions en trop sont
  excusées.
- **Une prédiction qui touche un solo annoté reste une erreur** (solo mal découpé, intro fusionnée avec le solo).
- **15 s n'a pas été réglé sur les erreurs** : c'est le « début » déjà utilisé par `intro_report.py` avant ce choix.
  **Pas de limite de durée** (ce serait un seuil arbitraire de plus) : une prédiction qui commence à 7 s et dure 2 min
  est excusée ; c'est visible dans le nombre de prédictions non comptées.
- **Elle cache aussi les vraies fausses alarmes du début.** Sur le dev, on les a écoutées ; sur le test, on ne pourra
  pas le vérifier sans regarder les prédictions. La règle étant automatique, elle s'applique au test sans choix à la
  main.
- **Les solos oubliés trouvés à l'écoute** doivent être **ajoutés au CSV comme vrais solos** (correction
  d'annotation, utile aussi à l'apprentissage) : la règle sert aux intros ambiguës, pas à corriger les annotations.

**Où on la voit :** `train.py` / `evaluate.py` (ligne « Avec la règle intro/solo »), `eval_semihmm.py`
(« + règle intro/solo », écrit `f1_inst_intro`, `f1_intro`, `precision_intro`, `n_intro` dans
`semihmm_report.json`), `compare_runs.py` (colonne « semi-HMM + intro/solo », moyenne ± écart-type),
`intro_report.py` (colonne « F1 inst + intro/solo »). **Pas besoin de réentraîner** : relancer
`scripts/eval_semihmm.py --run <run>` (quelques minutes) ajoute les deux scores à un run existant.

**En sortie** (`predict.py`, JSON et CSV) : chaque solo prédit a une colonne **`type`** : `intro_solo` s'il commence
dans les 15 premières secondes (on ne peut pas trancher : intro ou solo), sinon `solo`. **Il est gardé** avec ses
timecodes et son instrument, pour pouvoir l'intégrer quand même aux archives ; le tableau affiché le signale.

**Résultat sur le meilleur modèle actuel** (`bigru_mert_panns_video`, mert + panns + vidéo, annotations corrigées,
76 vidéos, 180 solos ; mêmes prédictions et mêmes réglages pour les deux scores) :

| Fold par fold (chiffre honnête) | F1 inst strict | F1 inst + intro/solo | Écart | Précision strict → intro/solo | Non comptés |
|---|---|---|---|---|---|
| **semi-HMM** | **0,635** | **0,654** | +0,019 | 0,721 → 0,771 | 10 / 154 prédits |
| règles | 0,599 | 0,617 | +0,018 | 0,652 → 0,695 | 10 / 164 prédits |

Le rappel ne change pas (0,617 avec le semi-HMM : 111 solos trouvés sur 180). Les 10 intro/solo non comptées sont
celles listées par `intro_report.py` (Sade, Van Morrison ×2, Lonnie Liston Smith ×2, Muddy Waters, Marcus Miller,
Jacob Collier, Gary Moore, Dédé Ceccarelli), dont une qui dure 78 s (Lonnie Liston Smith, 15 → 93 s).
Un seul entraînement : pour la moyenne sur 3 graines, relancer `eval_semihmm.py` sur les runs `..._seed{1,2,3}`
puis `compare_runs.py`.

### Diagnostic des erreurs (`scripts/diagnose_errors.py`)

Donne **une cause à chaque solo annoté** et un type à chaque fausse alarme, pour un run (semi-HMM, réglages choisis
fold par fold ; lancer `eval_semihmm.py` avant). Écrit `<run>/diagnostic.json`, lu par `compare_runs.py`.

```powershell
.venv\Scripts\python.exe scripts/diagnose_errors.py --run outputs/runs/bigru_mert_panns_video
```

Meilleur modèle actuel (`bigru_mert_panns_video`, 180 solos, F1 inst 0,635) :

| Cause | Solos |
|---|---|
| trouvé, bon instrument | 106 (59 %) |
| mauvais instrument | 5 |
| **fusionné** avec un solo voisin (une prédiction couvre >= 50 % des deux) | **29** |
| **mal découpé** (touché, IoU < 0,5) | **14** |
| pas détecté, mais le réseau l'entend (p(solo) >= 0,5 sur >= 50 % des fenêtres) : supprimé par le décodage | 2 (+1 à moitié) |
| pas détecté, le réseau ne l'entend pas | 23 (Dr Feelgood ×4, Elton John ×3, Mira, Polo Hofer, Mahavishnu, Don Burrows ×2...) |

Fausses alarmes (43) : 24 **touchent un solo annoté** (débordement, fusion), 10 au début de la vidéo (règle
intro/solo), 9 isolées (p(solo) 0,52 à 0,83 : peut-être des solos non annotés, à écouter).

- **Les frontières sont le premier problème** : 43 solos ratés (fusionnés ou mal découpés) et 24 fausses alarmes.
- **Solos courts** (< 30 s) : 15 trouvés sur 51 (14 fusionnés, 13 pas entendus, 5 mal découpés, 2 supprimés par le
  décodage). Au-delà de 2 min : 93 % trouvés.
- **Le décodage n'est pas en cause** : sans aucune pénalité par solo (`solo_cost = 0`), +3 solos courts trouvés mais
  +18 fausses alarmes ; le meilleur `solo_cost` fixe ne gagne que ~0,01, sur les mêmes données (optimiste).
- **Solos fusionnés où l'instrument change** : 15 des 29. Le réseau ne voit le changement que dans 2 enchaînements
  sur 7 (basse courte prise pour le sax chez Sade, synthé pris pour une guitare chez Deep Purple, clarinette pour
  des cuivres...) : couper au changement d'instrument prédit ne récupérerait presque rien.

### Piste « frontières » : négative, code retiré

Garder dans la loss le centre des trous courts entre deux solos et peser ×3 les fenêtres hors solo à moins de 10 s
d'un solo (`--gap-weight`, branche `bigru-frontieres`). Graine 1 : F1 inst semi-HMM 0,581 → 0,578, solos fusionnés
36 → 41 (le but était de les réduire). Le code a été retiré de main ; il reste sur la branche.

**Attention** : les chiffres de validation sont un peu optimistes (le seuil et l'arrêt sont choisis sur la
validation). Le chiffre honnête est celui du test, à calculer une seule fois, quand tous les choix sont faits.

### Piste TCN : remplacer le BiGRU par des convolutions temporelles (à égalité, gardée en option)

**Résultat (3 graines, `outputs/logs/tcn_comparison.txt`)** : semi-HMM 0,590 ± 0,025 contre 0,607 ± 0,017 pour le
BiGRU, règles 0,572 ± 0,029 contre 0,546 ± 0,016, AP 0,832 contre 0,833. Les écarts sont dans le bruit et le TCN
n'est pas plus stable. Le BiGRU reste le modèle par défaut.

**Pourquoi** : la lecture du temps compte (la régression logistique sans modèle temporel plafonne à 0,487 de F1 avec
instrument, contre 0,585 pour le BiGRU, anciennes annotations). Le problème actuel est surtout l'**instabilité** : le
même BiGRU réentraîné varie de 0,08 à 0,11 en F1. Un TCN (*temporal convolutional network*) est le modèle courant en
détection d'événements sonores. Sans récurrence, il s'entraîne en général de façon plus stable, et la portée de son
contexte est fixée d'avance au lieu d'être apprise.

**Modèle** (`models/temporal.py`, `model.temporal: tcn` ou `--temporal tcn`) : le reste du modèle ne change pas
(projections, Modality Dropout, 2 têtes), seul le BiGRU est remplacé.

| Élément | Choix | Pourquoi |
|---|---|---|
| Blocs | 6 blocs résiduels : LayerNorm → convolution 1D (noyau 3) → GELU → dropout, + entrée | chaque bloc ajoute du contexte sans abîmer ce que voient les précédents |
| Dilatations | 1, 2, 4, 8, 16, 32 (`tcn_dilations`) | chaque fenêtre voit 127 fenêtres, soit **±31,5 s** : un solo dure ~1 min |
| Convolutions centrées | pas causales | comme le BiGRU, voit avant et après (retard de 1-3 s du réalisateur) |
| Largeur | 96 canaux (`tcn_channels`) | ~186 000 paramètres pour la partie temporelle, comme le BiGRU (~174 000) : la comparaison ne mesure pas un effet de taille |
| Padding | remis à zéro avant chaque bloc | un extrait paddé dans un batch donne le même résultat que seul (testé) |

Les anciens checkpoints (sans clé `temporal`) se rechargent en BiGRU. Le nom du run commence par `tcn_` au lieu de
`bigru_`. `--seed` et `scripts/compare_runs.py` sont repris tels quels de la branche `bigru-songcenter`.

**Comparaison à lancer** : 3 graines par modèle, mêmes modalités, puis comparer les moyennes. Durée mesurée sur CPU
(torch sans CUDA) : ~26 s par époque pour le TCN, ~50 s pour le BiGRU. Avec un arrêt vers 25-35 époques, compter
~1 h par run de 5 folds pour le TCN, ~2 h pour le BiGRU, soit ~9 h pour les 6 runs. Beaucoup moins sur GPU.

Tout est dans `scripts/run_tcn_comparison.sh` : les 6 runs, puis le tableau de `compare_runs.py`
(`outputs/logs/tcn_comparison.txt`). Le script vérifie d'abord les features et fait 1 époque par modèle (quelques
minutes). Il reprend où il s'était arrêté (un run fini est sauté) et empêche le Mac de se mettre en veille.

**Lancer sur un Mac (Apple Silicon)** : `train.py` prend d'office le GPU Apple (`mps`) quand il n'y a pas de CUDA.
Seul l'entraînement tourne sur le Mac : il ne faut ni les vidéos ni `ultralytics`, seulement le cache de features.

```bash
git clone https://github.com/TheoSchlaeppi/MJF_solodetection.git && cd MJF_solodetection && git switch tcn
python3 -m venv .venv && .venv/bin/pip install numpy scipy pyyaml tqdm scikit-learn torch pytest
# copier data/features/ depuis la machine d'extraction : mert/MERT-v1-95M, panns/Cnn14, video_v2 (~2,1 Go)
.venv/bin/python -m pytest -q tests/test_tcn.py tests/test_bigru.py
CHECK_ONLY=1 ./scripts/run_tcn_comparison.sh     # vérification seule, quelques minutes
./scripts/run_tcn_comparison.sh                  # les 6 runs + la comparaison
DEVICE=cpu ./scripts/run_tcn_comparison.sh       # si le GPU Apple pose problème
```

Le GPU Apple n'a pas été testé (machine de développement sous Windows, sans MPS) : la vérification du début est là
pour ça. `PYTORCH_ENABLE_MPS_FALLBACK=1` (posé par le script) fait passer sur le CPU une opération absente de MPS.

À regarder : la moyenne du F1 avec instrument (semi-HMM, fold par fold), mais aussi son **écart-type entre graines**.
Un TCN au même score moyen mais plus stable serait déjà un gain : les comparaisons suivantes deviendraient lisibles.
Si le TCN gagne, on pourra essayer un contexte plus long (dilatation 64 : ±63,5 s).

### Essais retirés du code : nouveauté de Foote et juge XGBoost

Deux essais pour mieux **découper** les solos à partir de la sortie du BiGRU, sans le réentraîner (prédictions hors
fold du run `bigru_mert_panns_video`). Tous deux négatifs : le code a été retiré de main (il reste dans l'historique
git, commits `bfa61cd` et `3625025`).

**Nouveauté de Foote** (idée du Jazz Structure Dataset, Balke et al., TISMIR 2022). Sur les features en cache (MERT
moyenné sur les couches + PANNs, normalisés par vidéo), on compare à chaque instant les 8 s d'avant et les 8 s d'après
(noyau en damier sur la matrice d'auto-similarité) : la courbe a un pic là où le son change nettement, par exemple
au passage d'un soliste à un autre. Utilisée comme **bonus sur la transition « solo → solo enchaîné »** du semi-HMM,
pour couper deux solos collés. Source (audio, vidéo, les deux), largeur du noyau et poids choisis sur 4 folds et
évalués sur le 5e. Résultat sur 4 runs : écart de F1 inst avec le semi-HMM seul dans [−0,006 ; +0,011],
[−0,026 ; +0,005], [−0,020 ; 0] et [−0,056 ; +0,002] (IC 95 %) : aucun gain.

**Juge XGBoost.** Au lieu d'un seul décodage, on propose beaucoup de solos candidats (règles à plusieurs réglages,
semi-HMM, coupures aux changements d'instrument et aux pics de nouveauté de Foote : ~970 candidats par vidéo, 91 %
des solos annotés atteignables). Pour chaque candidat, une vingtaine de features : probabilités du BiGRU dedans et
autour, pentes aux bords, stabilité de l'instrument, contrastes MERT / PANNs / vidéo avec les alentours, nouveauté
aux bornes. XGBoost prédit l'IoU du candidat avec le vrai solo le plus proche, puis on garde l'ensemble de candidats
sans chevauchement de note maximale (programmation dynamique). Appris et seuillé sur 4 folds, évalué sur le 5e.

| | F1 inst | Précision | Rappel | Solos courts trouvés |
|---|---|---|---|---|
| semi-HMM (référence) | **0,633** | 0,703 | 0,617 | 31 % |
| XGBoost, sortie du BiGRU seulement | 0,601 | 0,660 | 0,572 | 24 % |
| XGBoost + features d'avant le BiGRU | 0,552 | 0,662 | 0,511 | 16 % |

Ajouter les features d'avant le BiGRU fait **pire** (IC 95 % de l'écart avec le semi-HMM : [−0,154 ; −0,008]) :
avec ~76 vidéos, le juge sur-apprend. Le BiGRU a déjà résumé l'essentiel de ces features.

## Pistes vidéo à discuter

### Sans ré-extraction

Nouvelles features calculables depuis `features/pose/` (`extract_video_features.py --features-only`, ~2 min,
sans vidéo ni GPU) :

| Idée | En une phrase | Statut |
|---|---|---|
| `main_is_singer` | probabilité CLIP « chanteur » de la personne principale : un gros plan sur le chanteur annonce plutôt *pas* de solo | à mesurer |
| Plan de foule | beaucoup de personnes, toutes petites, aucune dominante : dit au modèle quand se méfier de `has_inst` (le public n'a pas d'instrument) | à mesurer |
| Densité de cuts (10 s) | le rythme du montage plutôt qu'un cut isolé (seul, un cut ne dit rien : AUC 0,50) | à mesurer |
| Mouvement principal ÷ autres | le musicien filmé bouge-t-il plus que ceux qui l'accompagnent ? | à mesurer |

### Avec ré-extraction partielle

**Exploiter davantage CLIP.** La seule feature vidéo issue de CLIP est la meilleure ; celles calculées à la main
depuis les squelettes sont faibles. Le signal utile semble être dans **ce que montre l'image**, plus que dans le
mouvement. Aujourd'hui, CLIP ne voit que la personne principale et on ne garde que 15 probabilités.

| Ajout | Intérêt |
|---|---|
| Embedding CLIP de l'image entière (512 valeurs, ~2/s) | équivalent visuel de MERT : le modèle apprend lui-même ce qui annonce un solo (cadrage, éclairage, scène) |
| Type de plan en zero-shot (« gros plan sur un musicien qui joue », « plan large du groupe », « le public »...) | mesure directement le geste du réalisateur, et repère les plans sur le public |
| CLIP sur les 3 plus grandes personnes | combien de musiciens avec instrument sont visibles |

Coût : **ré-extraction partielle** (les images ne sont pas gardées), mais **sans YOLO** : les boîtes de toutes
les personnes sont déjà dans `features/pose/`. Une passe CLIP seule à 2 images/s, estimée à 20-40 min sur GPU.
