# MJF_solodetection

Projet CS-433 : détecter **quand un solo commence et finit** dans des vidéos de concerts du
Montreux Jazz Festival (1970–2020).

## Principe

```
vidéo .mp4 ─┬─ audio ─► MERT, PANNs (figés) ──────────────┐
            │                                             ├─► 1 ligne de features / 0,5 s ─► BiGRU / TCN ─► solo oui/non
            └─ image ─► YOLO-Pose + tracking + CLIP ──────┘        (même grille pour tout)        (à venir)
```

- **Extracteurs pré-entraînés figés** : avec ~200 solos annotés, entraîner ces gros modèles mènerait au
  surapprentissage. On calcule leurs features **une seule fois** et on les met en cache.
- **Grille commune de 0,5 s** (`features/windowing.py`) : audio, vidéo et labels ont une ligne par fenêtre,
  la fenêtre k couvre `[k·0,5 ; (k+1)·0,5)` s.
- **Petit modèle temporel** entraîné sur ces features, avec *Modality Dropout* (apprendre à se passer
  d'une modalité absente ou peu fiable, ex. vieilles vidéos floues).

## Données

Rien n'est dans le repo : tout vit dans `$MJF_DATA_ROOT` (par défaut `C:\MJF_DATA_ROOT`, sinon le mettre
dans un fichier `.env`, voir `.env.example`).

```
$MJF_DATA_ROOT/
  raw/video/                      99 vidéos de concerts (.mp4)
  raw/audio/                      .mp4.wav inutilisables (AAC dans un conteneur WAV) → l'audio est lu dans les .mp4
  raw/solos_timecodes_split.csv   210 solos annotés + split (lu par le code)
  features/                       cache généré par les scripts
```

**Split** (`scripts/make_splits.ps1`, graine 42, copie de référence dans `annotations/`) :
20 vidéos de **test**, jamais utilisées pendant le développement, + 5 **folds** de validation croisée
(15-17 vidéos chacun). Choix :
- découpage **par concert** (`recording_key`) : deux vidéos d'un même concert restent ensemble, sinon le
  modèle reconnaîtrait la salle ou le musicien au lieu du solo ;
- stratifié par **période** (1970-89, 1990-99, 2000-09, 2010+) et équilibré en nombre et en durée de solos ;
- pas de genre : il n'est pas dans le CSV.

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
- **Vitesses relatives au corps** (poignet − milieu des épaules, ÷ largeur des épaules) : un panoramique ou un
  zoom de caméra ne crée pas de faux mouvement, et gros plan / plan large ont la même échelle.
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

## Structure

```
configs/              default.yaml, trackers/ (ByteTrack, BoT-SORT)
scripts/              extraction, visualiseurs, make_splits.ps1
src/solodetection/
  data/               annotations, splits
  features/
    windowing.py      grille de 0,5 s      store.py   lecture/écriture .npz
    audio/            io (ffmpeg), MERT, PANNs
    video/            pose_tracking, framing, kinematics, instruments, video_features
  models/ training/ evaluation/ baselines/    (à venir)
  utils/              paths ($MJF_DATA_ROOT), config
annotations/          CSV de référence (versionné)
tests/                tests sur données synthétiques
```

## Limites connues

- Features vidéo **pas encore validées sur les vraies vidéos** (pertinence à mesurer : AUC solo / hors solo
  par feature, puis ablation).
- Vieilles vidéos (basse résolution) : points du corps et instruments moins fiables ; les features de
  fiabilité le signalent au modèle.
- Le réalisateur coupe souvent vers le soliste avec 1-3 s de retard : le BiGRU bidirectionnel doit le compenser.
