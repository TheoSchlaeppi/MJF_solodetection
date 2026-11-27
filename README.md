# MJF_solodetection

Projet CS-433 : détection de solos musicaux dans des extraits de concerts du Montreux Jazz Festival (1970–2020).

Approche en deux étapes : extracteurs pré-entraînés **figés** (MERT, PANNs, YOLO-Pose + ByteTrack, YOLO-World en option)
→ features alignées sur des fenêtres de 0,5 s → classifieur temporel léger (BiGRU / TCN) avec Modality Dropout.

## Structure

```
configs/            configurations YAML des expériences
scripts/            points d'entrée CLI (extraction, entraînement, évaluation)
src/solodetection/
  data/             annotations, Dataset, splits stratifiés décennie × genre
  features/
    windowing.py    grille temporelle commune de 0,5 s
    audio/          MERT, PANNs
    video/          pose + tracking, cadrage/coupures, cinématique, instruments (opt.)
  models/           projections, modality dropout, BiGRU/TCN, modèle de fusion
  baselines/        baselines unimodales et heuristiques
  training/         boucle d'entraînement
  evaluation/       métriques par fenêtre et par segment
  utils/paths.py    résolution de $MJF_DATA_ROOT
annotations/        CSV des timecodes de solos (versionné)
notebooks/          exploration
tests/              tests sur données synthétiques
outputs/            checkpoints, logs (non versionné)
reports/            figures et rapport
```

## Données

Le code lit les labels (timecodes des solos + split train/val/test) dans `$MJF_DATA_ROOT/raw/solos_timecodes_split.csv`.
Le dossier `annotations/` du repo garde les versions de référence, générées par `scripts/make_splits.ps1` :
après une modification du split, recopier le CSV dans `raw/`.

Les vidéos et l'audio ne sont **pas** dans ce repo et ne doivent jamais y être ajoutés.
Arborescence attendue :

```
$MJF_DATA_ROOT/
  raw/video/          vidéos de concerts
  raw/audio/          pistes audio .mp4.wav (non utilisées : AAC dans un conteneur WAV, illisible ;
                      l'audio est extrait directement des vidéos)
  raw/solos_timecodes_split.csv   annotations + split train/val/test (lu par le code)
  features/           cache des features extraites (généré par scripts/)
```

Le code trouve le dossier de données tout seul (`src/solodetection/utils/paths.py`), dans cet ordre :

1. si la variable d'environnement `MJF_DATA_ROOT` est définie → on l'utilise ;
2. sinon, si un fichier `.env` existe à la racine du repo et contient `MJF_DATA_ROOT=...` → on l'utilise ;
3. sinon, si `C:\MJF_DATA_ROOT` existe → on l'utilise (emplacement par défaut) ;
4. sinon → erreur explicite.

Si tes données sont à `C:\MJF_DATA_ROOT`, il n'y a rien à configurer. Sinon, copier `.env.example` en `.env`
et y mettre ton chemin (le `.env` n'est jamais versionné).
