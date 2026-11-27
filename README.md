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

Les labels (timecodes des solos) sont dans `annotations/solos_timecodes.csv`, versionné dans le repo.

Les vidéos et l'audio ne sont **pas** dans ce repo et ne doivent jamais y être ajoutés.
Copier `.env.example` en `.env` et définir `MJF_DATA_ROOT` (chemin absolu, hors du repo). Arborescence attendue :

```
$MJF_DATA_ROOT/
  raw/video/          vidéos de concerts
  raw/audio/          pistes audio
  features/           cache des features extraites (généré par scripts/)
```
