# Solos qui commencent au début de la vidéo — note de réflexion

## La question

17 lignes de `solos_timecodes_split.csv` annotent un solo qui commence à
`00:00:00:00`. On s'est demandé s'il s'agissait plutôt d'**intros** (ouverture du
morceau, pas un solo au sens de notre définition) qu'il faudrait retirer des labels.

## Ce qu'on a vérifié

On a écouté les 5 cas qui ressemblaient le plus à des intros (segments courts, au
début, titre qui n'annonce pas de solo) : **ce sont bien des solos**. Ils sont gardés.

| recording_key | Vidéo | Instrument | Début → fin | Split | Verdict |
|---|---|---|---|---|---|
| 72PAVM04A11UM | T-Bone Walker Blues Band – *Woman You Must Be Crazy* | guitare électrique | 00:00:00:00 → 00:00:55:00 | dev f2 | solo |
| 91CASM36B11HD | Charles Brown – *Save Your Love For Me* | piano | 00:00:00:00 → 00:00:46:00 | dev f0 | solo |
| 98MDHA31A11BD | James Carter – *Lockjaw's Lament* | orgue | 00:00:00:00 → 00:01:22:00 | dev f3 | solo |
| 11STRA04A13XD | B.B. King – *Jam Session (2ème)* | guitare électrique | 00:00:00:00 → 00:01:20:00 | dev f2 | solo |
| 13CLUB28A11BR | Bob James, David Sanborn, Steve Gadd and James Genus – *Geste Humain* | piano | 00:00:00:00 → 00:01:00:00 | dev f3 | solo |

**Conclusion** : « commence à 0:00 » ne veut pas dire « intro ». Les vidéos sont des
extraits découpés dans des concerts (`fmobile_cut`) : une vidéo peut simplement
commencer au début d'un solo. Seule l'écoute permet de trancher, pas la position.

## Principes retenus

- **Solo tout le long** : si le morceau entier est un solo (un « Drum Solo », un
  pianiste seul du début à la fin), c'est un solo → on garde la ligne.
- **Vidéo sans solo** : c'est un cas normal, que le modèle doit apprendre à
  reconnaître. Si un jour on retire le seul solo d'une vidéo, il ne faut **pas**
  perdre la vidéo pour autant.
  - Problème : dans le CSV, une ligne = un solo. Une vidéo sans ligne disparaît du
    dataset.
  - Proposition : une ligne avec `recording_tc_in` et `recording_tc_out` **vides**
    signifierait « vidéo sans solo ». **Pas encore supporté** par
    `load_recordings()` (un timecode vide provoque une erreur) : à ajouter au code
    avant d'utiliser cette convention.

## Encore à écouter (si on a le temps)

Décision à noter : **solo** (on garde), **intro** (on retire ; ligne « sans solo »
si c'était le seul solo de la vidéo) ou **à corriger** (nouveaux timecodes).

### Solos à 00:00:00:00

| recording_key | Vidéo | Instrument | Début → fin | Split | Remarque | Décision |
|---|---|---|---|---|---|---|
| 72PAVM22A112i | Don Burrows Quartet – *Too Late Now* | flûte traversière | 00:00:00:00 → 00:04:44:00 | dev f2 | Très long | |
| 72PAVM25A112i | Ray Bryant – *Blues No. 3* | piano | 00:00:00:00 → 00:06:38:00 | test | Peut-être piano seul tout le morceau (→ solo) | |
| 73CCMX25A112i | Al Mouzon – *Earth* | batterie | 00:00:00:00 → 00:05:42:00 | dev f4 | Très long | |
| 74CCMX21A11UM | Art Ensemble Of Chicago – *Duffuipels* | trompette | 00:00:00:00 → 00:04:41:00 | dev f0 | Solo tout le long ou intro ? | |
| 76CASM16A111i | Nina Simone – *I Wish I Knew How It Would Feel To Be Free* | piano | 00:00:00:00 → 00:01:09:00 | test | Seul solo de la vidéo | |
| 96STRA37A12D2 | Santana – *Bass And Drums Solo* | basse | 00:00:00:00 → 00:02:17:00 | test | Le titre annonce un solo | |
| 04STRA13A11HD | Phil Collins – *Drum Thing* | batterie | 00:00:00:00 → 00:01:25:00 | dev f3 | Morceau centré sur la batterie | |
| 08STRA33A12HD | Lenny Kravitz – *Drum Solo* | batterie | 00:00:00:00 → 00:05:26:00 | dev f1 | Probablement solo tout le long | |
| 09STRA15A11HD | Alice Cooper – *Acoustic Solo* | guitare | 00:00:00:00 → 00:02:05:00 | test | Probablement solo tout le long | |
| 14CLUB17A11BR | Hiromi: The Trio Project – *Sakura Sakura* | piano | 00:00:00:00 → 00:08:11:00 | test | Probablement solo tout le long | |
| 15CLUB04A11BR | Bugge Wesseltoft and Friends – *Breed It* | clavier | 00:00:00:00 → 00:01:41:00 | dev f4 | Ligne ajoutée sur la branche `bigru` après réécoute | |
| 19MLAB34A11BR | Jacob Collier – *Best Part* | piano | 00:00:00:00 → 00:01:08:00 | dev f3 | Seul solo de la vidéo | |

### Solos qui commencent juste après le début

| recording_key | Vidéo | Instrument | Début → fin | Split | Décision |
|---|---|---|---|---|---|
| 00STRA16A12BD | B.B.King – *The Thrill Is Gone* | guitare électrique | 00:00:01:00 → 00:00:27:00 | dev f2 | |
| 13STRA28A11BR | Deep Purple – *Lazy* | synthé | 00:00:05:00 → 00:02:31:00 | dev f1 | |
| 73CCMX20A112i | Teddy Wilson – *After You've Gone* | clarinette | 00:00:07:00 → 00:01:49:00 | dev f3 | |
| 00STRA35A11BD | Youssou N'Dour – *Birima* | guitare électrique | 00:00:09:00 → 00:01:47:00 | dev f4 | |
| 73CCMX05B11UM | Dr. John and the Meters with Allen Toussaint – *Happy Time & I've Got To Get It* | piano | 00:00:11:00 → 00:01:31:00 | dev f0 | |
| 98MDHA46A11BD | Nguyen Lê, Maghreb and Friends – *Guinia* | guitare électrique | 00:00:14:00 → 00:01:50:00 | dev f0 | |
| 96STRA37A12D2 | Santana – *Black Magic Woman / Gypsy Woman (medley)* | guitare électrique | 00:00:15:00 → 00:01:13:00 | test | |

## Corrections faites au CSV à cette occasion

Trouvées à la réécoute et ajoutées à `solos_timecodes_split.csv` :

| Vidéo | Changement |
|---|---|
| Teddy Wilson – *After You've Gone* | + clarinette 00:04:02:00 → 00:04:41:00 |
| Al Mouzon – *Earth* | saxophone soprano 00:07:10:00 → fin corrigée de 00:09:55:00 à **00:10:53:00** |
| Al Mouzon – *Earth* | + clavier 00:11:12:00 → 00:14:44:00 |
| Al Mouzon – *Earth* | + saxophone 00:18:34:00 → 00:19:38:00 |
| Lonnie Liston Smith – *Aquarian Cycle* | + clavier 00:04:15:00 → 00:05:57:00 |

## Points d'attention

- **Test** : 6 des cas encore à écouter sont dans le test. Toute modification du test
  rend les scores déjà notés non comparables : à décider une fois, avant
  l'évaluation finale.
- **Ne pas relancer `scripts/make_splits.ps1`** : il régénère
  `solos_timecodes_split.csv` à partir de `solos_timecodes.csv` et effacerait toutes
  les corrections faites à la main.
- Le code lit la copie `$MJF_DATA_ROOT/raw/solos_timecodes_split.csv` : après une
  modification, recopier le CSV de `annotations/` dans `raw/`.
