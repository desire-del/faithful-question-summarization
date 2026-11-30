# Journal des constats

> Les résultats notables, au fil de l'eau, destinés au README final. Chaque entrée renvoie à sa preuve.

## 2026-11-27 : 2 % du test MEDIQA 2021 sont dans le jeu d'entraînement officiel
- 2 des 100 questions du test officiel MEDIQA 2021, tâche 1, apparaissent **mot pour mot** dans
  MeQSum, qui est le jeu d'entraînement recommandé par la tâche (Jaccard = 1,0 sur les 3-grammes de mots) :
  - `mediqa2021_test:276` = `meqsum:1-123706665.xml.txt` (seconde dose de ROR administrée par erreur) ;
  - `mediqa2021_test:318` = `meqsum:17713.txt` (perte du goût et de l'odorat après une chirurgie).
- Conséquence : tout système entraîné sur MeQSum complet (le cas de la littérature, FocusMed compris)
  a vu ces 2 questions et leurs références. L'effet sur la moyenne est faible, mais c'est une fuite.
  Nous les retirons de l'entraînement.
- Preuve : `data/manifests/splits_v1.json`, section `audit` ; règle dans DESIGN §3 ; écart noté dans PROTOCOL §8.
- Pour le rapport : on pourra évaluer aussi « test sans ces 2 questions » pour montrer que la conclusion ne change pas.

## 2026-11-27 : observations du go/no-go (sondes synthétiques, zero-shot)
- Qwen3.5-0.8B perd du jargon (« hypothyroidism ») et recopie certaines questions.
- Qwen3.5-4B garde le jargon mais produit des résumés 2 à 3 fois plus longs que les références.
- Preuve : `docs/GO_NO_GO.md`, `reports/go_no_go/`.

## 2026-11-27 : SummaC sous transformers 5 donne silencieusement de faux scores
- Le paquet de référence (`summac==0.0.4`) ne s'installe pas avec transformers 5 (il exige huggingface-hub ≤ 0.17).
  Notre réimplémentation donnait d'abord un écart moyen de **0,34** avec la référence (et jusqu'à 1,12), pour deux raisons :
  1. le tokenizer ALBERT ne renvoie plus les `token_type_ids` par défaut, et le modèle NLI les utilise ;
  2. transformers 5 convertit `spiece.model` autrement que la 4.35 (« -marie », « (cmt) »...).
- Correctif : on demande explicitement les segments, et on embarque le `tokenizer.json` exporté par transformers 4.35.2
  (hash vérifié au chargement). Résultat : un écart maximal de **1e-6** sur 60 paires, comparé à la référence installée dans un
  environnement isolé (`reports/summac/equivalence.json`, essais ratés conservés).
- Pour le rapport : toute comparaison de SummaC avec la littérature dépend de ce détail. Nos chiffres sont alignés sur le paquet d'origine.

## 2026-11-27 : extracteur de jargon choisi sur des annotations de référence
- Un ensemble OpenMed ×3 + procédures DistilBERT donne F1 = 0,73 sur CHQA (P 0,87, R 0,63), après correction de l'agrégation (v3). Détails dans `docs/EXTRACTOR.md`.

## 2026-11-27 : question ouverte sur SummaC et l'objectif H4
- Sur le dev, les **résumés d'experts eux-mêmes** obtiennent un SummaC-ZS moyen de **−0,016**
  (`runs/smoke_oracle`, implémentation alignée sur `summac==0.0.4`). FocusMed annonce 0,603 pour son système
  et 0,448 pour BART sur le test MEDIQA.
- SummaC (NLI source ⇒ résumé) récompense mécaniquement les phrases **recopiées** de la source : un objectif
  « SummaC > 0,603 » peut entrer en tension avec notre pénalité anti-recopie.
- Vérification prévue : la reproduction de BART (phase 1) donnera notre SummaC pour BART, à comparer à son 0,448.
  Si l'écart est grand, la configuration de FocusMed diffère de celle par défaut. On le documentera, et la partie
  SummaC de H4 sera rapportée avec cette réserve. *(Mise à jour : la baseline de recopie ci-dessous a tranché, le critère est retiré de H4.) Mise à jour du 2026-11-30 : à ROUGE-L égal, notre BART obtient −0,044 sur le test contre 0,448 annoncé, et la configuration de FocusMed n'est publiée ni dans l'article ni dans son code.)*

## 2026-11-27 : une baseline qui recopie la question bat l'« état de l'art » en SummaC
- Sur le dev (150 questions), avec notre SummaC-ZS aligné sur `summac==0.0.4` :

  | Système | SummaC-ZS | ROUGE-L | Mots |
  |---|---|---|---|
  | Résumés d'experts (références) | **−0,016** | 1,000 | 9,6 |
  | « Recopier la dernière phrase-question du patient » | **+0,738** | 0,137 | 15,1 |

  Par exemple, « Any advice? » obtient +0,93 alors que la référence d'expert (« Where can I find information on hair loss
  on the lower extremities in men, including causes and treatment? ») obtient −0,79.
- Interprétation : SummaC mesure si chaque phrase du résumé est **impliquée par une phrase de la source** (NLI). Une phrase
  recopiée est trivialement impliquée par elle-même. Les reformulations d'experts, elles, ne le sont pas, d'autant qu'un modèle
  NLI juge mal une *question* (qui n'affirme rien).
- Conséquence : sur cette tâche, SummaC n'est **pas** une preuve de fidélité. Il récompense l'extraction. Le 0,603 de FocusMed
  n'est pas un objectif pertinent en soi. On rapportera toujours SummaC **avec** le taux de recopie et la baseline de recopie
  comme repère. **Décision du 2026-11-27 : le critère SummaC est retiré de H4** (PROTOCOL §8), avant tout résultat de nos systèmes.


## 2026-11-30 : sous transformers 5, BART-large s'entraîne en fp16 sans prévenir, et diverge
- Première recherche du taux d'apprentissage sur Colab (L4, bf16) : la loss d'entraînement **monte** dès les premiers pas
  (2,98 → 23,7 → 94 à lr = 1e-5 ; jusqu'à 1 400 à 3e-5), ROUGE-L dev = 0,05. Les deux runs sont écartés, gardés sur Drive comme
  preuve. **Le test n'a pas été touché** (registre vide).
- Cause : le checkpoint figé de `facebook/bart-large` est stocké en **fp16** (`HalfStorage` dans `pytorch_model.bin`, 1,02 Go),
  et transformers 5 charge par défaut un modèle dans son dtype de stockage (`dtype="auto"`, contre fp32 en 4.x). AdamW
  travaille alors sur des poids fp16. L'autocast bf16 ne change que les calculs, pas les poids.
- Expérience contrôlée (même code `train_sft`, mêmes données, lr = 1e-5, BART-base, 40 pas) :

  | Checkpoint | Loss tous les 10 pas | Loss dev |
  |---|---|---|
  | fp32 | 3,36 → 2,23 → 2,03 → 1,90 | 2,09 |
  | fp16, avant correctif | 44 → 49 → 43 → 35 | 33,8 |
  | fp16, après correctif | 3,36 → 2,23 → 2,03 → 1,90 | 2,09 |

- Correctif : poids maîtres chargés explicitement en fp32, et entraînement refusé si un poids entraînable n'est pas en fp32
  (`train_sft.check_master_weights`). La vérification préalable (`scripts/preflight.py`) entraîne désormais un BART minuscule
  réenregistré en fp16, pour reproduire ce piège.
- Effet secondaire : le modèle cassé a produit un résumé vide, et `bert-score` 0.3.13 plante sur une chaîne vide sous
  transformers 5. Les paires vides reçoivent désormais 0, la convention du paquet lui-même.
- Pour le rapport : une reproduction de la littérature sous transformers 5 peut échouer silencieusement pour cette raison.
  La loss qui monte dès le début, et non une instabilité tardive, est la signature à reconnaître.

## 2026-11-30 : BART-large reproduit la référence MEDIQA 2021 (ROUGE-L 0,289 ± 0,006 contre 0,293)
- Protocole (PROTOCOL §3) : grille de taux {1e-5, 3e-5, 5e-5} avec le seed 0, choix sur le ROUGE-L dev (greedy), puis
  seeds 0 à 2 au taux choisi, puis **un seul** accès journalisé au test (`bart_reproduction`, fermé). Runs sur A100 40 Go,
  autocast bf16 sur poids fp32, commit `12e80ad`. L'arrêt anticipé intervient entre 4 et 6 époques (1 à 2 min d'entraînement par run).
- Test officiel MEDIQA 2021 (100 questions), moyenne ± écart-type sur 3 seeds :

  | Décodage | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore | SummaC-ZS | JR | HR | Recopie | Mots |
  |---|---|---|---|---|---|---|---|---|---|
  | greedy | 0,318 ± 0,008 | 0,111 ± 0,007 | **0,289 ± 0,006** | 0,911 | −0,044 | 0,467 | 0,123 | 0,067 | 9,2 |
  | beam4 | 0,307 ± 0,012 | 0,111 ± 0,008 | 0,283 ± 0,010 | 0,909 | −0,013 | 0,451 | 0,114 | 0,106 | 8,8 |
  | BART selon FocusMed (tableau V) | – | – | 0,293 | 0,747 | 0,448 | – | – | – | – |

- **ROUGE-L** : écart de −0,004 (greedy) et de −0,010 (beam4), dans la tolérance de ±0,02 du DoD de la phase 1. L'ancre est validée.
- **BERTScore et SummaC ne sont pas comparables** à ceux de FocusMed. Leur article n'en donne pas la configuration (modèle et
  rescaling pour BERTScore, modèle NLI et granularité pour SummaC-ZS). Leur code publié (`github.com/DUT-LiuChao/FocusMed`) ne
  calcule ni ROUGE, ni BERTScore, ni SummaC, et ses dépendances ne contiennent ni `bert-score` ni `summac`. Nos valeurs suivent
  les configurations par défaut : BERTScore roberta-large couche 17 sans rescaling ; SummaC-ZS vitc par phrases, aligné à 1e-6
  sur `summac==0.0.4`. Un écart SummaC de 0,49 à ROUGE-L égal ne peut venir que d'un calcul différent. H4 ne dépend déjà plus de SummaC.
- Provenance : la note du tableau V de FocusMed indique que certaines baselines ont été relancées, faute de split fixe pour MeQSum.
  Pour les chiffres MEDIQA de BART, l'article ne dit pas s'ils ont été relancés ou repris d'ailleurs.
- **Le choix du taux est peu discriminant** : ROUGE-L dev de 0,407 (1e-5), 0,388 (3e-5) et 0,401 (5e-5) avec un seul seed, alors
  que les 3 seeds à 1e-5 vont de 0,390 à 0,407. 1e-5 est aussi le bas de la grille. La grille était fixée à l'avance, on la garde
  et on le note comme limite.
- Beam4 bat greedy sur le dev (0,415 contre 0,398) mais pas sur le test (0,283 contre 0,289) : c'est dans le bruit des seeds.
- **Point de départ pour la suite** : sur le test, BART garde 47 % du jargon essentiel (JR = 0,467 ; 0,63 sur le dev), et 12 % de
  ses termes de jargon ne figurent ni dans la question ni dans la référence (HR = 0,12). C'est la marge que vise la récompense.
  JR reste indulgent, puisque l'extracteur a un rappel de 0,63.
- Preuves : `results/phase1_bart/` (manifestes, prédictions, scores par exemple), `reports/sft/bart_lr_selection.json`,
  `reports/sft/bart_dev.md`, `reports/sft/bart_test_reproduction.json`, `reports/test_ledger.jsonl`.

## 2026-11-30 : sur des résumés, l'extracteur de jargon est plus fiable que sur des questions, avec un angle mort
- Sur 30 résumés de référence du dev : précision 0,92, rappel 0,77 (contre 0,87 et 0,63 sur les questions CHQA). Pré-annotation
  par Claude, relue et validée par l'auteur.
- Angle mort : les qualificatifs hors du span détecté (« prenatal genetic testing » réduit à « genetic testing », « autoimmune
  nerve disorder » à « nerve disorder »). Leur perte est invisible pour la récompense. L'annotation humaine (critère « contexte
  critique perdu ») doit le mesurer.
- Preuve : `docs/EXTRACTOR.md`, section « Vérification sur des résumés ».

## 2026-11-30 : l'erreur principale de BART n'est pas le jargon, c'est le focus
- Analyse d'erreurs sur le dev (150 questions, 3 seeds, greedy) : `notebooks/analysis/01_bart_error_analysis.ipynb`.
  Le test n'est analysé qu'en agrégé, pour ne pas orienter les phases suivantes d'après lui.
- **Gabarit** : 39 % des résumés commencent par « What are the treatments » (9 % des références) ; 13 % de débuts distincts
  contre 75 % chez les experts. **Focus** : 34 % des prédictions n'ont aucune intention commune avec la référence (ROUGE-L
  0,27 contre 0,46). Les questions fermées (11 % des références) ne sont presque jamais reproduites (0,2 %).
- **Jargon** : 50 % des prédictions gardent tout le jargon essentiel. Le modèle garde la maladie et perd l'acte ou l'examen
  visé (27 actes perdus sur 27, 22 examens sur 27). 52 % des termes perdus ont été introduits par l'expert (normalisation,
  acronyme développé) : ce ne sont pas des oublis.
- **HR surestime les hallucinations** : parmi les termes « inventés », 27 % figurent mot pour mot dans la question
  (l'extracteur les y a ratés) et 34 % sont des variantes d'un mot de la question.
- Conséquences : la récompense R ne voit ni le focus ni le gabarit ; HR doit accepter un terme présent dans le texte de la
  question avant tout entraînement avec R (correctif proposé, à décider).
