# SignSense — Rapport de projet

## Problématique et portée

Localiser des panneaux dans des scènes routières puis reconnaître leur classe en temps réel, sur un PC local, sans API ou hébergement payants. La sortie comprend boîtes, scores séparés et signification du panneau. Il s’agit d’un prototype universitaire ; aucune performance de reconnaissance réelle n’a encore été mesurée.

## Trois tâches distinctes

La détection répond « où se trouve un panneau ? ». La classification répond « quelle classe parmi les 43 classes GTSRB ? ». L’interprétation consulte un catalogue bilingue correspondant à l’ID reconnu. Elle explique le panneau et ne constitue pas une explication causale du réseau neuronal.

## Données et protocole

GTSDB apporte 900 scènes annotées pour la localisation ; les 600 premières servent au développement, les 300 dernières au test. Toutes les annotations sont converties vers une classe YOLO unique, sans supprimer les autres panneaux annotés. Les négatifs ont des fichiers vides. Des blocs contigus de 30 scènes limitent le mélange de scènes proches, sans preuve formelle d’indépendance de séquence.

GTSRB apporte 43 classes ; les pistes de vues d’un même panneau physique restent dans une seule partition. Les ensembles de test officiels restent réservés à l’évaluation finale. Les images corrompues, ID hors plage et incohérences de dimensions bloquent la préparation.

## Architecture

YOLO11n, initialisé avec des poids COCO, doit être affiné sur GTSDB. Chaque boîte valide est découpée et convertie BGR vers RGB. MobileNetV3-Small, initialisé sur ImageNet, reçoit les crops à 96×96, normalisés avec moyenne/écart-type ImageNet. Sa dernière couche produit 43 logits. Les scores softmax sont lissés par piste IoU puis filtrés par confiance et marge entre les deux meilleures classes.

Les modèles se chargent une fois ; le worker effectue le calcul, Tkinter affiche les résultats. Ce choix UI remplace PySide6 afin de fonctionner avec la bibliothèque déjà disponible. La webcam maintient une seule image récente et les vidéos évitent toute file croissante. Les ressources sont libérées à l’arrêt et à la fermeture.

## Entraînement et choix

Valeurs initiales : classifieur 15 époques, batch 128, AdamW à 0,001 ; détecteur 60 époques, batch 8, taille 640. Ces paramètres devront être validés sur la machine après installation CUDA. Seed 42, prétraitement partagé, sauvegarde de la meilleure validation, reprise possible. Luminosité modérée, perspective, rotation limitée et flou constituent les augmentations ; les flips directionnels sont interdits. Les distributions et erreurs de validation décideront d’une éventuelle correction du déséquilibre.

## Résultats effectivement disponibles

| Mesure | État |
|---|---|
| Accuracy / macro F1 GTSRB | Non mesurés : modèles et données absents |
| Précision / rappel / mAP GTSDB | Non mesurés |
| Localisation + classe à IoU ≥ 0,5 | Non mesurées |
| FPS et latence avec modèles entraînés | Non mesurés ; 15–30 FPS demeure un objectif |
| Tests techniques | Voir docs/verification.md pour les résultats réellement exécutés |
| Matériel | Windows, Python 3.12, 32 Go RAM, RTX 5080 16 Go ; Python préinstallé CPU-only |

Blocage concret : les connexions pip échouent avec `getaddrinfo failed`. Il n’a pas été possible d’installer Torchvision/Ultralytics ni d’obtenir les données et poids initiaux. Le code de préparation, d’entraînement et les API réelles n’ont pas pu être validés de bout en bout. Aucun chiffre issu d’un autre projet n’est présenté comme résultat SignSense.

## Évaluation prévue et reproductible

Le classifieur produit accuracy, macro F1, précision/rappel par classe, confusion et liste d’erreurs. YOLO produit précision/rappel, mAP50 et mAP50–95. La chaîne complète utilise un appariement IoU glouton une-à-une indépendant de la classe ; un succès exige IoU ≥ 0,5 et classe exacte. Les refus restent des erreurs. Les résultats sont ventilés par aire du panneau. Un préchauffage précède la mesure de latence et FPS ; le périmètre précis de chaque benchmark figure dans les JSON.

## Limites et échecs à documenter

Panneaux petits, flous, masqués, éclairage difficile, fonds proches et classes inconnues peuvent causer omissions ou erreurs. La confiance ne garantit pas la détection d’inconnus. Les panneaux allemands ne couvrent pas toute la signalisation marocaine/internationale. Le suivi IoU n’assure pas une identité correcte lors de croisements ou d’occlusions. Il reste à enregistrer des exemples d’échecs réels et à évaluer une vidéo et la webcam avec les modèles appris.

## Améliorations

Après validation de la base : davantage de scènes indépendantes, analyse des petites boîtes, réglage des seuils sur validation, calibration des scores, éventuellement ONNX après comparaison des sorties et vitesses. Grad-CAM serait une visualisation indicative d’attention du classifieur et non une explication certaine. Ne pas retarder les mesures réelles pour ajouter ces options.
