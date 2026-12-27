# SignSense — Real-Time Traffic Sign Recognition

Application universitaire locale et gratuite : détection de panneaux dans une scène, classification parmi les **43 classes GTSRB**, puis explication en français ou anglais. Aucun compte, API payante ou service cloud requis pour l’inférence.

**État réel au 8 décembre 2026 : code implémenté, modèles absents.** L’installation et les téléchargements ont échoué dans l’environnement d’exécution (`getaddrinfo failed`). La reconnaissance n’a donc pas été validée. Les tests de mécanique utilisent des fixtures explicitement synthétiques ; aucune prédiction simulée n’est montrée dans l’application. Voir [docs/verification.md](docs/verification.md).

## 1. Installation Windows

Ouvrir PowerShell dans le dossier SignSense. Python **3.12 64 bits** est conseillé ; inclure Tcl/Tk à l’installation. Environ 10 Go libres sont recommandés pour l’environnement, les archives, les images converties et les résultats.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Compute cuda
```

Ce script crée `.venv`, installe PyTorch 2.7.1 / Torchvision 0.22.1 avec CUDA 12.8 puis les dépendances épinglées. Ce couple figure dans la [documentation officielle PyTorch](https://pytorch.org/get-started/previous-versions/). La RTX 5080 détectée possède 16 Go de VRAM ; CUDA est à **vérifier après installation**, car le Python préinstallé utilise un PyTorch CPU. Le toolkit CUDA séparé n’est pas requis pour les wheels. Pour une autre machine sans GPU NVIDIA :

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Compute cpu
```

Activer ensuite l’environnement, ou utiliser son exécutable directement :

```powershell
.\.venv\Scripts\Activate.ps1
python -m signsense.doctor
```

Si PowerShell bloque l’activation, toutes les commandes `python` ci-dessous peuvent être remplacées par `.\.venv\Scripts\python.exe`. Le script sauvegarde aussi `requirements-installed.txt` après une installation réussie. Les versions épinglées n’ont pas pu être installées/testées ici ; ne pas présenter cette spécification comme un environnement déjà validé.

## 2. Données officielles

```powershell
python -m signsense.data download
python -m signsense.data prepare
```

Sources : [page maintenue des auteurs](https://github.com/houbensebastian/GermanTrafficSignBenchmarks), [GTSRB officiel](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html), [GTSDB officiel](https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html).

En cas de réseau bloqué, télécharger les quatre ZIP officiels depuis ces pages et les placer dans `data/downloads/` : `GTSRB_Final_Training_Images.zip`, `GTSRB_Final_Test_Images.zip`, `GTSRB_Final_Test_GT.zip`, `FullIJCNN2013.zip`. Relancer `download` pour vérifier/extraitre ces fichiers locaux, puis `prepare`. Ne pas substituer un autre jeu de données sans adapter et vérifier les annotations.

Les archives restent séparées des données brutes (`data/raw/`) et préparées (`data/processed/`). Les ZIP sont vérifiés par CRC ; les tailles GTSRB officielles sont contrôlées. Un SHA-256 observé est enregistré pour la reproductibilité, sans être présenté comme une signature fournie par l’éditeur. Le script refuse les chemins ZIP sortant du dossier cible.

GTSRB : 39 209 images d’entraînement attendues, séparation stratifiée par **classe et piste de panneau physique** (préfixe avant `_`). Environ 20 % des pistes servent à la validation ; les 12 630 images officielles de test restent réservées à l’évaluation finale. On redimensionne l’image entière du panneau, comme à l’inférence, sans utiliser les ROI du test pour aider le modèle.

GTSDB : scènes 0–599 pour le développement, 600–899 pour le test officiel. Les scènes de développement sont regroupées par blocs contigus de 30 avant séparation (480 entraînement / 120 validation). Les identités de séquence ne sont pas fournies : cette précaution ne prouve pas une indépendance parfaite entre scènes. Toutes les boîtes annotées sont conservées dans une classe `traffic_sign`, y compris celles hors des trois catégories historiques de la compétition. Chaque image sans panneau garde un fichier d’annotation vide. Les indices de pixels bas/droite inclusifs sont convertis en coordonnées de bord avant normalisation YOLO.

Vérifier visuellement `data/processed/gtsdb/annotation_preview.jpg` et les rapports `integrity.json` avant l’entraînement. GTSRB produit un rapport de distribution et refuse les images corrompues, classes absentes ou annotations manquantes.

## 3. Entraîner les deux modèles

```powershell
python -m signsense.train classifier --epochs 15 --batch 128 --device auto
python -m signsense.train detector --epochs 60 --batch 8 --size 640 --device auto
```

Le classifieur est MobileNetV3-Small préentraîné ImageNet, avec une sortie de 43 classes. Le détecteur est YOLO11n préentraîné COCO puis **réentraîné sur GTSDB** ; les poids COCO génériques sont refusés par l’application. Ces poids initiaux sont téléchargés au premier entraînement. Les descriptions sont dans `signsense/classes.json`, sans LLM.

Ces durées sont des points de départ, sans garantie de qualité. Choisir l’époque et les seuils sur la validation. Les meilleures versions sont sauvegardées dans `models/classifier.pt` et `models/detector.pt`. Les métadonnées, courbes de loss/accuracy et journaux accompagnent les modèles. YOLO écrit aussi dans `runs/detect/signsense/`.

```powershell
python -m signsense.train classifier --resume models/classifier_last.pt --epochs 25
python -m signsense.train detector --resume runs/detect/signsense/weights/last.pt
```

La reprise du classifieur restaure modèle, optimiseur et générateurs torch. Pour YOLO, `--resume` reprend la configuration de l’entraînement interrompu. Ne pas lancer deux entraînements dans le même dossier de sortie. Les transformations d’entraînement comprennent luminosité modérée, flou, petites rotations et perspective ; aucun retournement horizontal ou vertical. Taille classifieur 96×96 pour limiter les coûts ; normalisation ImageNet identique en entraînement et en inférence. Le déséquilibre n’est pas corrigé arbitrairement : examiner les distributions et le macro F1 de validation avant d’ajuster l’apprentissage.

Alternative facultative : [notebooks/free_gpu_training.ipynb](notebooks/free_gpu_training.ipynb), pour un environnement GPU gratuit si disponible. Aucun abonnement requis, disponibilité non garantie. L’application locale n’en dépend pas.

Tout le parcours de téléchargement, préparation, entraînement puis évaluation peut aussi être lancé par :

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train-all.ps1
```

## 4. Interface et inférence

Après installation : double-cliquer `launch.bat`, ou lancer :

```powershell
python -m signsense.gui
```

Choisir Image, Vidéo ou un index de caméra, régler les deux seuils, puis Démarrer. Arrêter libère la capture. Les modèles sont chargés une seule fois, dans un worker distinct de l’interface. La webcam conserve uniquement la dernière image disponible ; les résultats affichés passent aussi par une file de taille 1. Les vidéos sont décodées séquentiellement. Cliquer un panneau dans la liste pour voir son crop, sa classe, sa catégorie et sa signification. L’historique supprime les doublons par piste/classe et reste limité. L’export d’image est disponible dans l’interface.

**Choix UI :** Tkinter remplace la préférence PySide6 du cahier des charges, car il est fourni avec Python sur ce PC et permet de tester l’interface malgré le blocage réseau. L’architecture des modèles reste celle demandée. Aucun navigateur ni serveur local à démarrer.

Ligne de commande :

```powershell
python -m signsense.infer --source "C:\chemin\scene.jpg" --output outputs/image
python -m signsense.infer --source "C:\chemin\route.mp4" --output outputs/video
python -m signsense.infer --source camera:0 --max-frames 300 --display --output outputs/camera
```

`--display` permet d’arrêter avec Q. Pour une webcam sans limite, Ctrl+C ferme la capture via `finally`. Les images produisent une annotation JPEG et un JSON ; les vidéos un MP4 annoté, un JSONL et un bilan de vitesse. Les vidéos enregistrées conservent toutes les images et leur FPS source (repli 25 si métadonnée invalide). La webcam produit un journal, sans export vidéo à une cadence artificielle.

Les boîtes sont rognées aux limites de l’image et les crops invalides sont ignorés. OpenCV fournit BGR ; les crops sont convertis en RGB avant le classifieur. Un suivi IoU associe chaque panneau à une piste et lisse ses scores séparément. Une confiance ou marge insuffisante affiche **Incertain / Uncertain**, sans lui attribuer de signification. Les scores du détecteur et du classifieur sont affichés séparément : leur produit n’est pas une probabilité calibrée. Le suivi IoU peut échanger des identités lors d’occlusions ou mouvements rapides.

Les descriptions sont bilingues ; les libellés incrustés dans l’image restent anglais pour le rendu OpenCV. La signification d’un panneau est une information de catalogue, **pas une explication du raisonnement du réseau**.

`config.json` configure les chemins des modèles, le device, les seuils, la taille YOLO et le suivi. Les chemins sont relatifs au fichier de configuration. `--config chemin.json` est accepté par GUI, CLI et évaluation. Après installation et entraînement, l’inférence ne contient aucun téléchargement et fonctionne hors ligne.

## 5. Évaluation et vitesse

```powershell
python -m signsense.evaluate classifier
python -m signsense.evaluate detector
python -m signsense.evaluate pipeline --iou 0.5
```

Les résultats apparaissent dans `outputs/evaluation/` : accuracy, macro F1, précision/rappel par classe et matrice de confusion lisible du classifieur ; précision/rappel et mAP du détecteur ; précision/rappel conjointes de localisation + classe, erreurs, refus, omissions et résultats selon la taille des panneaux.

L’évaluation complète associe les boîtes une à une par IoU décroissante, sans utiliser la classe pour favoriser un appariement. Une paire est correcte si IoU ≥ 0,5 **et** classe exacte. Les prédictions incertaines sont comptées comme incorrectes. Une mauvaise classe contribue à une fausse prédiction et une vérité non reconnue dans les métriques conjointes. Le fichier JSON décrit les dénominateurs et les limites de mesure.

Le benchmark de scènes préchauffe trois passes puis mesure décodage + détection + classification + rendu. Le CLI vidéo mesure aussi l’écriture vidéo ; l’interface affiche la durée du worker, sans inclure la peinture Tk. Ces périmètres sont distincts et documentés. 15–30 FPS est un objectif, **pas un résultat mesuré**. Ne pas ajuster les seuils à partir du test officiel.

Compléter ensuite [docs/manual-validation.md](docs/manual-validation.md) avec des images et vidéos indépendantes. Un bon résultat sur les panneaux allemands ne démontre pas une couverture de tous les panneaux marocains ou internationaux.

## 6. Tests et dépannage

```powershell
python -m unittest discover -s tests -v
python -m signsense.gui --smoke-test
```

Les tests mécaniques couvrent coordonnées, ID, séparation de pistes, incertitude, crops, suivi, absence de modèles, vidéo et arrêt de capture. Le test de prétraitement/sérialisation est ignoré si Torchvision n’est pas installé. Il utilise alors des poids aléatoires uniquement pour contrôler la sérialisation, jamais comme preuve de reconnaissance.

| Problème | Action |
|---|---|
| `getaddrinfo failed` / installation impossible | Vérifier DNS, accès Internet, proxy ; relancer `setup.ps1`. Cela bloque données et entraînement. |
| `No module named ...` | Utiliser le Python de `.venv` et terminer `setup.ps1`. |
| Modèles absents | Télécharger/préparer les données et entraîner les deux modèles. Aucune prédiction de secours n’est créée. |
| CUDA indisponible | Vérifier `python -m signsense.doctor`, pilote NVIDIA et installation des wheels cu128 ; utiliser CPU si nécessaire. |
| Mémoire GPU insuffisante | Réduire `--batch` du détecteur à 4 ou 2 ; éviter d’autres applications GPU. |
| Caméra indisponible | Activer l’accès caméra pour applications de bureau dans Windows ; fermer Teams/Zoom ; essayer 0, 1, 2. |
| `_tkinter` absent | Réparer l’installation Python et sélectionner Tcl/Tk. |
| Panneau petit, flou, refusé | Examiner les données de validation, les seuils et la taille YOLO ; conserver les limites dans le rapport. |
| Interface en attente au premier démarrage | Chargement des modèles et préchauffage ; les calculs restent hors du fil UI. |

## Organisation et livrables

`signsense/data.py` : acquisition/annotation ; `train.py` : apprentissage ; `model.py` : prétraitement ; `pipeline.py` : inférence ; `tracking.py` : lissage par piste ; `media.py` : capture ; `gui.py` : interface ; `infer.py` : CLI ; `evaluate.py` : métriques ; `classes.json` : catalogue ; `tests/` : contrôles ciblés ; `docs/` : provenance, rapport, démonstration, vérification.

Lire [docs/licenses.md](docs/licenses.md) avant redistribution. Le code est proposé sous AGPL-3.0-or-later. Les licences des logiciels, poids initiaux et données sont distinctes. Les données, modèles et enregistrements ne sont pas ajoutés à Git par défaut.
