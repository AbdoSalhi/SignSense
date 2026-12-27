# Provenance et licences — vérification du 8 décembre 2026

| Élément | Source primaire | Conditions / limites |
|---|---|---|
| Code SignSense | Ce dossier | AGPL-3.0-or-later, voir LICENSE. |
| Ultralytics et poids YOLO11n initiaux | https://docs.ultralytics.com/ et https://www.ultralytics.com/license | AGPL-3.0 dans la voie gratuite retenue. Respecter les obligations de source lors de distribution ou mise à disposition réseau ; une licence propriétaire distincte n’est pas nécessaire pour ce projet ouvert. L’AGPL n’interdit pas en soi l’usage commercial conforme. |
| Détecteur entraîné | Entraînement local de YOLO11n sur GTSDB | Aucun poids actuellement disponible. L’éditeur Ultralytics indique que ses modèles entraînés sont AGPL-3.0 par défaut ; les droits des données restent distincts. |
| PyTorch / Torchvision code | https://github.com/pytorch/pytorch/blob/main/LICENSE et https://github.com/pytorch/vision/blob/main/LICENSE | Licences de type BSD, notices tierces incluses. |
| MobileNetV3-Small initial | https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html | `IMAGENET1K_V1`, téléchargement officiel Torchvision. La licence du code ne suffit pas à établir tous les droits sur les données ImageNet ou sur une redistribution des poids. Conserver la provenance ; vérifier les conditions avant redistribution/commercialisation. |
| Classifieur entraîné | Entraînement local sur GTSRB | Aucun poids actuellement disponible. Métadonnées dans le checkpoint et `classifier_training.json` après entraînement. Ne pas attribuer automatiquement aux données la licence du code. |
| GTSRB | https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html | Archive officielle disponible gratuitement, avec auteurs et références. Aucune licence standard explicite de redistribution commerciale n’a été confirmée dans la page consultée ; ne pas l’inventer comme CC0, CC-BY ou CC-BY-NC. Consulter les notices de l’archive téléchargée et les auteurs avant redistribution ou usage commercial. |
| GTSDB | https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html | Même distinction : téléchargement officiel gratuit ; aucune autorisation générale de redistribution commerciale affirmée ici. Lire ReadMe.txt après téléchargement. |
| OpenCV, NumPy, Pillow, scikit-learn, Matplotlib, Tcl/Tk | Notices livrées avec les distributions installées | Respectivement Apache-2.0 pour OpenCV récent, BSD pour NumPy/scikit-learn, HPND pour Pillow, licence Matplotlib/PSF et licences Tcl/Tk de type BSD. Conserver les notices exactes des versions distribuées. |

Les dépendances et archives n’ont pas pu être téléchargées pendant cette exécution (DNS bloqué). Leur contenu local et leurs notices intégrales restent donc à contrôler après installation. Le projet ne republie pas les jeux de données ; le script les récupère chez les auteurs. La disponibilité gratuite ne signifie pas absence d’obligations de licence.

Citer : Stallkamp, Schlipsing, Salmen et Igel, *The German Traffic Sign Recognition Benchmark: A multi-class classification competition*, IJCNN 2011, p. 1453–1460 ; et Houben, Stallkamp, Salmen, Schlipsing et Igel, *Detection of Traffic Signs in Real-World Images: The German Traffic Sign Detection Benchmark*, IJCNN 2013.
