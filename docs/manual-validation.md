# Validation réelle à compléter après entraînement

Conserver les exemples indépendants hors de Git et noter leur provenance/autorisation. Ne pas utiliser le test officiel pour ajuster les seuils. Reporter la configuration, les deux hashes de modèles et le matériel dans chaque compte rendu.

| Scénario | Observation attendue à vérifier | État actuel |
|---|---|---|
| Image claire indépendante | Bonne boîte et classe, description correcte | Non exécuté |
| Plusieurs panneaux | Une piste par panneau, scores indépendants | Non exécuté |
| Aucun panneau | Vérifier et compter les faux positifs | Non exécuté avec modèle |
| Petit / distant | Noter omissions et taille en pixels | Non exécuté |
| Flou, ombre | Noter erreurs/refus sans les masquer | Non exécuté |
| Occultation partielle | Vérifier suivi et risque de mauvaise classe | Non exécuté |
| Vidéo réelle | FPS après préchauffage, latence, stabilité | Non exécuté avec modèle |
| Webcam réelle | Start, Stop, relance, fermeture, autre app libérée | Non exécuté avec modèle |
| Déconnexion webcam | Message d’erreur puis fermeture propre | Test mécanique uniquement |
| Hors ligne | Couper réseau après setup ; image et vidéo fonctionnent | Non exécuté avec modèle |

Commandes :

```powershell
python -m signsense.infer --source "C:\exemples\scene.jpg" --output outputs/validation/image
python -m signsense.infer --source "C:\exemples\route.mp4" --output outputs/validation/video
python -m signsense.infer --source camera:0 --display --max-frames 300
Get-FileHash models/classifier.pt, models/detector.pt -Algorithm SHA256
```

Examiner les faux positifs, faux négatifs, classes erronées et refus séparément. Ajouter les captures et mesures effectivement observées au rapport ; aucune case de cette grille ne prouve une reconnaissance tant que les modèles ne sont pas disponibles.
