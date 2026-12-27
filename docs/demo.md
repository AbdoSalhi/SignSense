# Démonstration au professeur — environ 4 minutes

**Précondition :** entraîner les deux modèles et générer les métriques. Si cela reste bloqué, présenter clairement une démonstration d’interface et de tests techniques, sans l’appeler démonstration de reconnaissance.

1. **30 s — Objectif.** « SignSense localise les panneaux, reconnaît l’une des 43 classes allemandes et consulte une description bilingue. Tout le calcul est local et aucun service payant n’est utilisé. »
2. **45 s — Image indépendante.** Lancer `python -m signsense.gui`, ouvrir une scène réelle, démarrer. Montrer la boîte puis sélectionner le panneau et expliquer les deux scores et la signification.
3. **45 s — Plusieurs panneaux et refus.** Montrer une image à plusieurs panneaux puis une image sans panneau. Montrer un cas réel incertain s’il existe ; ne pas inventer de cas ni de résultat.
4. **45 s — Vidéo/webcam.** Démarrer une vidéo, observer le suivi et les FPS mesurées. Arrêter, sélectionner la webcam disponible et relancer. Montrer que l’interface reste utilisable et que la caméra est libérée.
5. **45 s — Méthode et mesures.** Présenter les partitions par piste, les ensembles de test officiels, la matrice de confusion, le macro F1, la mAP et la précision/rappel conjointes. Citer uniquement les valeurs effectivement générées.
6. **30 s — Limites.** Montrer un vrai échec et expliquer les limites de taille, éclairage et couverture géographique. Les scores ne sont pas des garanties et le catalogue n’explique pas le raisonnement neuronal.
