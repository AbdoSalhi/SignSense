"""Official GTSRB ID order. Descriptions describe the sign, not model reasoning."""
from .common import write_json, ROOT

NAMES = [
("Speed limit 20 km/h", "Limitation à 20 km/h", "Do not exceed 20 km/h.", "Ne pas dépasser 20 km/h."),
("Speed limit 30 km/h", "Limitation à 30 km/h", "Do not exceed 30 km/h.", "Ne pas dépasser 30 km/h."),
("Speed limit 50 km/h", "Limitation à 50 km/h", "Do not exceed 50 km/h.", "Ne pas dépasser 50 km/h."),
("Speed limit 60 km/h", "Limitation à 60 km/h", "Do not exceed 60 km/h.", "Ne pas dépasser 60 km/h."),
("Speed limit 70 km/h", "Limitation à 70 km/h", "Do not exceed 70 km/h.", "Ne pas dépasser 70 km/h."),
("Speed limit 80 km/h", "Limitation à 80 km/h", "Do not exceed 80 km/h.", "Ne pas dépasser 80 km/h."),
("End of speed limit 80 km/h", "Fin de limitation à 80 km/h", "The posted 80 km/h limit ends; other applicable limits remain.", "La limitation à 80 km/h prend fin ; les autres limitations applicables restent valables."),
("Speed limit 100 km/h", "Limitation à 100 km/h", "Do not exceed 100 km/h.", "Ne pas dépasser 100 km/h."),
("Speed limit 120 km/h", "Limitation à 120 km/h", "Do not exceed 120 km/h.", "Ne pas dépasser 120 km/h."),
("No passing", "Interdiction de dépasser", "Overtaking motor vehicles is prohibited, subject to local rules.", "Dépassement des véhicules à moteur interdit, selon les règles locales."),
("No passing for vehicles over 3.5 tonnes", "Dépassement interdit aux véhicules de plus de 3,5 t", "Vehicles over 3.5 tonnes must not overtake.", "Les véhicules de plus de 3,5 tonnes ne doivent pas dépasser."),
("Right of way at next intersection", "Priorité à la prochaine intersection", "You have priority at the next intersection.", "Vous avez la priorité à la prochaine intersection."),
("Priority road", "Route prioritaire", "Priority road; remain alert at intersections.", "Route prioritaire ; rester vigilant aux intersections."),
("Yield", "Cédez le passage", "Give way to traffic on the priority road.", "Céder le passage aux usagers de la voie prioritaire."),
("Stop", "Stop", "Come to a complete stop and give way.", "Marquer un arrêt complet puis céder le passage."),
("No vehicles", "Circulation interdite", "Vehicle traffic is prohibited in both directions.", "Circulation des véhicules interdite dans les deux sens."),
("Vehicles over 3.5 tonnes prohibited", "Véhicules de plus de 3,5 t interdits", "Vehicles over 3.5 tonnes may not enter.", "Accès interdit aux véhicules de plus de 3,5 tonnes."),
("No entry", "Sens interdit", "Do not enter from this direction.", "Ne pas entrer dans ce sens."),
("General caution", "Danger général", "Unspecified danger ahead; slow down and observe.", "Danger non précisé ; ralentir et observer."),
("Dangerous curve left", "Virage dangereux à gauche", "A dangerous left bend is ahead.", "Virage dangereux à gauche à venir."),
("Dangerous curve right", "Virage dangereux à droite", "A dangerous right bend is ahead.", "Virage dangereux à droite à venir."),
("Double curve", "Succession de virages", "A sequence of bends begins ahead.", "Succession de virages à venir."),
("Bumpy road", "Chaussée déformée", "Uneven road surface ahead.", "Chaussée irrégulière à venir."),
("Slippery road", "Chaussée glissante", "The road may be slippery.", "Risque de chaussée glissante."),
("Road narrows on the right", "Chaussée rétrécie à droite", "The road narrows from the right.", "La chaussée se rétrécit du côté droit."),
("Road work", "Travaux", "Road works ahead; watch for workers and temporary routing.", "Travaux à venir ; surveiller les ouvriers et la signalisation temporaire."),
("Traffic signals", "Feux tricolores", "Traffic lights ahead.", "Feux de circulation à venir."),
("Pedestrians", "Piétons", "Pedestrians may cross ahead.", "Présence possible de piétons."),
("Children crossing", "Passage d’enfants", "Children may cross; reduce speed.", "Des enfants peuvent traverser ; ralentir."),
("Bicycles crossing", "Débouché de cyclistes", "Cyclists may cross the road.", "Des cyclistes peuvent traverser la route."),
("Beware of ice or snow", "Risque de verglas ou neige", "Ice or snow may reduce grip.", "Neige ou verglas pouvant réduire l’adhérence."),
("Wild animals crossing", "Passage d’animaux sauvages", "Wild animals may cross the road.", "Des animaux sauvages peuvent traverser."),
("End of speed and passing limits", "Fin des limitations de vitesse et de dépassement", "Previous posted speed and passing restrictions end; general rules still apply.", "Fin des restrictions signalées de vitesse et de dépassement ; les règles générales restent applicables."),
("Turn right ahead", "Direction obligatoire à droite", "Turn right at the indicated point.", "Tourner à droite au point indiqué."),
("Turn left ahead", "Direction obligatoire à gauche", "Turn left at the indicated point.", "Tourner à gauche au point indiqué."),
("Ahead only", "Tout droit obligatoire", "Continue straight ahead.", "Continuer tout droit."),
("Go straight or right", "Tout droit ou à droite", "Continue straight or turn right.", "Continuer tout droit ou tourner à droite."),
("Go straight or left", "Tout droit ou à gauche", "Continue straight or turn left.", "Continuer tout droit ou tourner à gauche."),
("Keep right", "Contournement par la droite", "Pass to the right of the obstacle.", "Passer à droite de l’obstacle."),
("Keep left", "Contournement par la gauche", "Pass to the left of the obstacle.", "Passer à gauche de l’obstacle."),
("Roundabout mandatory", "Sens giratoire obligatoire", "Follow the indicated roundabout circulation direction.", "Suivre le sens de circulation du giratoire."),
("End of no passing", "Fin d’interdiction de dépasser", "The posted passing restriction ends.", "Fin de l’interdiction signalée de dépasser."),
("End of no passing for vehicles over 3.5 tonnes", "Fin d’interdiction de dépasser pour les plus de 3,5 t", "The passing restriction for vehicles over 3.5 tonnes ends.", "Fin d’interdiction de dépasser pour les véhicules de plus de 3,5 tonnes.")]


def generate():
    warning = {11,18,19,20,21,22,23,24,25,26,27,28,29,30,31}
    rows = []
    for i, (en, fr, meaning_en, meaning_fr) in enumerate(NAMES):
        category = "warning" if i in warning else "mandatory" if 33 <= i <= 40 else "priority" if i in (12,13,14) else "end_of_restriction" if i in (6,32,41,42) else "prohibitory"
        rows.append({"id":i, "name_en":en, "name_fr":fr, "category":category, "meaning_en":meaning_en, "meaning_fr":meaning_fr})
    write_json(ROOT / "signsense/classes.json", rows)


if __name__ == "__main__":
    generate()
