# Plant Disease Detection

Ce projet détecte des maladies de plantes à partir d'images de feuilles en utilisant le **transfer learning EfficientNetB0**.
Le code est organisé autour de trois fichiers principaux : `config.py`, `model.py` et `main.py`.

---

## 📌 Aperçu
- Chargement des images depuis `data/PlantVillage/`
- Entraînement d'un modèle CNN avec `EfficientNetB0`
- Évaluation automatique sur un jeu de test
- Prédiction sur une image unique ou un dossier d’images
- Résultats exportés dans `outputs/`

## 🧩 Structure du projet
- `config.py` : configuration globale, chemins, hyperparamètres
- `model.py` : préparation des données, construction du modèle, entraînement, évaluation et inférence
- `main.py` : interface CLI pour `train` et `predict`
- `data/PlantVillage/` : dataset de feuilles de plantes organisées par classe
- `outputs/` : fichiers de sortie, graphiques et modèles enregistrés
- `requirements.txt` : dépendances Python

## ⚙️ Installation
1. Ouvrez un terminal dans le dossier du projet.
2. Créez un environnement virtuel et activez-le :
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
3. Installez les dépendances :
```powershell
pip install -r requirements.txt
```

## 🚀 Utilisation
### Entraîner le modèle
```powershell
python main.py train
```

### Prédiction sur une image
```powershell
python main.py predict --image "data\PlantVillage\Potato___healthy\00fc2ee5-729f-4757-8aeb-65c3355874f2___RS_HL 1864.JPG"
```

### Prédiction sur un dossier
```powershell
python main.py predict --folder data\PlantVillage\Potato___healthy
```

## 📂 Données
Le dataset principal se trouve dans `data/PlantVillage/` et contient des classes telles que :
- `Pepper__bell___Bacterial_spot`
- `Pepper__bell___healthy`
- `Potato___Early_blight`
- `Potato___healthy`
- `Tomato_Bacterial_spot`
- `Tomato_healthy`
- `Tomato_Late_blight`
- ... et d'autres maladies de tomate

## 📈 Résultats & visualisation
Le projet génère plusieurs graphiques dans `outputs/` pour suivre l'entraînement et analyser les performances.

### Courbes d'entraînement
<img src="outputs/training_curves.png" alt="Courbes d'entraînement" width="700" />

### Matrice de confusion
<img src="outputs/confusion_matrix.png" alt="Matrice de confusion" width="700" />

### Exemples de prédictions
<img src="outputs/prediction_display.png" alt="Résultat de prédiction" width="700" />

### Erreurs principales
<img src="outputs/top10_misclassified.png" alt="Top 10 erreurs" width="700" />

## 📤 Fichiers exportés
Dans `outputs/`, vous trouverez notamment :
- `best_model.keras` : modèle sauvegardé
- `training_curves.png` : courbes de perte et précision
- `confusion_matrix.png` : matrice de confusion
- `classification_report.txt` : rapport de classification
- `top10_misclassified.png` : cas mal classés les plus importants
- `training_history.json` : historique d'entraînement
- `project.log` : journal d'exécution

## ✅ Conseils d’usage
- Utilisez des images nettes et bien cadrées
- Privilégiez les feuilles entières sans ombres excessives
- Testez plusieurs images et classes pour vérifier la robustesse

## 🔧 Notes
- Le modèle utilise `EfficientNetB0` pré-entraîné sur ImageNet.
- Si vous n’avez pas accès à l’intégralité du dataset, conservez la structure `data/PlantVillage/<classe>/` pour que le script fonctionne correctement.

---

## 📦 Commandes rapides
```powershell
python --version
pip install -r requirements.txt
python main.py train
python main.py predict --folder data\PlantVillage\Potato___healthy
```
