"""Paths, class list and preprocessing shared by the training scripts."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELD = Path(os.getenv("FIELD_DATA", ROOT.parent / "field-data"))
PV = Path(os.getenv("PV_DATA", ROOT.parent / "crop-disease-detector" / "data"))
CACHE = FIELD / "cache"
SIDE = 256          # cached square side
SIZE = 224          # network input
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

RICE = {"Bacterialblight": "Rice___Bacterial_leaf_blight", "Blast": "Rice___Blast",
        "Brownspot": "Rice___Brown_spot", "Tungro": "Rice___Tungro"}
COTTON = {"Bacterial Blight": "Cotton___Bacterial_blight", "Curl Virus": "Cotton___Leaf_curl_virus",
          "Healthy Leaf": "Cotton___healthy", "Herbicide Growth Damage": "Cotton___Herbicide_damage",
          "Leaf Hopper Jassids": "Cotton___Jassid_damage", "Leaf Redding": "Cotton___Leaf_reddening"}

PLANTDOC = {
    "apple leaf": "Apple___healthy", "apple rust leaf": "Apple___Cedar_apple_rust",
    "apple scab leaf": "Apple___Apple_scab", "bell_pepper leaf": "Pepper,_bell___healthy",
    "bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot", "blueberry leaf": "Blueberry___healthy",
    "cherry leaf": "Cherry_(including_sour)___healthy",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight", "corn rust leaf": "Corn_(maize)___Common_rust_",
    "grape leaf": "Grape___healthy", "grape leaf black rot": "Grape___Black_rot",
    "peach leaf": "Peach___healthy", "potato leaf early blight": "Potato___Early_blight",
    "potato leaf late blight": "Potato___Late_blight", "potato leaf": "Potato___healthy",
    "raspberry leaf": "Raspberry___healthy", "soyabean leaf": "Soybean___healthy",
    "squash powdery mildew leaf": "Squash___Powdery_mildew", "strawberry leaf": "Strawberry___healthy",
    "tomato early blight leaf": "Tomato___Early_blight", "tomato leaf": "Tomato___healthy",
    "tomato leaf bacterial spot": "Tomato___Bacterial_spot", "tomato leaf late blight": "Tomato___Late_blight",
    "tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "tomato mold leaf": "Tomato___Leaf_Mold", "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
}


def class_names():
    import json
    pv = json.loads((ROOT / "data" / "class_names.json").read_text(encoding="utf-8"))
    return pv + sorted(RICE.values()) + sorted(COTTON.values())


def crop_of(name):
    return name.split("___")[0]
