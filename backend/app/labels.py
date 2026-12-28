LABELS = ["leaf_spot", "blight", "healthy", "virus"]

DISPLAY_NAMES = {
    "leaf_spot": "Leaf Spot",
    "blight": "Blight",
    "healthy": "Healthy",
    "virus": "Virus",
}

TREATMENT = {
    "leaf_spot": [
        "Remove heavily infected leaves and destroy them away from the field.",
        "Avoid overhead watering and improve air circulation between plants.",
        "Use a locally recommended fungicide only as per label and agriculture officer guidance.",
    ],
    "blight": [
        "Remove infected leaves/plant parts and avoid spreading spores while working.",
        "Keep leaves as dry as possible; water at the base of plants.",
        "Use a locally recommended blight fungicide only as per label guidance.",
    ],
    "healthy": [
        "No treatment is needed for this leaf.",
        "Continue regular monitoring, balanced fertilizer and proper irrigation.",
    ],
    "virus": [
        "Remove and destroy infected plants to reduce spread.",
        "Control whitefly/aphid vectors and avoid touching healthy plants after infected ones.",
        "Use clean seedlings and resistant varieties where available.",
    ],
}

PREVENTION = {
    "leaf_spot": [
        "Use clean seed/seedlings and rotate crops.",
        "Maintain plant spacing and remove crop debris after harvest.",
    ],
    "blight": [
        "Avoid wet foliage for long periods.",
        "Use resistant varieties and clean field sanitation.",
    ],
    "healthy": [
        "Inspect leaves weekly for early spots, curling or yellowing.",
        "Maintain soil health with organic matter and soil testing.",
    ],
    "virus": [
        "Use insect nets/traps where practical and control vector insects early.",
        "Do not save seed from infected plants.",
    ],
}
