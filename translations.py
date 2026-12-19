
TRANSLATIONS = {
    "en": {
        "healthy": "Healthy Crop",
        "disease": "Crop Disease Detected",
        "unknown": "Unable to identify disease",
        "consult": "Please consult an agriculture expert.",
        "prevention": "Prevention",
        "treatment": "Treatment",
        "symptoms": "Symptoms",
        "causes": "Causes",
        "confidence": "AI Confidence"
    },

    "ta": {
        "healthy": "பயிர் ஆரோக்கியமாக உள்ளது",
        "disease": "பயிரில் நோய் கண்டறியப்பட்டுள்ளது",
        "unknown": "நோயை அடையாளம் காண முடியவில்லை",
        "consult": "வேளாண்மை நிபுணரை அணுகவும்.",
        "prevention": "தடுப்பு முறைகள்",
        "treatment": "சிகிச்சை முறைகள்",
        "symptoms": "அறிகுறிகள்",
        "causes": "காரணங்கள்",
        "confidence": "AI நம்பகத்தன்மை"
    }
}


def get_translation(language="en"):
    language = language.lower()

    if language not in TRANSLATIONS:
        language = "en"

    return TRANSLATIONS[language]
  
