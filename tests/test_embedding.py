import numpy as np
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"
_model=SentenceTransformer(EMBEDDING_MODEL)

def embed(texte):
    "Transformer un texte en vecteur normalisé (longueur 1)"
    return _model.encode(texte, normalize_embeddings=True)

if __name__=="__main__":
    phrases= {
        "A": "ICMP sends error messages",
        "B": "ICMP is used to report network errors",
        "C": "Nadia cooks in Rabat",
    }

    v ={nom: embed(texte) for nom,texte in phrases.items()}
    print (v)

    print("Taille d'un vecteur :", v["A"].shape)
    print("Longueur du vecteur :", round(float(np.linalg.norm(v["A"])), 3))

    print("A vs B (même sens)    :", round(float(np.dot(v["A"], v["B"])), 3))
    print("A vs C (sans rapport) :", round(float(np.dot(v["A"], v["C"])), 3))
 