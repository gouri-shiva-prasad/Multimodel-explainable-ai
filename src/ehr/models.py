from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier, RUSBoostClassifier


def get_models():
    return {
        "LR": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "SVC": SVC(probability=True, class_weight="balanced"),
        "RF": RandomForestClassifier(class_weight="balanced", random_state=42),
        "BRF": BalancedRandomForestClassifier(random_state=42),
        "EasyEnsemble": EasyEnsembleClassifier(random_state=42),
        "RUSBoost": RUSBoostClassifier(random_state=42),
    }