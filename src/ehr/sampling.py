from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE, BorderlineSMOTE, ADASYN
from imblearn.under_sampling import (
    RandomUnderSampler, TomekLinks, EditedNearestNeighbours,
    RepeatedEditedNearestNeighbours, OneSidedSelection,
    NeighbourhoodCleaningRule, ClusterCentroids
)
from imblearn.combine import SMOTETomek, SMOTEENN


def get_strategies():
    return {
        "None": None,
        # Undersampling
        "RUS": RandomUnderSampler(random_state=42),
        "TomekLinks": TomekLinks(),
        "ENN": EditedNearestNeighbours(),
        "RENN": RepeatedEditedNearestNeighbours(),
        "OSS": OneSidedSelection(random_state=42),
        "NCL": NeighbourhoodCleaningRule(),
        "ClusterCentroids": ClusterCentroids(random_state=42),
        # Oversampling
        "ROS": RandomOverSampler(random_state=42),
        "SMOTE": SMOTE(random_state=42),
        "BorderlineSMOTE": BorderlineSMOTE(random_state=42),
        "ADASYN": ADASYN(random_state=42),
        # Hybrids
        "SMOTE+Tomek": SMOTETomek(random_state=42),
        "SMOTE+ENN": SMOTEENN(random_state=42),
        "ADASYN+RUS": ImbPipeline(steps=[
            ("over", ADASYN(random_state=42)),
            ("under", RandomUnderSampler(random_state=42)),
        ]),
    }