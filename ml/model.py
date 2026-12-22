"""The model: gradient-boosted trees on timetable + weather features."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from ml.features import CATEGORICAL, NUMERIC


def build_model(random_state: int = 0, categorical=CATEGORICAL, numeric=NUMERIC) -> Pipeline:
    encode = ColumnTransformer(
        [
            (
                "cat",
                # Unknown stations/train types at prediction time become "missing"
                # instead of crashing. Rare categories are grouped together.
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                               encoded_missing_value=np.nan, max_categories=250),
                list(categorical),
            ),
            ("num", "passthrough", list(numeric)),
        ]
    )
    clf = HistGradientBoostingClassifier(
        categorical_features=list(range(len(categorical))),  # first columns after encoding
        learning_rate=0.1,
        max_iter=400,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=random_state,
    )
    return Pipeline([("encode", encode), ("clf", clf)])
