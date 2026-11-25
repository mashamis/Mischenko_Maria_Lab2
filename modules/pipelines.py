import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from modules.transformers import AreaImputer, GroupImputer, LogicalFixer, QuantileClipper, LogTransformer

RANDOM_STATE = 42
CAT_TO_IMPUTE_UNKNOWN = ["renovation", "furniture", "parking", "district"]
NUM_PLAIN = ["rooms", "kitchen_area", "ceiling_height", "floor", "floors_total", "year_built", "metro_distance_m", "distance_to_center_km", "max_tenants"]
NUM_TO_LOG = ["response_time_hours", "description_length", "total_area", "living_area"]
CAT_PLAIN = ["house_type", "seller_type", "elevator", "appliances", "pets_allowed", "balcony"]


def build_cleaning_pipeline() -> Pipeline:
    cleaning_pipe = Pipeline([
        ("fix_errors", LogicalFixer()),
        ("areas", AreaImputer()),
        ("year_built", GroupImputer("year_built", group="house_type", strategy="median")),
        ("max_tenants", GroupImputer("max_tenants", group="rooms", strategy="mode")),
        ("ceiling_height", GroupImputer("ceiling_height", group='house_type', strategy='median')),
        ("metro_distance", GroupImputer("metro_distance_m")),
        ("description_length", GroupImputer("description_length")),
        ("response_time", GroupImputer("response_time_hours")), 
        ("clip", QuantileClipper(["total_area"], upper_q=0.999)),
    ])
    return cleaning_pipe

def build_encoders() -> ColumnTransformer:
    cat_impute = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return ColumnTransformer([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), NUM_TO_LOG),
        ("cat_impute", cat_impute, CAT_TO_IMPUTE_UNKNOWN),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_PLAIN),
    ], 
    remainder="passthrough",
    verbose_feature_names_out=False)

# отдельно для проверки корреляции и VIF
def build_analysis_pipeline() -> Pipeline:
    """Очистка + log1p. Данные для корреляций, VIF и решения про PCA."""
    return Pipeline([
        ("clean", build_cleaning_pipeline()),
        ("log", LogTransformer(NUM_TO_LOG)),
    ])

# финальный пайплайн препроцессинга
def preprocessor_pipe() -> Pipeline:
    return Pipeline([
        ("clean", build_cleaning_pipeline()),
        # тут доп признаки, если будем создавать
        ("encode", build_encoders())
        # тут мб pca если надо будет
    ])