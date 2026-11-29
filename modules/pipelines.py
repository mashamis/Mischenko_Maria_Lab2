import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer, StandardScaler, TargetEncoder
from modules.transformers import AreaImputer, GroupImputer, LogicalFixer, QuantileClipper, LogTransformer, FeatureBuilder

RANDOM_STATE = 42
CAT_TO_IMPUTE_UNKNOWN = ["renovation", "furniture", "parking", "district"]
NUM_PLAIN = ["rooms", "kitchen_area", "ceiling_height", "floor", "floors_total", "year_built", "metro_distance_m", "distance_to_center_km", "max_tenants", "living_ratio", "kitchen_ratio", "house_age"]
NUM_TO_LOG = ["response_time_hours", "description_length", "total_area", "living_area"]
CAT_PLAIN = ["house_type", "seller_type", "balcony"]
BOOL_COLS = ["elevator", "appliances", "pets_allowed"]
FEATURES = FeatureBuilder.ALL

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

def build_encoders(scale: bool=True) -> ColumnTransformer:
    def scaler():
        return StandardScaler() if scale else "passthrough"
    
    cat_impute = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    num_log = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", scaler())
    ])

    tar_enc = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("scale", scaler())
    ])

    return ColumnTransformer([
        ("num", scaler(), NUM_PLAIN),
        ("num_log", num_log, NUM_TO_LOG),
        ("cat_impute", cat_impute, CAT_TO_IMPUTE_UNKNOWN),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_PLAIN),
        # ("tar_enc", tar_enc, TARGET_ENC),
        ('binary', "passthrough", BOOL_COLS),
    ], 
    remainder="drop",
    verbose_feature_names_out=False)

# отдельно для проверки корреляции и VIF
def build_analysis_pipeline() -> Pipeline:
    return Pipeline([
        ("clean", build_cleaning_pipeline()),
        ("log", LogTransformer(NUM_TO_LOG)),
    ])

# финальный пайплайн препроцессинга
def preprocessor_pipe(scale: bool=True, features=FEATURES) -> Pipeline:
    return Pipeline([
        ("clean", build_cleaning_pipeline()),
        ("fe", FeatureBuilder(features)),
        ("encode", build_encoders(scale))
    ]).set_output(transform="pandas")