import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from modules.transformers import AreaImputer, GroupImputer, LogicalFixer, QuantileClipper

RANDOM_STATE = 42
COLS_TO_IMPUTE_UNKNOWN = ["renovation", "furniture", "parking", "district"]


def build_cleaning_pipeline():
    cleaning_pipe = Pipeline([
        ("fix_errors", LogicalFixer()),
        ("areas", AreaImputer()),
        ("year_built", GroupImputer("year_built", group="house_type", strategy="median", add_indicator=True)),
        ("max_tenants", GroupImputer("max_tenants", group="rooms", strategy="mode")),
        ("ceiling_height", GroupImputer("ceiling_height", group='house_type', strategy='median')),
        ("metro_distance", GroupImputer("metro_distance_m")),
        ("description_length", GroupImputer("description_length")),
        ("response_time", GroupImputer("response_time_hours")), 
        ("clip", QuantileClipper(["total_area"], upper_q=0.999)),
    ])
    return cleaning_pipe