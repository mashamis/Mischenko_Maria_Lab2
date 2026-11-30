import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# LogicalFixer - исправление логических ошибок в данных
class LogicalFixer(BaseEstimator, TransformerMixin):
    def __init__(self, total_area_max=200, metro_max=10000):
        self.total_area_max = total_area_max
        self.metro_max = metro_max

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_

    def transform(self, X):
        X = X.copy()
        total, living = X["total_area"], X["living_area"]
        # сдвиг запятой в total_area
        big = total > self.total_area_max
        X.loc[big, "total_area"] = total[big] / 10

        # living_area > total_area
        X.loc[X["living_area"] > X["total_area"], "living_area"] = np.nan

        # floors_total < floor
        X["floors_total"] = np.fmax(X["floors_total"], X["floor"])

        # нереальное расстояние до метро
        X.loc[X["metro_distance_m"] > self.metro_max, "metro_distance_m"] = np.nan

        return X
    

# GroupImputer - заполнение пропусков по группе 
class GroupImputer(BaseEstimator, TransformerMixin):
    def __init__(self, column, group=None, strategy="median", add_indicator=False):
        self.column = column
        self.group = group
        self.strategy = strategy
        self.add_indicator = add_indicator

    def _agg(self, s):
        s = s.dropna()
        if s.empty:
            return np.nan
        return s.median() if self.strategy == "median" else s.mode().iloc[0]
    
    def fit(self, X, y=None):
        if self.strategy not in ['median', 'mode']:
            raise ValueError("Incorrect strategy type")
        
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.global_value_ = self._agg(X[self.column])

        if self.group is None:
            self.group_value_ = pd.Series(dtype=float)
        else:
            groups = X[self.group].astype(object) 
            self.group_value_ = X[self.column].groupby(groups).agg(self._agg)
  
        return self

    def get_feature_names_out(self, input_features=None):
        extra = [f"{self.column}_missing"] if self.add_indicator else []
        return np.asarray(list(self.feature_names_in_) + extra, dtype=object)

    def transform(self, X):
        X = X.copy()
        if self.add_indicator:
            X[f"{self.column}_missing"] = X[self.column].isna().astype(int)
        if self.group is None:
            fill = self.global_value_
        else:
            mapped = X[self.group].astype(object).map(self.group_value_)
            fill = pd.to_numeric(mapped, errors="coerce").fillna(self.global_value_)
        X[self.column] = X[self.column].fillna(fill)

        return X
        

# AreaImputer - заполняет kitchen_area и living_area
class AreaImputer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        rooms, total, living = X["rooms"], X["total_area"], X["living_area"]
        ratio = living / total
        ok = living.notna() & (total > 0) & (ratio > 0) & (ratio <= 1)
        self.ratio_studio_ = float(ratio[ok & (rooms == 0)].median())
        self.ratio_other_ = float(ratio[ok & (rooms > 0)].median())
        kitchen_ok = X["kitchen_area"].notna() & (rooms > 0)
        self.kitchen_fallback_ = float(X.loc[kitchen_ok, "kitchen_area"].median())

        return self

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_

    def transform(self, X):
        X = X.copy()
        studio = X["rooms"] == 0
        k = X["kitchen_area"]
        X["kitchen_area"] = k.mask(k.isna() & studio, 0.0).fillna(self.kitchen_fallback_)
        ratio = np.where(studio, self.ratio_studio_, self.ratio_other_)
        X["living_area"] = X["living_area"].fillna(X["total_area"] * ratio)

        return X

# QuantileClipper - клиппинг по квантилю
class QuantileClipper(BaseEstimator, TransformerMixin):
    """Обрезает значения по перцентилям, посчитанным на train.

    lower_q / upper_q: None = эту границу не применять.
    """
    def __init__(self, columns, lower_q=None, upper_q=0.999):
        self.columns = columns
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.bounds_ = {}
        for col in self.columns:
            lo = X[col].quantile(self.lower_q) if self.lower_q is not None else None
            hi = X[col].quantile(self.upper_q) if self.upper_q is not None else None
            self.bounds_[col] = (lo, hi)
        return self

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_

    def transform(self, X):
        X = X.copy()
        for col, (lo, hi) in self.bounds_.items():
            X[col] = X[col].clip(lower=lo, upper=hi)
        return X


class LogTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_

    def transform(self, X):
        X = X.copy()
        X[self.columns] = np.log1p(X[self.columns])
        return X


class FeatureBuilder(BaseEstimator, TransformerMixin):
    ALL_ADDED = (
        "is_first_floor",
        #"living_ratio",
        "kitchen_ratio",
        "area_x_center",
        "area_x_oktyabrsky",
        "area_x_designer_reno",
        "area_x_euro_reno",
        "center_x_designer_reno",
    )
    
    def __init__(self, features=None):
        self.features = features

    def _names(self):
        return list(self.ALL_ADDED) if self.features is None else list(self.features)

    def fit(self, X, y=None):
        unknown = set(self._names()) - set(self.ALL_ADDED)
        if unknown:
            raise ValueError(f"Неизвестные признаки: {sorted(unknown)}")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        return self

    def get_feature_names_out(self, input_features=None):
        return np.asarray(list(self.feature_names_in_) + self._names(), dtype=object)

    def transform(self, X):
        X = X.copy()
        calc = {
            # "house_age": lambda: ( X["publication_date"].dt.year - X["year_built"]).clip(lower=0), - не помогает в модели
            "is_first_floor": lambda: (X["floor"] == 1).astype(int),
            # "living_ratio": lambda: X["living_area"] / X["total_area"], - не помогает в модели
            "kitchen_ratio": lambda: X["kitchen_area"] / X["total_area"],
            "area_x_center": lambda: (X["district"] == "Центральный").astype(float) * np.log1p(X["total_area"]),
            "area_x_oktyabrsky": lambda: (X["district"] == "Октябрьский").astype(float) * np.log1p(X["total_area"]),
            "area_x_designer_reno": lambda: (X["renovation"] == "дизайнерский").astype(float) * np.log1p(X["total_area"]),
            "area_x_euro_reno": lambda: (X["renovation"] == "евроремонт").astype(float) * np.log1p(X["total_area"]),
            "center_x_designer_reno": lambda: (X["renovation"] == "дизайнерский").astype(float) * (X["district"] == "Центральный"),
        }
        for name in self._names():
            X[name] = calc[name]()
        return X
