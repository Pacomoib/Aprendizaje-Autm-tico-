import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
import joblib


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================
TRAIN_PATH = "train.csv"        # Archivo de entrenamiento: incluye la columna objetivo 'result'
TEST_PATH  = "test.csv"         # Archivo de pruebas: NO incluye 'result' (solo features)
TARGET = "result"               # Nombre de la etiqueta (lo que queremos predecir)

TOP_N_CITY = 15                 # Para city: solo dejaremos las 15 ciudades más comunes. Las demás = "Other"
RANDOM_STATE = 42               # Semilla para que el entrenamiento sea reproducible

MODEL_OUT = "best_model.joblib" # Guardaremos aquí el modelo entrenado
OUT_CSV = "result.csv"          # Archivo final solicitado: SOLO 'id' y 'result' (0/1)


# ============================================================
# 1) CARGAR DATOS
# ============================================================
train_raw = pd.read_csv(TRAIN_PATH)   # DataFrame con features + target
test_raw = pd.read_csv(TEST_PATH)     # DataFrame con features sin target

# --- Validaciones básicas ---
# Train debe traer la etiqueta (porque la necesitamos para entrenar)
if TARGET not in train_raw.columns:
    raise ValueError("train.csv debe contener la columna 'result' para entrenar el modelo.")

# Test debe traer 'id' para poder devolver predicciones asociadas a un usuario
if "id" not in test_raw.columns:
    raise ValueError("test.csv debe contener columna 'id' para guardar predicciones por usuario.")

# Guardamos ids del test ANTES de modificar nada.
# Esto es porque más adelante eliminamos 'id' del conjunto de features (no debe entrar al modelo).
test_ids = test_raw["id"].copy()


# ============================================================
# 2) METADATOS DEL ENTRENAMIENTO (para que train y test se transformen IGUAL)
# ============================================================
# En ML es crucial que el preprocesamiento sea idéntico en train y test.
# Por eso, cualquier decisión "global" se toma a partir de train y se reutiliza en test.

# 2.1) Elegimos una fecha de referencia para la "recencia" usando last_seen
#     last_seen suele ser un string tipo "2020-01-01 13:38:39"
train_last_seen_dt = pd.to_datetime(train_raw["last_seen"], errors="coerce")

# ref_date será la fecha más reciente en train, para calcular "días desde última actividad"
ref_date = train_last_seen_dt.max()

# Si ref_date queda inválida (NaT), significa que el parseo falló para todo
if pd.isna(ref_date):
    raise ValueError("No se pudo convertir 'last_seen' en train.csv. Revisa el formato de la columna.")

# 2.2) Top ciudades (para reducir categorías)
#     city puede tener MUCHOS valores distintos (alta cardinalidad).
#     Eso crea demasiadas columnas al hacer one-hot encoding.
#     Solución común: quedarse con Top N y agrupar el resto como "Other".
train_city = train_raw["city"].fillna("<<MISSING>>").astype(str)
top_cities = train_city.value_counts().head(TOP_N_CITY).index

# 2.3) Lista de columnas con muchos faltantes (>2%) para crear FLAGS de missing consistentes
#     ¿Por qué crear flags?
#     - Porque "que falte un dato" puede ser señal de comportamiento.
#     - Y porque luego imputamos (rellenamos) NaN, el flag preserva la info de que estaba vacío.
missing_flag_cols = []
for col in train_raw.columns:
    if col == TARGET:
        continue
    if train_raw[col].isna().mean() > 0.02:
        missing_flag_cols.append(col)


# ============================================================
# 3) FUNCIÓN PARA CONVERTIR DATOS CRUDOS A NUMÉRICOS (Paso 3)
# ============================================================
def make_features(raw_df: pd.DataFrame,
                  ref_date: pd.Timestamp,
                  top_cities: pd.Index,
                  missing_flag_cols: list) -> pd.DataFrame:
    """
    Convierte un DataFrame crudo en una matriz numérica lista para ML.

    Incluye:
    - Limpieza (parsear fechas, corregir "False", etc.)
    - Feature engineering (edad, recencia, etc.)
    - Flags (indicar NaNs)
    - One-hot encoding (texto -> columnas numéricas)
    """

    # Copia para no modificar el DF original
    df = raw_df.copy()

    # ------------------------------------------------------------
    # A) last_seen -> datetime
    # ------------------------------------------------------------
    # Convertimos last_seen a datetime para poder calcular recencia y extraer año/mes/día/hora
    df["last_seen_dt"] = pd.to_datetime(df.get("last_seen"), errors="coerce")

    # ------------------------------------------------------------
    # B) bdate (nacimiento) -> features: flag año, día, mes, edad
    # ------------------------------------------------------------
    # bdate viene en 2 formatos:
    # - "dd.mm.yyyy" (con año)
    # - "dd.mm" (sin año)
    #
    # Si NO hay año, NO podemos calcular edad, pero sí guardar día y mes.
    if "bdate" in df.columns:
        bd = df["bdate"].astype("string")
    else:
        bd = pd.Series([pd.NA] * len(df), dtype="string")

    # has_year = True si tiene 2 puntos => 3 partes => día, mes, año
    has_year = (bd.str.count(r"\.") == 2).fillna(False)

    # Flag: 1 si tiene año, 0 si no.
    # Este flag puede ser predictor: usuarios con fecha completa podrían tener perfiles más completos.
    df["bdate_has_year"] = has_year.astype(int)

    # Separamos en partes por el punto
    parts = bd.str.split(".", expand=True)

    # Día y mes como numéricos (si no se puede, se vuelve NaN)
    df["bday_day"] = pd.to_numeric(parts[0], errors="coerce") if parts.shape[1] > 0 else np.nan
    df["bday_month"] = pd.to_numeric(parts[1], errors="coerce") if parts.shape[1] > 1 else np.nan

    # Edad: solo si hay año
    df["age"] = np.nan
    if "bdate" in df.columns:
        # Parseamos solo filas con año
        bd_full = pd.to_datetime(df.loc[has_year, "bdate"], dayfirst=True, errors="coerce")
        # Edad aproximada en años: (fecha referencia - nacimiento)
        df.loc[has_year, "age"] = (ref_date - bd_full).dt.days / 365.25

    # ------------------------------------------------------------
    # C) career_start / career_end: limpiar "False" y convertir a numérico
    # ------------------------------------------------------------
    # En algunos datasets aparece "False" como texto en lugar de un año real.
    # Eso debe transformarse a NaN (faltante), y luego a número.
    for c in ["career_start", "career_end"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c].replace("False", np.nan), errors="coerce")

    # Feature nueva: career_len (duración)
    if "career_start" in df.columns and "career_end" in df.columns:
        df["career_len"] = df["career_end"] - df["career_start"]
        # Si es negativa, es inconsistente (ej. fin antes que inicio) -> NaN
        df.loc[df["career_len"] < 0, "career_len"] = np.nan

    # ------------------------------------------------------------
    # D) last_seen -> features numéricas útiles
    # ------------------------------------------------------------
    # Recencia: cuánto tiempo pasó desde el último acceso del usuario.
    # Si recencia es pequeña, significa que el usuario estuvo activo recientemente (puede correlacionar con compra).
    df["last_seen_days_ago"] = (ref_date - df["last_seen_dt"]).dt.total_seconds() / (3600 * 24)

    # Componentes del tiempo: ayudan a capturar patrones
    df["last_seen_year"] = df["last_seen_dt"].dt.year
    df["last_seen_month"] = df["last_seen_dt"].dt.month
    df["last_seen_dow"] = df["last_seen_dt"].dt.dayofweek
    df["last_seen_hour"] = df["last_seen_dt"].dt.hour

    # ------------------------------------------------------------
    # E) langs -> features simples
    # ------------------------------------------------------------
    # langs suele ser un texto con lista de idiomas.
    # En vez de hacer one-hot para cada idioma (muchas columnas),
    # creamos features simples:
    # - número de idiomas
    # - si aparece "English"
    if "langs" in df.columns:
        langs = df["langs"].fillna("").astype(str)
        split_list = langs.str.replace(";", ",", regex=False).str.split(",")

        df["n_langs"] = split_list.apply(
            lambda x: len([t for t in x if str(t).strip()]) if isinstance(x, list) else 0
        )

        df["has_english"] = langs.str.contains("English", case=False, na=False).astype(int)

    # ------------------------------------------------------------
    # F) FLAGS DE MISSING (explicación completa)
    # ------------------------------------------------------------
    # ¿Qué es un flag de missing?
    # - Es una columna nueva que vale:
    #     1 si el dato ORIGINAL estaba vacío (NaN)
    #     0 si el dato ORIGINAL existía
    #
    # ¿Por qué sirve?
    # - El hecho de que un usuario NO llene un campo puede ser señal:
    #   Ej: no tener 'occupation' -> perfil incompleto -> menor probabilidad de compra
    #
    # ¿Por qué lo hacemos ANTES de imputar?
    # - Porque luego SimpleImputer rellena NaN con mediana.
    # - El modelo perdería la información de que originalmente faltaba.
    # - El flag conserva esa señal.
    for c in missing_flag_cols:
        if c in df.columns:
            df[f"{c}__is_missing"] = df[c].isna().astype(int)

    # ------------------------------------------------------------
    # G) city -> reducir cardinalidad: city_top
    # ------------------------------------------------------------
    if "city" in df.columns:
        city = df["city"].fillna("<<MISSING>>").astype(str)
        df["city_top"] = np.where(city.isin(top_cities), city, "Other")

    # ------------------------------------------------------------
    # H) occupation_name: alta cardinalidad
    # ------------------------------------------------------------
    # occupation_name puede tener miles de nombres diferentes.
    # One-hot aquí explotaría el número de columnas.
    # Mejor: la removemos pero dejamos un flag si faltaba.
    if "occupation_name" in df.columns:
        df["occupation_name__is_missing"] = df["occupation_name"].isna().astype(int)

    # ------------------------------------------------------------
    # I) relation: tratar como categoría
    # ------------------------------------------------------------
    # relation puede venir numérica (0..x) pero conceptualmente representa estados diferentes.
    # Convertir a string fuerza a que se trate como categórica al hacer one-hot.
    if "relation" in df.columns:
        df["relation_cat"] = df["relation"].fillna(-1).astype(int).astype(str)

    # ------------------------------------------------------------
    # J) columnas que eliminamos antes del modelo
    # ------------------------------------------------------------
    # - id: identificador (no debe usarse como predictor)
    # - bdate, last_seen: ya las transformamos en variables numéricas útiles
    # - last_seen_dt: auxiliar datetime
    # - langs: ya creamos features simples
    # - occupation_name: alta cardinalidad
    # - relation: ya la convertimos a relation_cat
    drop_cols = [c for c in ["id", "bdate", "last_seen", "last_seen_dt", "langs", "occupation_name", "relation"]
                 if c in df.columns]

    X = df.drop(columns=drop_cols, errors="ignore")

    # ------------------------------------------------------------
    # K) ONE-HOT ENCODING
    # ------------------------------------------------------------
    # Cualquier columna de tipo string/object se convierte a columnas binarias 0/1.
    # Ej: education_form = "Full-time" -> education_form_Full-time = 1
    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    X_enc = pd.get_dummies(X, columns=cat_cols, dummy_na=False)

    return X_enc


# ============================================================
# 4) CONSTRUIR MATRICES DE ENTRENAMIENTO Y PRUEBA
# ============================================================
# y_train es la etiqueta real (0/1)
y_train = train_raw[TARGET].astype(int)

# Convertimos TRAIN (sin el target)
X_train_enc = make_features(
    raw_df=train_raw.drop(columns=[TARGET]),
    ref_date=ref_date,
    top_cities=top_cities,
    missing_flag_cols=missing_flag_cols
)

# Convertimos TEST
X_test_enc = make_features(
    raw_df=test_raw,
    ref_date=ref_date,
    top_cities=top_cities,
    missing_flag_cols=missing_flag_cols
)

# ------------------------------------------------------------
# IMPORTANTE: Alinear columnas del test con train
# ------------------------------------------------------------
# Con one-hot, train puede tener columnas que test no (categorías que no aparecen en test)
# y test puede tener categorías que no aparecieron en train.
# Para que el modelo funcione:
# - Las columnas deben ser EXACTAMENTE las mismas, en el mismo orden.
X_test_aligned = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)


# ============================================================
# 5) ENTRENAR EL MODELO
# ============================================================
# Pipeline:
# - SimpleImputer: rellena NaNs con mediana (para que el modelo no falle con NaN)
# - RandomForest: aprende reglas no lineales y maneja bien muchas features
model = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("rf", RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

# Entrenamos con TODO train
model.fit(X_train_enc, y_train)

# Guardamos modelo (opcional)
joblib.dump(model, MODEL_OUT)


# ============================================================
# 6) PREDECIR EN TEST Y GENERAR SALIDA EN 0/1
# ============================================================
# predict() devuelve directamente clases (0/1)
y_pred = model.predict(X_test_aligned).astype(int)

# ============================================================
# 7) CREAR CSV FINAL (id + result)
# ============================================================
result_df = pd.DataFrame({
    "id": test_ids.values,
    "result": y_pred
})

result_df.to_csv(OUT_CSV, index=False)

print("✅ Listo.")
print("Modelo guardado en:", MODEL_OUT)
print("Archivo final guardado en:", OUT_CSV)
print(result_df.head(10))