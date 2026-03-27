import json
import math
import logging
import boto3

logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Replace if your deployed SageMaker endpoint name is different.
ENDPOINT_NAME = "credit-pca-kmeans"

runtime = boto3.client("runtime.sagemaker")

CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Allow-Methods": "POST, OPTIONS",
}

# ============================================================
# MODEL / PREPROCESSING CONSTANTS
# These match the compact mixed-encoding German Credit notebook.
# ============================================================

FEATURE_NAMES = [
    "Age",
    "Job",
    "Saving accounts",
    "Checking account",
    "Credit amount",
    "Duration",
    "Credit_per_Month",
    "Credit_x_Duration",
    "Sex_FreqEnc",
    "Housing_TargetEnc",
    "Purpose_TargetEnc",
]

LOG_TRANSFORM_COLUMNS = [
    "Age",
    "Credit amount",
    "Duration",
    "Credit_per_Month",
    "Credit_x_Duration",
]

# Median defaults from df_features after the notebook preprocessing/log transforms.
DEFAULT_PROCESSED_VALUES = {
    "Age": 3.5263605246161616,
    "Job": 2.0,
    "Saving accounts": 1.0,
    "Checking account": 1.0,
    "Credit amount": 7.749537935467396,
    "Duration": 2.9444389791664403,
    "Credit_per_Month": 4.8777378154035835,
    "Credit_x_Duration": 10.59984698769615,
    "Sex_FreqEnc": 0.69,
    "Housing_TargetEnc": 52.19965539786471,
    "Purpose_TargetEnc": 53.62607927110999,
}

SAVINGS_SCORE_MAP = {
    "unknown": 0.0,
    "little": 1.0,
    "moderate": 2.0,
    "rich": 3.0,
    "quite rich": 4.0,
}

CHECKING_SCORE_MAP = {
    "unknown": 0.0,
    "little": 1.0,
    "moderate": 2.0,
    "rich": 3.0,
}

SEX_FREQ_MAP = {
    "male": 0.69,
    "female": 0.31,
}
SEX_DEFAULT = 0.5

HOUSING_TARGET_MAP = {
    "free": 60.6025395817095,
    "own": 52.19965539786471,
    "rent": 52.607112921958525,
}
HOUSING_DEFAULT = 53.2259533688916

PURPOSE_TARGET_MAP = {
    "business": 59.664932282564905,
    "car": 54.87745911356845,
    "domestic appliances": 45.78197808822657,
    "education": 49.43991462607487,
    "furniture/equipment": 53.62607927110999,
    "radio/tv": 49.66545814639342,
    "repairs": 50.36070341540395,
    "vacation/others": 62.847861403774004,
}
PURPOSE_DEFAULT = 53.2259533688916

SCALER_MEAN = [
    3.5545692871677885,
    1.904,
    1.205,
    1.001,
    7.789243689091274,
    2.940941571341183,
    4.9204140339904034,
    10.665755418560822,
    0.5721999999999998,
    53.180101786532745,
    53.22229929372374,
]

SCALER_SCALE = [
    0.2912718068211109,
    0.6532870731921765,
    1.0014863953144846,
    0.9565558007769331,
    0.7756862398173345,
    0.5461036498392697,
    0.6106686761955405,
    1.2259353400484816,
    0.17574743241367707,
    2.5873068455424764,
    3.364763282065642,
]

PCA_COMPONENTS = [
    [0.6086499, 0.07664423, -0.04927782, -0.14431714, -0.0021625636, -0.39081606, 0.36921805, -0.18796436, 0.39715344, 0.3373518, 0.06696045],
    [-0.042575713, -0.24651414, 0.0858629, -0.0017375221, -0.54109675, -0.42286327, -0.28387895, -0.5424429, -0.1095082, -0.17038761, -0.20636861],
]

# ============================================================
# UTILITY HELPERS
# ============================================================

def _response(status_code, body_dict):
    return {
        "statusCode": status_code,
        "headers": CORS_HEADERS,
        "body": json.dumps(body_dict),
    }


def _parse_body(event):
    body = event.get("body", event)
    if isinstance(body, str):
        body = json.loads(body)
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")
    return body


def _normalize_text(value, default="unknown"):
    if value is None:
        return default
    text = str(value).strip().lower()
    return text if text else default


def _to_float(value, field_name):
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be numeric.")


def _log1p(value):
    if value < 0:
        raise ValueError(f"Cannot apply log1p to negative value: {value}")
    return math.log1p(value)


def _standardize(values, means, scales):
    return [(v - m) / s for v, m, s in zip(values, means, scales)]


def _pca_transform(standardized, components):
    out = []
    for component in components:
        out.append(sum(s * c for s, c in zip(standardized, component)))
    return out


def _extract_borrower_inputs(body):
    """
    Accepts either:
    - body['borrower'] or body['features'] as a named dict
    - body['ordered_inputs'][0] as [Age, Job, Credit amount, Duration, Sex, Housing, Saving accounts, Checking account, Purpose]
    """
    borrower = body.get("borrower") or body.get("features")
    if isinstance(borrower, dict):
        return {
            "Age": borrower.get("Age"),
            "Job": borrower.get("Job"),
            "Credit amount": borrower.get("Credit amount"),
            "Duration": borrower.get("Duration"),
            "Sex": borrower.get("Sex"),
            "Housing": borrower.get("Housing"),
            "Saving accounts": borrower.get("Saving accounts"),
            "Checking account": borrower.get("Checking account"),
            "Purpose": borrower.get("Purpose"),
        }

    ordered = body.get("ordered_inputs")
    if isinstance(ordered, list) and ordered and isinstance(ordered[0], list) and len(ordered[0]) >= 9:
        vals = ordered[0]
        return {
            "Age": vals[0],
            "Job": vals[1],
            "Credit amount": vals[2],
            "Duration": vals[3],
            "Sex": vals[4],
            "Housing": vals[5],
            "Saving accounts": vals[6],
            "Checking account": vals[7],
            "Purpose": vals[8],
        }

    raise ValueError(
        "No borrower profile found. Send either a 'borrower' object or 'ordered_inputs' with 9 values."
    )


def _validate_inputs(inputs):
    age = _to_float(inputs.get("Age"), "Age")
    job = _to_float(inputs.get("Job"), "Job")
    credit_amount = _to_float(inputs.get("Credit amount"), "Credit amount")
    duration = _to_float(inputs.get("Duration"), "Duration")

    checks = [
        (age, "Age", 18, 80),
        (job, "Job", 0, 3),
        (credit_amount, "Credit amount", 250, 20000),
        (duration, "Duration", 4, 72),
    ]
    for value, name, lo, hi in checks:
        if not (lo <= value <= hi):
            raise ValueError(f"{name} must be between {lo} and {hi}.")

    sex = _normalize_text(inputs.get("Sex"), default="unknown")
    housing = _normalize_text(inputs.get("Housing"), default="own")
    saving_accounts = _normalize_text(inputs.get("Saving accounts"), default="unknown")
    checking_account = _normalize_text(inputs.get("Checking account"), default="unknown")
    purpose = _normalize_text(inputs.get("Purpose"), default="unknown")

    return {
        "Age": age,
        "Job": job,
        "Credit amount": credit_amount,
        "Duration": duration,
        "Sex": sex,
        "Housing": housing,
        "Saving accounts": saving_accounts,
        "Checking account": checking_account,
        "Purpose": purpose,
    }


def _build_feature_vector(valid_inputs):
    """
    Rebuild the notebook's compact mixed-encoding feature vector:
    - start from processed medians/defaults
    - overwrite user-entered raw numeric fields
    - derive Credit_per_Month and Credit_x_Duration from raw inputs
    - ordinal/frequency/target encode categories
    - log1p only the raw numeric/log-transformed fields
    """
    row = dict(DEFAULT_PROCESSED_VALUES)

    age = valid_inputs["Age"]
    job = valid_inputs["Job"]
    credit_amount = valid_inputs["Credit amount"]
    duration = valid_inputs["Duration"]
    credit_per_month = credit_amount / duration
    credit_x_duration = credit_amount * duration

    row["Age"] = age
    row["Job"] = job
    row["Credit amount"] = credit_amount
    row["Duration"] = duration
    row["Credit_per_Month"] = credit_per_month
    row["Credit_x_Duration"] = credit_x_duration

    row["Saving accounts"] = SAVINGS_SCORE_MAP.get(valid_inputs["Saving accounts"], SAVINGS_SCORE_MAP["unknown"])
    row["Checking account"] = CHECKING_SCORE_MAP.get(valid_inputs["Checking account"], CHECKING_SCORE_MAP["unknown"])
    row["Sex_FreqEnc"] = SEX_FREQ_MAP.get(valid_inputs["Sex"], SEX_DEFAULT)
    row["Housing_TargetEnc"] = HOUSING_TARGET_MAP.get(valid_inputs["Housing"], HOUSING_DEFAULT)
    row["Purpose_TargetEnc"] = PURPOSE_TARGET_MAP.get(valid_inputs["Purpose"], PURPOSE_DEFAULT)

    for col in LOG_TRANSFORM_COLUMNS:
        row[col] = _log1p(row[col])

    feature_vector = [float(row[name]) for name in FEATURE_NAMES]
    return row, feature_vector


def _invoke_kmeans_endpoint(pca_values):
    csv_payload = ",".join(str(v) for v in pca_values)
    logger.info("Invoking endpoint %s with PCA payload %s", ENDPOINT_NAME, csv_payload)

    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        Body=csv_payload.encode("utf-8"),
        ContentType="text/csv",
    )
    response_body = response["Body"].read().decode("utf-8")
    logger.info("Raw SageMaker response: %s", response_body)

    parsed = json.loads(response_body)
    if isinstance(parsed, dict) and "predictions" in parsed and parsed["predictions"]:
        pred = parsed["predictions"][0]
        if isinstance(pred, dict):
            return pred
    if isinstance(parsed, list) and parsed:
        pred = parsed[0]
        if isinstance(pred, dict):
            return pred

    raise ValueError(f"Unexpected SageMaker response format: {response_body}")


# ============================================================
# LAMBDA ENTRYPOINT
# ============================================================

def lambda_handler(event, context):
    if event.get("httpMethod") == "OPTIONS":
        return {"statusCode": 200, "headers": CORS_HEADERS, "body": ""}

    try:
        body = _parse_body(event)
        raw_inputs = _extract_borrower_inputs(body)
        valid_inputs = _validate_inputs(raw_inputs)
        processed_row, feature_vector = _build_feature_vector(valid_inputs)

        standardized = _standardize(feature_vector, SCALER_MEAN, SCALER_SCALE)
        pca_values = _pca_transform(standardized, PCA_COMPONENTS)
        prediction = _invoke_kmeans_endpoint(pca_values)

        result = {
            "closest_cluster": prediction.get("closest_cluster"),
            "distance_to_cluster": prediction.get("distance_to_cluster"),
            "pc1": pca_values[0],
            "pc2": pca_values[1],
            "submitted_borrower": valid_inputs,
            "processed_features": processed_row,
            # include original SageMaker structure too for compatibility/debugging
            "predictions": {"predictions": [prediction]},
        }
        return _response(200, result)

    except ValueError as exc:
        logger.warning("Validation error: %s", str(exc))
        return _response(400, {"error": str(exc)})
    except Exception as exc:
        logger.error("Error in bank PCA-KMeans Lambda", exc_info=True)
        return _response(500, {"error": str(exc)})
