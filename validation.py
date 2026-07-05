feature_ranges = {  
    'cancer': {
        'Clump Thickness': [1, 10],
        'Uniformity of Cell Size': [1, 10],
        'Uniformity of Cell Shape': [1, 10],
        'Marginal Adhesion': [1, 10],
        'Single Epithelial Cell Size': [1, 10],
        'Bare Nuclei': [1, 10],
        'Bland Chromatin': [1, 10],
        'Normal Nucleoli': [1, 10],
        'Mitoses': [1, 10]
    },
    'diabetes': {
        'Age': [18, 120],
        'Gender': [0, 1],
        'BMI': [10, 60],
        'Chol': [100, 500],
        'TG': [30, 400],
        'HDL': [20, 100],
        'LDL': [50, 300],
        'Cr': [0.5, 2.5],
        'BUN': [5, 30]
    }
}

def validate_features(features, disease):
    """
    Validate feature values based on defined ranges.
    """
    if disease not in feature_ranges:
        return False, f"Disease {disease} is not supported."

    for feature, value in features.items():
        if feature not in feature_ranges[disease]:
            return False, f"{feature} is not a valid feature for {disease}."
        min_val, max_val = feature_ranges[disease][feature]
        # Ensure values are within the defined range
        if not (min_val <= value <= max_val):
            return False, f"{feature} must be between {min_val} and {max_val}."
    return True, ""
