import os
import xgboost as xgb
try:
    import shap
except ImportError:
    shap = None
import pandas as pd
import numpy as np

class RiskScorer:
    def __init__(self, model_path: str = None):
        if model_path is None:
            model_path = os.path.join(os.path.dirname(__file__), "xgboost_risk_model.json")
        
        self.model = xgb.XGBClassifier()
        self.explainer = None
        if os.path.exists(model_path):
            try:
                self.model.load_model(model_path)
                if shap is not None:
                    self.explainer = shap.TreeExplainer(self.model)
                else:
                    print("Warning: shap package not installed, SHAP explanations will be disabled.")
            except Exception as e:
                print(f"Warning: Failed to load model or init explainer: {e}")
        else:
            print(f"Warning: Model not found at {model_path}")
        
        self.feature_names = [
            "mean_ocr_confidence",
            "uncertain_tokens_count",
            "missing_mandatory_fields_count",
            "hs_code_invalid_flag",
            "missing_permit_flag",
            "weight_mismatch_flag",
            "quantity_mismatch_flag",
            "desc_similarity_score"
        ]
        
        self.feature_descriptions = {
            "mean_ocr_confidence": "Low overall OCR confidence",
            "uncertain_tokens_count": "High number of uncertain OCR tokens",
            "missing_mandatory_fields_count": "Missing mandatory document fields",
            "hs_code_invalid_flag": "Invalid or restricted HS Code detected",
            "missing_permit_flag": "Missing required import permit",
            "weight_mismatch_flag": "Weight mismatch across documents",
            "quantity_mismatch_flag": "Quantity mismatch across documents",
            "desc_similarity_score": "Significant discrepancy in item descriptions"
        }

    def predict_risk(self, features: dict):
        if not self.model:
            return {"high_risk_probability": 0.0, "top_warnings": ["Model not loaded."], "shap_top_features": []}
            
        df = pd.DataFrame([features])
        df = df[self.feature_names]
        
        # Predict probabilities
        try:
            probs = self.model.predict_proba(df)[0]
            high_risk_prob = probs[2]
        except Exception as e:
            print(f"Warning: Model prediction failed: {e}")
            high_risk_prob = 0.0
            
        if not self.explainer:
            return {
                "high_risk_probability": float(high_risk_prob),
                "top_warnings": [],
                "shap_top_features": []
            }
        
        # Get SHAP values
        try:
            shap_values = self.explainer.shap_values(df)
        except Exception as e:
            print(f"Warning: SHAP calculation failed: {e}")
            return {
                "high_risk_probability": float(high_risk_prob),
                "top_warnings": [],
                "shap_top_features": []
            }
        
        # Find top contributing features (positive shap pushes risk higher)
        contributions = []
        for i, feat_name in enumerate(self.feature_names):
            
            # If the feature contribution to the High Risk class is positive
            if high_risk_shap[i] > 0.05: # Small threshold to avoid noise
                contributions.append({
                    "feature": feat_name,
                    "contribution": high_risk_shap[i],
                    "warning_message": self.feature_descriptions.get(feat_name, feat_name)
                })
                
        # Sort by contribution descending
        contributions = sorted(contributions, key=lambda x: x["contribution"], reverse=True)
        top_warnings = [c["warning_message"] for c in contributions[:3]]
        shap_top_features = [
            {
                "feature": c["feature"],
                "value": round(float(c["contribution"]), 4),
                "label": c["warning_message"],
            }
            for c in contributions[:3]
        ]

        return {
            "high_risk_probability": float(high_risk_prob),
            "top_warnings": top_warnings,
            "shap_top_features": shap_top_features
        }
