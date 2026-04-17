import logging
from typing import Dict, Optional, Tuple
import json

logger = logging.getLogger(__name__)


def validate_drug_info(parsed_json: Optional[dict], drug_name: str) -> Tuple[bool, float, Dict[str, any]]:
    if parsed_json is None:
        return False, 0.0, {"error": "JSON解析失败"}

    required_fields = ["moa", "targets", "indications", "drug_class", "summary"]
    validation_details = {
        "missing_fields": [],
        "empty_fields": [],
        "suspicious_patterns": [],
        "field_scores": {}
    }


    for field in required_fields:
        if field not in parsed_json:
            validation_details["missing_fields"].append(field)
        elif not parsed_json[field] or parsed_json[field] in ["信息不足", "需进一步确认", "N/A", ""]:
            validation_details["empty_fields"].append(field)


    completeness_score = 1.0 - (len(validation_details["missing_fields"]) + len(validation_details["empty_fields"])) / len(required_fields)


    suspicious_keywords = ["不知道", "不确定", "无法确定", "信息不足"]
    for field, value in parsed_json.items():
        if isinstance(value, str):
            for keyword in suspicious_keywords:
                if keyword in value.lower():
                    validation_details["suspicious_patterns"].append(f"{field}: {keyword}")
                    break


    reasonableness_score = 1.0
    if "moa" in parsed_json:
        moa_len = len(str(parsed_json["moa"]))
        if moa_len < 20:
            reasonableness_score -= 0.2
        validation_details["field_scores"]["moa"] = min(1.0, moa_len / 100.0)

    if "targets" in parsed_json and isinstance(parsed_json["targets"], list):
        target_count = len(parsed_json["targets"])
        validation_details["field_scores"]["targets"] = min(1.0, target_count / 5.0)

    if "indications" in parsed_json and isinstance(parsed_json["indications"], list):
        indication_count = len(parsed_json["indications"])
        validation_details["field_scores"]["indications"] = min(1.0, indication_count / 3.0)


    confidence = (completeness_score * 0.5 + reasonableness_score * 0.5) * (1.0 - len(validation_details["suspicious_patterns"]) * 0.1)
    confidence = max(0.0, min(1.0, confidence))

    is_valid = (
        len(validation_details["missing_fields"]) == 0 and
        len(validation_details["empty_fields"]) <= 1 and
        confidence >= 0.5
    )

    validation_details["confidence"] = confidence
    validation_details["is_valid"] = is_valid

    return is_valid, confidence, validation_details


def cross_validate_with_pubchem(drug_name: str, parsed_json: Optional[dict]) -> Dict[str, any]:
    try:
        import pubchempy as pcp
        compounds = pcp.get_compounds(drug_name, 'name')

        if not compounds:
            return {"status": "not_found", "message": f"PubChem中未找到 {drug_name}"}

        compound = compounds[0]
        pubchem_info = {
            "synonyms": compound.synonyms[:5] if compound.synonyms else [],
            "molecular_formula": compound.molecular_formula,
            "molecular_weight": compound.molecular_weight
        }


        name_match = any(
            drug_name.lower() in syn.lower() or syn.lower() in drug_name.lower()
            for syn in pubchem_info["synonyms"]
        )

        return {
            "status": "found",
            "name_match": name_match,
            "pubchem_info": pubchem_info,
            "validation": "passed" if name_match else "warning"
        }
    except Exception as e:
        logger.debug(f"PubChem交叉验证失败: {e}")
        return {"status": "error", "message": str(e)}


def validate_batch(parsed_jsons: Dict[str, dict]) -> Dict[str, Dict[str, any]]:
    results = {}
    for drug_name, parsed_json in parsed_jsons.items():
        is_valid, confidence, details = validate_drug_info(parsed_json, drug_name)
        results[drug_name] = {
            "is_valid": is_valid,
            "confidence": confidence,
            "details": details
        }

    return results
