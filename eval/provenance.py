import re

NUMBER_PATTERN = re.compile(r"-?\d+\.?\d*%?")


def extract_numbers(text: str) -> set[str]:
    return set(NUMBER_PATTERN.findall(text))


def check_provenance(report_text: str, source_fields: dict) -> dict:
    source_numbers: set[str] = set()
    for value in source_fields.values():
        source_numbers |= extract_numbers(str(value))

    report_numbers = extract_numbers(report_text)
    if not report_numbers:
        return {"total": 0, "grounded": 0, "rate": None, "ungrounded": []}

    grounded = [n for n in report_numbers if n in source_numbers]
    ungrounded = [n for n in report_numbers if n not in source_numbers]
    return {
        "total": len(report_numbers),
        "grounded": len(grounded),
        "rate": len(grounded) / len(report_numbers),
        "ungrounded": ungrounded,
    }
