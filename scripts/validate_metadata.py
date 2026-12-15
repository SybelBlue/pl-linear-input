import json
from pathlib import Path

from jsonschema import FormatChecker
from jsonschema.validators import validator_for

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / ".prairielearn" / "schemas"
METADATA = {
    "infoCourse.json": "infoCourse.json",
    "courseInstances/*/infoCourseInstance.json": "infoCourseInstance.json",
    "courseInstances/*/assessments/*/infoAssessment.json": "infoAssessment.json",
    "questions/**/info.json": "infoQuestion.json",
    "elements/*/info.json": "infoElementCourse.json",
}


def main() -> None:
    errors = []
    for pattern, schema_name in METADATA.items():
        schema = json.loads((SCHEMAS / schema_name).read_text(encoding="utf-8"))
        validator = validator_for(schema)(schema, format_checker=FormatChecker())
        for path in sorted(ROOT.glob(pattern)):
            metadata = json.loads(path.read_text(encoding="utf-8"))
            for error in validator.iter_errors(metadata):
                errors.append(
                    f"{path.relative_to(ROOT)} {error.json_path}: {error.message}"
                )

    for path in sorted(ROOT.glob("elements/*/*.schema.json")):
        schema = json.loads(path.read_text(encoding="utf-8"))
        validator_for(schema).check_schema(schema)

    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
