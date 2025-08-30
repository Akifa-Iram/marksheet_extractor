from pydantic import BaseModel
from typing import List, Optional

# ------------------ Basic field with confidence ------------------ #
class FieldValue(BaseModel):
    value: Optional[str]
    confidence: float

# ------------------ Candidate Details ------------------ #
class CandidateDetails(BaseModel):
    name: FieldValue
    father_name: FieldValue
    mother_name: FieldValue
    roll_number: FieldValue
    registration_number: FieldValue
    dob: FieldValue
    exam_year: FieldValue
    board: FieldValue
    institution: FieldValue

# ------------------ Subjects ------------------ #
class Subject(BaseModel):
    name: str
    max_marks: FieldValue
    pass_marks: FieldValue
    obtained: FieldValue
    grade: FieldValue

# ------------------ Overall Result ------------------ #
class Result(BaseModel):
    aggregate: FieldValue
    division: FieldValue
    overall_result: FieldValue

# ------------------ Issue Details ------------------ #
class IssueDetails(BaseModel):
    date: FieldValue
    place: FieldValue

# ------------------ Full Marksheet ------------------ #
class MarksheetData(BaseModel):
    candidate_details: CandidateDetails
    subjects: List[Subject]
    result: Result
    issue_details: IssueDetails
