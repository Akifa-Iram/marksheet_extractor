import pdfplumber
import pytesseract
from pdf2image import convert_from_path
from PIL import Image
import cv2, numpy as np, re
from pathlib import Path
from openai import OpenAI

client = OpenAI()

async def process_file(file):
    temp_path = Path("/tmp") / file.filename
    content = await file.read()
    temp_path.write_bytes(content)

    if temp_path.suffix.lower() == ".pdf":
        text, tables = extract_pdf(temp_path)
        if not text.strip():
            text, tables = extract_image(temp_path)
    else:
        text, tables = extract_image(temp_path)

    data = await extract_fields(text, tables)

    # fallback: if critical fields missing, call LLM
    if not data["candidate_details"]["name"]["value"] or not data["subjects"]:
        data = await llm_fallback(text, data)

    return data


def extract_pdf(pdf_path):
    text = ""
    tables = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text += page_text + "\n"
            page_tables = page.extract_tables()
            tables.extend(page_tables)
    return text, tables


def extract_image(image_path):
    if str(image_path).lower().endswith(".pdf"):
        images = convert_from_path(image_path)
    else:
        images = [Image.open(image_path)]

    text = ""
    tables = []
    for img in images:
        text += pytesseract.image_to_string(img) + "\n"

        img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        dilated = cv2.dilate(th, kernel, iterations=2)
        data = pytesseract.image_to_data(dilated, output_type=pytesseract.Output.DICT)

        rows = {}
        for i in range(len(data['level'])):
            line_num = data['line_num'][i]
            word = data['text'][i].strip()
            if not word:
                continue
            if line_num not in rows:
                rows[line_num] = []
            rows[line_num].append(word)
        table_rows = [rows[k] for k in sorted(rows.keys())]
        tables.extend(table_rows)

    return text, tables


async def extract_fields(text, tables):
    candidate_details = {k: {"value": "", "confidence": 0} for k in [
        "name","father_name","mother_name","roll_number",
        "registration_number","dob","exam_year","board","institution"]}

    result = {
        "aggregate": {"value": "", "confidence": 0},
        "division": {"value": "", "confidence": 0},
        "overall_result": {"value": "", "confidence": 0},
        "sgpa": {"value": "", "confidence": 0},
        "cgpa": {"value": "", "confidence": 0},
    }

    issue_details = {"date": {"value": "", "confidence": 0}, "place": {"value": "", "confidence": 0}}
    subjects = []

    # -------- Candidate Patterns --------
    patterns = {
        "name": r"(?:Name|Candidate|Student)\s*[:=\-]?\s*([A-Z][A-Za-z\s\.]+)",
        "father_name": r"(?:Father'?s Name|S/O|S\/XAW OF|Son of)\s*[:=\-]?\s*([A-Z][A-Za-z\s\.]+)",
        "mother_name": r"(?:Mother'?s Name|D/O|Daughter of)\s*[:=\-]?\s*([A-Z][A-Za-z\s\.]+)",
        "roll_number": r"(?:Roll(?:\s*No| Number)?|INDEX\s*NO)\s*[:=\-]?\s*([A-Za-z0-9\-\/]+)",
        "registration_number": r"(?:Registration(?:\s*No)?|Regn\.?)\s*[:=\-]?\s*([A-Za-z0-9\-\/]+)",
        "dob": r"(?:DOB|Date of Birth)\s*[:=\-]?\s*([0-3]?\d[-\/\.][0-1]?\d[-\/\.]\d{2,4})",
        "exam_year": r"(?:Exam(?:ination)? Year|Secondary Examination)\s*[:=\-]?\s*(\d{4})",
        "board": r"(?:Board|University)\s*[:=\-]?\s*([A-Z\s]+)",
        "institution": r"(?:College|Institution|School|Appearing From)\s*[:=\-]?\s*(.+)"
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            candidate_details[key]["value"] = match.group(1).strip()
            candidate_details[key]["confidence"] = 0.95

    # -------- Issue Date / Place --------
    date_match = re.search(r"Date\s*[:=\-]?\s*([0-3]?\d[-\/\.][0-1]?\d[-\/\.]\d{2,4})", text)
    if date_match:
        issue_details["date"]["value"] = date_match.group(1)
        issue_details["date"]["confidence"] = 0.9

    # -------- Subjects from tables --------
    for row in tables:
        if not row or len(row) < 2:
            continue
        name = row[0].strip()
        if not name or any(x.lower() in name.lower() for x in ["total", "result", "grand"]):
            continue
        subjects.append({
            "name": name,
            "max_marks": {"value": row[1].strip() if len(row) > 1 else "", "confidence": 0.9},
            "pass_marks": {"value": row[2].strip() if len(row) > 2 else "", "confidence": 0.7},
            "obtained": {"value": row[3].strip() if len(row) > 3 else "", "confidence": 0.9},
            "grade": {"value": row[4].strip() if len(row) > 4 else "", "confidence": 0.7},
        })

    # -------- Subjects fallback (line-based) --------
    if not subjects:
        for line in text.splitlines():
            m = re.match(r"^([A-Za-z\(\)\.\s]{3,40})\s+(\d{1,3})\s+(\d{1,3})", line)
            if m:
                subjects.append({
                    "name": m.group(1).strip(),
                    "max_marks": {"value": m.group(2), "confidence": 0.8},
                    "obtained": {"value": m.group(3), "confidence": 0.8},
                    "grade": {"value": "", "confidence": 0.0},
                    "pass_marks": {"value": "", "confidence": 0.0},
                })

    # -------- Results --------
    overall_match = re.search(r"Result\s*[:=\-]?\s*(Pass|Fail)", text, re.IGNORECASE)
    if overall_match:
        result["overall_result"]["value"] = overall_match.group(1).title()
        result["overall_result"]["confidence"] = 1

    sgpa_match = re.search(r"SGPA\s*[:=\-]?\s*([\d\.]+)", text)
    if sgpa_match:
        result["sgpa"]["value"] = sgpa_match.group(1)
        result["sgpa"]["confidence"] = 1

    cgpa_match = re.search(r"CGPA\s*[:=\-]?\s*([\d\.]+)", text)
    if cgpa_match:
        result["cgpa"]["value"] = cgpa_match.group(1)
        result["cgpa"]["confidence"] = 1

    agg_match = re.search(r"Grand Total\s*[:=\-]?\s*(\d+)", text, re.IGNORECASE)
    if not agg_match:
        agg_match = re.search(r"Total\s*[:=\-]?\s*(\d+)", text, re.IGNORECASE)
    if agg_match:
        result["aggregate"]["value"] = agg_match.group(1)
        result["aggregate"]["confidence"] = 0.9

    div_match = re.search(r"Division\s*[:=\-]?\s*([A-Za-z0-9]+)", text, re.IGNORECASE)
    if div_match:
        result["division"]["value"] = div_match.group(1)
        result["division"]["confidence"] = 0.9

    return {
        "candidate_details": candidate_details,
        "subjects": subjects,
        "result": result,
        "issue_details": issue_details,
        "raw_text_preview": text[:1200]  # helpful debug preview
    }


async def llm_fallback(text, existing_data):
    prompt = f"""
    You are an OCR data extractor. Extract details from this marksheet text:

    TEXT:
    {text}

    Return JSON with keys:
    candidate_details (name, father_name, mother_name, roll_number, registration_number, dob, exam_year, board, institution),
    subjects (list of subject, max_marks, pass_marks, obtained, grade),
    result (aggregate, division, overall_result, sgpa, cgpa),
    issue_details (date, place).
    Each field must have "value" and "confidence".
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content":prompt}],
        response_format={"type":"json_object"}
    )

    try:
        return eval(response.choices[0].message.content)
    except Exception:
        return existing_data