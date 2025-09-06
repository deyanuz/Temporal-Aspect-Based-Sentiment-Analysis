import os
import random
import re
from datetime import datetime, timedelta, timezone
import pytesseract
from PIL import Image, ImageOps

# ---------------- CONFIG ----------------
pytesseract.pytesseract.tesseract_cmd = r"C:/Program Files/Tesseract-OCR/tesseract.exe"
input_folder = r"./images"
output_file = "ocr_results.txt"
OCR_LANG = "ben+eng"
BD_TZ = timezone(timedelta(hours=6))
PREPROCESS = True
# ----------------------------------------

# ----------------- Helpers -----------------
def preprocess_image_pil(img: Image.Image) -> Image.Image:
    try:
        gray = img.convert("L")
        gray = ImageOps.autocontrast(gray)
        return gray
    except Exception:
        return img

def format_bd(dt: datetime) -> str:
    return dt.strftime("%d %B %Y %H:%M")

# ---------------- Normalization & generation (safe) ----------------
def normalize_match(match_str: str):
    if not match_str:
        return None, None
    s = str(match_str).strip().lower()

    # Extract any number (e.g., '2' from '2Zmonths' or '12' from '12 days ago')
    num_match = re.search(r"\d+", s)
    number = int(num_match.group()) if num_match else None

    # If the number looks like a 4-digit year (e.g. 2025) treat it as date-year and ignore it
    if number and 1900 <= number <= 2100:
        number = None

    # Remove digits and non-letter characters to get the unit text
    text = re.sub(r"[^a-z]", "", s)

    keywords = {
        "ayear": "a_year", "ayearago": "a_year", "1year": "1_year", "year": "n_years", "years": "n_years",
        "amonth": "a_month", "1month": "1_month", "month": "n_months", "months": "n_months",
        "yesterday": "yesterday",
        "aday": "n_days", "1day": "n_days", "day": "n_days", "days": "n_days",
        "anhour": "an_hour", "1hour": "1_hour", "hour": "n_hours", "hours": "n_hours",
        "aminute": "n_minutes", "1minute": "n_minutes", "minute": "n_minutes", "minutes": "n_minutes",
        "justnow": "just_now",
    }

    match_type = keywords.get(text)

    # tolerant mapping if OCR added prefixes/suffixes: e.g. "smonths" -> contains "months"
    if not match_type:
        for unit_word in ("years", "year", "months", "month", "yesterday", "days", "day", "hours", "hour", "minutes", "minute", "justnow"):
            if unit_word in text:
                if unit_word in ("years", "year"):
                    match_type = "n_years"
                elif unit_word in ("months", "month"):
                    match_type = "n_months"
                elif unit_word == "yesterday":
                    match_type = "yesterday"
                elif unit_word in ("days", "day"):
                    match_type = "n_days"
                elif unit_word in ("hours", "hour"):
                    match_type = "n_hours"
                elif unit_word in ("minutes", "minute"):
                    match_type = "n_minutes"
                elif unit_word == "justnow":
                    match_type = "just_now"
                break

    # If numeric present and number == 1, map to single forms where appropriate
    if number == 1:
        if match_type == "n_years":
            match_type = "1_year"
        elif match_type == "n_months":
            match_type = "1_month"
        elif match_type == "n_hours":
            match_type = "1_hour"

    return match_type, number

def clamp_number_for_unit(n, unit):
    """Clamp numeric n to safe bounds by unit to avoid absurd dates."""
    if n is None:
        return None
    try:
        n = int(n)
    except Exception:
        return None
    if unit == "n_years":
        return max(1, min(n, 20))           # at most 20 years
    if unit == "n_months":
        return max(1, min(n, 240))          # at most 240 months (20 years)
    if unit == "n_days":
        return max(1, min(n, 3650))         # at most 3650 days (10 years)
    if unit == "n_hours":
        return max(1, min(n, 24*365))       # at most 1 year in hours
    if unit == "n_minutes":
        return max(1, min(n, 60*24*365))    # at most 1 year in minutes
    # fallback
    return n

def generate_datetime_for_match(match_or_type, number=None):
    canonical_tokens = {
        "a_year","1_year","n_years","a_month","1_month","n_months",
        "yesterday","n_days","an_hour","1_hour","n_hours","n_minutes","just_now"
    }

    if isinstance(match_or_type, str) and match_or_type in canonical_tokens:
        match_type = match_or_type
        n = int(number) if (number is not None and str(number).isdigit()) else None
    else:
        raw = match_or_type if match_or_type is not None else ""
        match_type, n = normalize_match(raw)

    # clamp numeric counts to safe domain
    if match_type in ("n_years", "n_months", "n_days", "n_hours", "n_minutes"):
        n = clamp_number_for_unit(n, match_type)
    # if number still None for numeric units, default to 1 (sensible guess)
    if match_type in ("n_years","n_months","n_days","n_hours","n_minutes") and n is None:
        n = 1

    now = datetime.now(tz=BD_TZ)

    try:
        if match_type in ("a_year", "1_year"):
            days = random.randint(345, 385)
            dt = now - timedelta(days=days)
        elif match_type == "n_years" and n:
            days = random.randint(max(1, n*365 - 30), n*365 + 30)
            dt = now - timedelta(days=days)
        elif match_type in ("a_month", "1_month"):
            days = random.randint(25, 35)
            dt = now - timedelta(days=days)
        elif match_type == "n_months" and n:
            days = random.randint(max(1, n*30 - 7), n*30 + 7)
            dt = now - timedelta(days=days)
        elif match_type == "yesterday":
            dt = now - timedelta(days=1, hours=random.randint(-6, 6))
        elif match_type == "n_days" and n:
            dt = now - timedelta(days=n, hours=random.randint(-6, 6))
        elif match_type in ("an_hour", "1_hour"):
            dt = now - timedelta(minutes=random.randint(50, 70))
        elif match_type == "n_hours" and n:
            dt = now - timedelta(hours=n, minutes=random.randint(-10, 10))
        elif match_type == "n_minutes" and n:
            dt = now - timedelta(minutes=n, seconds=random.randint(-30, 30))
        elif match_type == "just_now":
            dt = now
        else:
            # fallback: choose a recent date within last 90 days
            dt = now - timedelta(days=random.randint(0, 90), hours=random.randint(0,23))
    except Exception as e:
        # defensive fallback if any datetime arithmetic fails
        dt = now - timedelta(days=random.randint(0, 90), hours=random.randint(0,23))

    return dt.replace(second=0, microsecond=0)

# ---------------- Patterns ----------------
RELATIVE_PATTERNS = [
    (re.compile(r'\b(a year ago|1 year ago)\b', re.I), "a_year"),
    (re.compile(r'\b(\d+)\s+years?\s+ago\b', re.I), "n_years"),
    (re.compile(r'\b(a month ago|1 month ago)\b', re.I), "a_month"),
    (re.compile(r'\b(\d+)\s+months?\s+ago\b', re.I), "n_months"),
    (re.compile(r'\b(yesterday)\b', re.I), "yesterday"),
    (re.compile(r'\b(\d+)\s+days?\s+ago\b', re.I), "n_days"),
    (re.compile(r'\b(an hour ago|1 hour ago)\b', re.I), "an_hour"),
    (re.compile(r'\b(\d+)\s+hours?\s+ago\b', re.I), "n_hours"),
    (re.compile(r'\b(\d+)\s+minutes?\s+ago\b', re.I), "n_minutes"),
    (re.compile(r'\b(just now)\b', re.I), "just_now"),
]

def find_relative_in_line(line: str):
    for pat, key in RELATIVE_PATTERNS:
        m = pat.search(line)
        if m:
            if key in ("n_years", "n_months", "n_days", "n_hours", "n_minutes"):
                return key, m.group(1)
            else:
                return m.group(0), None

    # tolerant noisy unit detection (handles '2Zmonths', 'Smonths', '3Ydays', etc.)
    noisy_unit = re.search(r'(\d+)?\s*[\w\W]{0,3}?(years?|months?|days?|hours?|minutes?)', line, re.I)
    if noisy_unit:
        raw = noisy_unit.group(0)
        num_m = re.search(r'\d+', raw)
        number = num_m.group(0) if num_m else None
        # if the number looks like a year (1900-2100) treat it as not a relative count
        if number and 1900 <= int(number) <= 2100:
            number = None
        return raw, number

    return None, None

# ----------------- Main OCR loop -----------------
def main():
    if not os.path.isdir(input_folder):
        print(f"Input folder not found: {input_folder}")
        return

    with open(output_file, "w", encoding="utf-8") as f:
        for filename in sorted(os.listdir(input_folder)):
            if not filename.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
                continue
            img_path = os.path.join(input_folder, filename)
            try:
                img = Image.open(img_path)
                if PREPROCESS:
                    img = preprocess_image_pil(img)

                text = pytesseract.image_to_string(img, lang=OCR_LANG)

                f.write(f"--- {filename} ---\n")
                lines = text.splitlines()
                any_line_written = False
                for line in lines:
                    f.write(line + "\n")
                    any_line_written = True

                    try:
                        match_fragment, number = find_relative_in_line(line)
                        if match_fragment:
                            dt = generate_datetime_for_match(match_fragment, number)
                            time_line = f"time: {format_bd(dt)}"
                            rating_line = f"rating: {random.randint(1,5)}"
                            f.write(time_line + "\n")
                            f.write(rating_line + "\n")
                    except Exception as e:
                        # log but continue processing lines
                        f.write(f"# time-gen-error: {e}\n")

                if not any_line_written:
                    f.write("\n")
                f.write("\n")
                print(f"OCR done: {filename}")
            except Exception as e:
                # print error and continue with next file
                print(f"Error processing {filename}: {e}")

    print(f"✅ OCR complete. Results saved in {output_file}")

if __name__ == "__main__":
    main()
