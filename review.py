import re
import csv
import json
from datetime import datetime

# Fixed hotel details
HOTEL_ID = "hid00004"
HOTEL_NAME = "Sayeman Heritage"
HOTEL_LOCATION_CITY = "Cox's Bazar"
HOTEL_LOCATION_AREA = "Hotel Sayeman Rd"

input_file = "abc.txt"
output_file = "reviews.csv"

# Regex patterns (unchanged)
rating_pattern = re.compile(r"rating\s*:\s*(\d+)", re.IGNORECASE)
time_pattern = re.compile(r"time\s*:\s*(.+)", re.IGNORECASE)

def parse_time_to_iso(time_str):
    try:
        dt = datetime.strptime(time_str.strip(), "%d %B %Y %H:%M")
        # Force +06:00 timezone as per your dataset
        return dt.isoformat() + "+06:00"
    except Exception:
        return ""

# -------------------------
# Aspect / sentiment code
# -------------------------
# small lexicons and aspect keywords (Bangla + common Banglish)
aspects_map = {
    "room": ["রুম","ঘর","কক্ষ","বেড","বিছান","বিছানা","bed","room","কন্ডিশন","রুমের", "ডেকোরেশন", "গিজার", "রিসিভার", "এসি"],
    "staff": ["স্টাফ","কর্মী","কর্মকর্তা","কর্মচারী","সিকিউরিটি","ম্যানেজার","রিসেপশন","staff","manager","স্টাফরা","স্টাফরাও"],
    "service": ["সার্ভিস","সেবা","পরিষেবা","রুম সার্ভিস","service","সার্ভিসটা", "চেক ইন", "শাটল সার্ভিস", "সিস্টেম"],
    "cleanliness": ["পরিষ্কার","পরিচ্ছন্ন","সফায়","সাফ","নোংরা","অপরিষ্কার","ময়লা","পরিচ্ছন্নতা"],
    "location": ["অবস্থান","লোকেশন","বিচ","সমুদ্র","sea","beach","জায়গা","কেন্দ্রস্থলে","লোকেশন"],
    "food": ["খাবার","ফুড","রেস্তোরাঁ","রেস্টুরেন্ট","breakfast","রান্না","ব্রেকফাস্ট","লাঞ্চ","ডিনার","খাবারের"],
    "price": ["দাম","মূল্য","মুল্য","price","expensive","সস্তা","দামী"],
    "facility": ["পুল","জিম","কনফারেন্স হল", "বারবিকিউ ডিনার", "লাইভ মিউজিক সেশন","সুইমিং","spa","স্পা","ওয়াটার পার্ক", "প্লে গ্রাউন্ড","pool","সুবিধা","ফ্যাসিলিটি", "প্রাইভেট বিচ", "ওয়াইফাই","wifi","wi-fi","ইন্টারনেট", "পার্কিং","parking","গাড়ি","parking", "রাস্তাটা"],
    "security": ["নিরাপত্তা","security","সিকিউরিটি"],
    "ambience": ["এম্বায়ারেন্স","বাতাবরন","পরিবেশ","ambience","atmosphere","পরিবেশটা","মেজাজ"],
    "hygiene": ["স্বাস্থ্য","সুস্থ","সুস্থাস্থ্যকর","হাইজিন","স্বচ্ছতা"],  # hygiene / food healthiness
    "overall": ["হোটেল", "অভিজ্ঞতা", "সব কিছু","সবকিছু","কোনো সমস্যা নেই","সব ঠিক"],  # generic overall cues
}

# small sentiment lexicon (expand as needed)
positive_words = ["ভালো","ভাল","চমৎকার","দারুন","সুন্দর","সুস্বাদু","খুব ভালো","উন্নত","অসাধারণ","সন্তুষ্ট","সুখী","ভালোই","রেকোমেন্ডেড"]
negative_words = ["খারাপ","নোংরা","অপরিষ্কার","নিরাশ","বিরক্ত","দামী","অসন্তোষ","অসন্তুষ্ট","দোষ","সমস্যা","বন্ধ","রude","rude", "ফালতু", "প্রবলেম"]
negation_tokens = ["না","নেই","নয়","নাই","হয়নি","হয় নি","কোনো না", "ছিল না", "করেনি", "করেন না"]

def split_sentences(text):
    """Split Bangla text into sentences using । and newlines (and punctuation)."""
    if text is None:
        return []
    # unify question/exclamation to sentence separator and split on । or newlines
    text = re.sub(r"[!?]+", "।", str(text))
    parts = [p.strip() for p in re.split(r"[।\n\r]+", text) if p.strip()]
    return parts if parts else [text.strip()]

def detect_sentiment(sentence):
    """Simple lexicon + negation based sentiment detection: 'positive', 'negative', or 'neutral'."""
    s = sentence.lower()
    pos_count = sum(1 for w in positive_words if w in s)
    neg_count = sum(1 for w in negative_words if w in s)
    has_neg = any(n in s for n in negation_tokens)
    if pos_count == 0 and neg_count == 0:
        return "neutral"
    # if positives present but negation token nearby, mark negative
    if has_neg and pos_count >= neg_count and pos_count > 0:
        return "negative"
    if pos_count > neg_count:
        return "positive"
    if neg_count > pos_count:
        return "negative"
    return "neutral"

def extract_trios_from_review(text):
    """
    Return list of [aspect_text_in_sentence, opinion_sentence, sentiment] triples.
    opinion_sentence will be the single sentence (split by '।' or newline) that contains the aspect keyword.
    """
    trios = []
    seen = set()

    # Split into sentences (Bangla '।' or newline). This relies on review_text preserving sentence boundaries.
    sentences = split_sentences(text)

    for sent in sentences:
        original_sent = sent  # the single sentence that will be stored as opinion
        s_low = original_sent.lower()
        sentiment = detect_sentiment(original_sent)
        for aspect, keywords in aspects_map.items():
            matched_any = False
            for kw in keywords:
                # Use case-insensitive find; escape kw for regex
                try:
                    pat = re.compile(re.escape(kw), re.IGNORECASE)
                    m = pat.search(original_sent)
                except re.error:
                    # fallback to simple substring search
                    idx = s_low.find(kw.lower())
                    m = None
                    if idx != -1:
                        class _M:
                            def __init__(self, s, i, j): self._s = s; self._i=i; self._j=j
                            def group(self, n=0): return self._s[self._i:self._j]
                        m = _M(original_sent, idx, idx+len(kw))
                if m:
                    matched_text = m.group(0).strip()
                    tri = [matched_text, original_sent.strip(), sentiment]
                    key = (matched_text, original_sent.strip())
                    if key not in seen:
                        trios.append(tri)
                        seen.add(key)
                    matched_any = True
                    break  # stop checking other keywords for this aspect in this sentence
            # optionally continue to next aspect (we do) so a single sentence can produce multiple aspect entries
            # (do not break outer loop)
    return trios

# -------------------------
# End aspect/sentiment code
# -------------------------

reviews = []
with open(input_file, "r", encoding="utf-8") as f:
    lines = f.readlines()

review_buffer = []
review_count = 6
rating = ""
time_original = ""
time_iso = ""

for line in lines:
    line = line.strip()
    if not line:
        continue

    # Check for rating
    match_rating = rating_pattern.match(line)
    if match_rating:
        rating = match_rating.group(1)
        continue

    # Check for time
    match_time = time_pattern.match(line)
    if match_time:
        time_original = match_time.group(1).strip()
        time_iso = parse_time_to_iso(time_original)

        # Save review
        review_id = f"r{HOTEL_ID[1:]}{str(review_count).zfill(3)}"
        # Preserve sentence boundaries: join lines with '। ' so split_sentences() can find the exact sentence
        if review_buffer:
            review_text = "। ".join(review_buffer).strip()
            # ensure review ends with a sentence marker if not empty
            if not review_text.endswith("।"):
                review_text = review_text + "।"
        else:
            review_text = ""

        # extract trios and serialize as JSON (Bangla preserved)
        trios = extract_trios_from_review(review_text)
        aspect_field = json.dumps(trios, ensure_ascii=False)

        reviews.append([
            HOTEL_ID,
            HOTEL_NAME,
            HOTEL_LOCATION_CITY,
            HOTEL_LOCATION_AREA,
            review_id,
            review_text,
            time_original,
            time_iso,
            rating,
            aspect_field  # aspect now contains JSON string of trios
        ])

        # Reset for next review
        review_count += 1
        review_buffer = []
        rating = ""
        time_original = ""
        time_iso = ""
    else:
        # keep the original line (stripped of outer whitespace) so each becomes a sentence
        review_buffer.append(line)

# Flush last buffer if any (in case file doesn't end with time:)
if review_buffer:
    review_id = f"r{HOTEL_ID[1:]}{str(review_count).zfill(3)}"
    review_text = "। ".join(review_buffer).strip()
    if not review_text.endswith("।"):
        review_text = review_text + "।"
    trios = extract_trios_from_review(review_text)
    aspect_field = json.dumps(trios, ensure_ascii=False)
    reviews.append([
        HOTEL_ID,
        HOTEL_NAME,
        HOTEL_LOCATION_CITY,
        HOTEL_LOCATION_AREA,
        review_id,
        review_text,
        time_original,
        time_iso,
        rating,
        aspect_field
    ])

# Write to CSV (same columns as before; aspect contains JSON list)
with open(output_file, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow([
        "hotel_id",
        "hotel_name",
        "location_city",
        "location_area",
        "review_id",
        "review_text",
        "review_time_original",
        "review_time_iso",
        "rating",
        "aspect"
    ])
    writer.writerows(reviews)

print(f"✅ Parsed {len(reviews)} reviews. Results saved in {output_file}")
