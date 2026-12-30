import os
import json
import time
import threading
from collections import OrderedDict
from urllib.parse import quote_plus
from google import genai
from google.genai import types
from flask import Flask, request, jsonify, render_template
from pymongo import MongoClient
from bson import ObjectId
from dotenv import load_dotenv
from werkzeug.utils import secure_filename
import datetime

# --- Initialization ---
load_dotenv()

app = Flask(__name__)

# --- Configuration ---
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
if hasattr(app, 'json'):
    app.json.sort_keys = False  # Skip sorting keys on every JSON response

# --- Gemini AI and MongoDB Setup ---
model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "low")
# Use lightweight model with minimal thinking for fast grading & video topic extraction
SCORE_MODEL = os.getenv("GEMINI_SCORE_MODEL", "gemini-3.5-flash-lite")
SCORE_THINKING_LEVEL = os.getenv("GEMINI_SCORE_THINKING_LEVEL", "minimal")
VIDEO_MODEL = os.getenv("GEMINI_VIDEO_MODEL", "gemini-3.5-flash-lite")
VIDEO_THINKING_LEVEL = os.getenv("GEMINI_VIDEO_THINKING_LEVEL", "minimal")
_BASE_THINKING_CONFIG = types.ThinkingConfig(thinking_level=THINKING_LEVEL)
_SCORE_THINKING_CONFIG = types.ThinkingConfig(thinking_level=SCORE_THINKING_LEVEL)
_VIDEO_THINKING_CONFIG = types.ThinkingConfig(thinking_level=VIDEO_THINKING_LEVEL)

QUIZ_CONFIG = types.GenerateContentConfig(
    thinking_config=_BASE_THINKING_CONFIG,
    response_mime_type="application/json",
    response_schema=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "mcqs": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "question": types.Schema(type=types.Type.STRING),
                        "options": types.Schema(
                            type=types.Type.ARRAY,
                            items=types.Schema(type=types.Type.STRING),
                        ),
                        "correctAnswer": types.Schema(type=types.Type.STRING),
                    },
                    required=["question", "options", "correctAnswer"],
                ),
            ),
            "saqs": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "question": types.Schema(type=types.Type.STRING),
                        "idealAnswer": types.Schema(type=types.Type.STRING),
                    },
                    required=["question", "idealAnswer"],
                ),
            ),
            "laqs": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "question": types.Schema(type=types.Type.STRING),
                        "idealAnswer": types.Schema(type=types.Type.STRING),
                    },
                    required=["question", "idealAnswer"],
                ),
            ),
        },
        required=["mcqs", "saqs", "laqs"],
    ),
)

CHAT_CONFIG = types.GenerateContentConfig(
    thinking_config=_BASE_THINKING_CONFIG,
    system_instruction=(
        "You are a helpful AI teacher. Answer concisely using ONLY the provided document text; "
        "do not use external knowledge. Cite specific parts of the document when relevant."
    ),
)

VIDEO_CONFIG = types.GenerateContentConfig(
    thinking_config=_VIDEO_THINKING_CONFIG,
    response_mime_type="application/json",
    response_schema=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "recommendations": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "title": types.Schema(type=types.Type.STRING),
                        "searchQuery": types.Schema(type=types.Type.STRING),
                    },
                    required=["title", "searchQuery"],
                ),
            ),
        },
        required=["recommendations"],
    ),
)

SCORE_CONFIG = types.GenerateContentConfig(
    thinking_config=_SCORE_THINKING_CONFIG,
    response_mime_type="application/json",
    response_schema=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "questionFeedback": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "score": types.Schema(type=types.Type.INTEGER),
                        "feedback": types.Schema(type=types.Type.STRING),
                    },
                    required=["score", "feedback"],
                ),
            ),
        },
        required=["questionFeedback"],
    ),
)

# Bounded in-memory caches for warm requests
_CACHE_MAX_SIZE = 32
_PDFS_LIST_CACHE_TTL = 30.0
_PROGRESS_CACHE_TTL = 15.0
_PROGRESS_CACHE_LIMIT = 50
_cache_lock = threading.Lock()
_pdf_text_cache = OrderedDict()
_video_recs_cache = OrderedDict()
_pdfs_list_cache = None  # {"payload": dict, "ts": float}
_progress_cache = None   # {"attempts": list, "total": int, "ts": float}


def _lru_get(cache, key):
    with _cache_lock:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
    return None


def _lru_set(cache, key, value):
    with _cache_lock:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > _CACHE_MAX_SIZE:
            cache.popitem(last=False)


def _get_pdfs_list_cache():
    with _cache_lock:
        if _pdfs_list_cache and (time.monotonic() - _pdfs_list_cache["ts"]) < _PDFS_LIST_CACHE_TTL:
            return _pdfs_list_cache["payload"]
    return None


def _set_pdfs_list_cache(payload):
    global _pdfs_list_cache
    with _cache_lock:
        _pdfs_list_cache = {"payload": payload, "ts": time.monotonic()}


def _invalidate_pdfs_list_cache():
    global _pdfs_list_cache
    with _cache_lock:
        _pdfs_list_cache = None


def _get_progress_cache(limit):
    with _cache_lock:
        if (
            _progress_cache
            and limit <= _PROGRESS_CACHE_LIMIT
            and (time.monotonic() - _progress_cache["ts"]) < _PROGRESS_CACHE_TTL
        ):
            return {
                "attempts": _progress_cache["attempts"][:limit],
                "total": _progress_cache["total"],
            }
    return None


def _set_progress_cache(attempts, total):
    global _progress_cache
    with _cache_lock:
        _progress_cache = {
            "attempts": list(attempts[:_PROGRESS_CACHE_LIMIT]),
            "total": total,
            "ts": time.monotonic(),
        }


def _prepend_progress_cache(attempt_doc):
    global _progress_cache
    with _cache_lock:
        if _progress_cache and (time.monotonic() - _progress_cache["ts"]) < _PROGRESS_CACHE_TTL:
            updated = [attempt_doc] + _progress_cache["attempts"]
            _progress_cache = {
                "attempts": updated[:_PROGRESS_CACHE_LIMIT],
                "total": _progress_cache["total"] + 1,
                "ts": time.monotonic(),
            }
        else:
            _progress_cache = None


def _prepare_text_slices(extracted_text):
    words = extracted_text.split()
    if len(words) > 1200:
        # Keep both opening topics and concluding summary while cutting input tokens ~60%
        video_text = " ".join(words[:800]) + "\n...\n" + " ".join(words[-400:])
    else:
        video_text = " ".join(words)
    return {
        "chat": extracted_text[:8000],
        "quiz": " ".join(words[:2500]),
        "video": video_text,
    }


def get_pdf_text_slices(pdf_id_obj):
    """Return cached pre-truncated text slices for a PDF, fetching from MongoDB on miss."""
    cache_key = str(pdf_id_obj)
    cached = _lru_get(_pdf_text_cache, cache_key)
    if cached is not None:
        return cached

    pdf_doc = pdfs_collection.find_one({"_id": pdf_id_obj}, {"_id": 0, "extracted_text": 1})
    if not pdf_doc or not pdf_doc.get("extracted_text"):
        return None

    slices = _prepare_text_slices(pdf_doc["extracted_text"])
    _lru_set(_pdf_text_cache, cache_key, slices)
    return slices


try:
    genai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    client = MongoClient(
        os.getenv("MONGO_URI"),
        maxPoolSize=10,
        serverSelectionTimeoutMS=5000,
        connectTimeoutMS=5000,
        compressors="zlib",
    )
    db = client.school_reviser_db
    pdfs_collection = db.pdfs
    quiz_attempts_collection = db.quiz_attempts
    print("Successfully connected to MongoDB and configured Gemini API.")
except Exception as e:
    print(f"Error during setup: {e}")

# --- Helper for JSON serialization ---
def serialize_doc(doc):
    """Recursively converts a MongoDB doc to a JSON-serializable format."""
    if isinstance(doc, list):
        return [serialize_doc(item) for item in doc]
    if isinstance(doc, dict):
        serialized = {}
        for key, value in doc.items():
            if isinstance(value, ObjectId):
                serialized[key] = str(value)
            elif isinstance(value, datetime.datetime):
                serialized[key] = value.isoformat()
            elif isinstance(value, (dict, list)):
                serialized[key] = serialize_doc(value)
            else:
                serialized[key] = value
        return serialized
    if isinstance(doc, ObjectId):
        return str(doc)
    if isinstance(doc, datetime.datetime):
        return doc.isoformat()
    return doc

# --- Gemini API Retry Logic ---
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_RETRYABLE_MARKERS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "resource_exhausted",
    "unavailable",
    "deadline_exceeded",
    "internal",
    "timeout",
    "timed out",
    "connection reset",
)


def _is_retryable_error(error):
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    code = getattr(error, "code", None)
    if code in _RETRYABLE_STATUS_CODES:
        return True
    msg = str(error).lower()
    return any(marker in msg for marker in _RETRYABLE_MARKERS)


def _parse_json_response(text):
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines and lines[-1].strip() == "```" else lines[1:]).strip()
    return json.loads(cleaned)


def _resolve_mcq_answer(mcq):
    """Return the canonical option text for an MCQ, or None if it cannot be matched locally."""
    correct_ans = str(mcq.get("correctAnswer", "")).strip()
    options = mcq.get("options") if isinstance(mcq.get("options"), list) else []
    if not correct_ans:
        return None
    for opt in options:
        opt_str = str(opt).strip()
        if opt_str.lower() == correct_ans.lower():
            return opt_str
    # Handle letter labels like "A" / "B)" / "C."
    if (len(correct_ans) == 1 or (len(correct_ans) == 2 and correct_ans[1] in ").:")) and correct_ans[0].upper() in "ABCD":
        idx = ord(correct_ans[0].upper()) - ord("A")
        if 0 <= idx < len(options):
            return str(options[idx]).strip()
    return None


def generate_with_retry(model, prompt, retries=3, delay=1, config=None):
    """
    Calls the Gemini API with exponential backoff retry logic on transient errors.
    
    Args:
        model: The Gemini model name string
        prompt: The prompt to send
        retries: Number of retry attempts
        delay: Initial delay in seconds (doubles with each retry)
        config: Optional types.GenerateContentConfig instance
    
    Returns:
        The API response
    
    Raises:
        Exception: Immediately on non-retryable errors, or after all retries fail
    """
    kwargs = {"model": model, "contents": prompt}
    if config is not None:
        kwargs["config"] = config

    for i in range(retries):
        try:
            return genai_client.models.generate_content(**kwargs)
        except Exception as e:
            if i < retries - 1 and _is_retryable_error(e):
                wait_time = delay * (2 ** i)
                print(f"API call failed (attempt {i+1}/{retries}): {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"API call failed after {i+1} attempt(s): {e}")
                raise e

# --- Input Validation Helpers ---
def validate_object_id(id_string):
    """Validates and returns ObjectId or None"""
    try:
        if id_string and ObjectId.is_valid(id_string):
            return ObjectId(id_string)
    except Exception:
        pass
    return None

def sanitize_text(text, max_length=10000):
    """Sanitizes text input to prevent injection attacks"""
    if not text or not isinstance(text, str):
        return ""
    return text[:max_length].strip()

# --- API Endpoints ---

@app.route('/api/upload', methods=['POST'])
def upload_pdf():
    """Handle PDF file upload with validation and text extraction"""
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if not file.filename.endswith('.pdf'):
        return jsonify({"error": "Invalid file type. Please upload a PDF."}), 400

    try:
        import PyPDF2

        original_filename = secure_filename(file.filename)
        
        # Validate filename length
        if len(original_filename) > 255:
            return jsonify({"error": "Filename too long"}), 400

        # Process the file in-memory without saving to disk
        pdf_reader = PyPDF2.PdfReader(file.stream)
        
        # Limit number of pages to prevent DoS
        max_pages = 100
        num_pages = len(pdf_reader.pages)
        if num_pages > max_pages:
            return jsonify({"error": f"PDF too large. Maximum {max_pages} pages allowed."}), 400
        
        # Limit total text length and stop extracting early once reached
        max_text_length = 500000  # 500KB of text
        chunks = []
        total_chars = 0
        for i, page in enumerate(pdf_reader.pages):
            if i >= max_pages or total_chars >= max_text_length:
                break
            page_text = page.extract_text()
            if page_text:
                chunks.append(page_text)
                total_chars += len(page_text) + 1

        extracted_text = "\n".join(chunks)[:max_text_length]
        if not extracted_text.strip():
            return jsonify({"error": "Could not extract text from PDF. The file may be image-based or corrupted."}), 400

        pdf_doc = {
            "filename": original_filename,
            "extracted_text": extracted_text,
            "page_count": num_pages,
            "uploaded_at": datetime.datetime.utcnow()
        }
        result = pdfs_collection.insert_one(pdf_doc)
        pdf_id_str = str(result.inserted_id)
        _lru_set(_pdf_text_cache, pdf_id_str, _prepare_text_slices(extracted_text))
        _invalidate_pdfs_list_cache()

        return jsonify({
            "success": True,
            "message": "File uploaded and processed.",
            "pdf_id": pdf_id_str
        }), 201
        
    except Exception as e:
        if type(e).__name__ == "PdfReadError":
            return jsonify({"error": "Invalid or corrupted PDF file."}), 400
        print(f"Upload error: {e}")
        return jsonify({"error": f"Failed to process PDF: {str(e)}"}), 500


@app.route('/api/pdfs', methods=['GET'])
def get_pdfs():
    """Get list of all uploaded PDFs"""
    try:
        # Pagination support
        page = max(1, request.args.get('page', 1, type=int))
        per_page = max(1, min(request.args.get('per_page', 50, type=int), 100))

        is_default_query = (page == 1 and per_page == 50)
        if is_default_query:
            cached = _get_pdfs_list_cache()
            if cached is not None:
                return jsonify(cached), 200
        
        skip = (page - 1) * per_page
        
        all_pdfs = list(pdfs_collection.find(
            {},
            {"extracted_text": 0, "video_recommendations": 0}  # Don't return large/unused fields in list
        ).sort("uploaded_at", -1).skip(skip).limit(per_page))
        
        # Skip a second MongoDB round-trip when the first page isn't full
        if skip == 0 and len(all_pdfs) < per_page:
            total = len(all_pdfs)
        else:
            total = pdfs_collection.estimated_document_count()
        
        payload = {
            "pdfs": [serialize_doc(pdf) for pdf in all_pdfs],
            "total": total,
            "page": page,
            "per_page": per_page
        }
        if is_default_query:
            _set_pdfs_list_cache(payload)

        return jsonify(payload), 200
    except Exception as e:
        print(f"Get PDFs error: {e}")
        return jsonify({"error": f"Failed to retrieve PDFs: {str(e)}"}), 500


@app.route('/api/generate-quiz', methods=['POST'])
def generate_quiz():
    """Generate quiz questions from PDF content using Gemini"""
    data = request.get_json()
    pdf_id = data.get('pdfId')
    
    if not pdf_id:
        return jsonify({"error": "PDF ID is required."}), 400

    # FIXED: Validate ObjectId
    pdf_id_obj = validate_object_id(pdf_id)
    if not pdf_id_obj:
        return jsonify({"error": "Invalid PDF ID format."}), 400

    try:
        text_slices = get_pdf_text_slices(pdf_id_obj)
        if not text_slices:
            return jsonify({"error": "PDF not found or has no text content."}), 404

        text_content = text_slices["quiz"]
        
        prompt = f"""Based on this coursebook text, generate 2 MCQs (4 options each; copy correctAnswer verbatim from options), 2 SAQs (concise 1-2 sentence idealAnswer), and 1 LAQ (concise 3-4 sentence idealAnswer).

Text:
---
{text_content}
---"""
        
        response = generate_with_retry(model, prompt, config=QUIZ_CONFIG)
        
        try:
            quiz_data = _parse_json_response(response.text)
        except json.JSONDecodeError as je:
            print(f"JSON parse error: {je}")
            print(f"Response was: {(response.text or '')[:500]}")
            return jsonify({"error": "Failed to parse quiz data. Please try again."}), 500
        
        # Validate quiz structure
        if not isinstance(quiz_data.get('mcqs'), list):
            quiz_data['mcqs'] = []
        if not isinstance(quiz_data.get('saqs'), list):
            quiz_data['saqs'] = []
        if not isinstance(quiz_data.get('laqs'), list):
            quiz_data['laqs'] = []
            
        return jsonify(quiz_data), 200
        
    except Exception as e:
        print(f"Generate quiz error: {e}")
        return jsonify({"error": f"Failed to generate quiz: {str(e)}"}), 500


@app.route('/api/chat', methods=['POST'])
def handle_chat():
    """Handle chat messages with AI teacher"""
    data = request.get_json()
    user_message = data.get('message')
    pdf_id = data.get('pdfId')
    history = data.get('history', [])  # FIXED: Accept chat history

    if not user_message or not pdf_id:
        return jsonify({"error": "Message and PDF ID are required."}), 400

    # FIXED: Validate inputs
    user_message = sanitize_text(user_message, max_length=2000)
    if not user_message:
        return jsonify({"error": "Invalid message."}), 400
    
    pdf_id_obj = validate_object_id(pdf_id)
    if not pdf_id_obj:
        return jsonify({"error": "Invalid PDF ID."}), 400

    try:
        text_slices = get_pdf_text_slices(pdf_id_obj)
        if not text_slices:
            return jsonify({"error": "PDF not found or has no text content."}), 404
        
        text_content = text_slices["chat"]
        
        # Include recent conversation history in context
        history_context = ""
        if history and isinstance(history, list):
            recent_history = history[-6:]  # Last 6 messages (3 exchanges)
            for msg in recent_history:
                if isinstance(msg, dict):
                    role = msg.get('role', '')
                    content = msg.get('content', '')
                    if role == 'user':
                        history_context += f"\nStudent: {content}"
                    elif role == 'ai':
                        history_context += f"\nTeacher: {content}"
        
        prompt = f"""Previous Conversation:
{history_context if history_context else "None."}

Document Text:
---
{text_content}
---

Student's Question: "{user_message}" """
        
        response = generate_with_retry(model, prompt, config=CHAT_CONFIG)
        ai_response = response.text.strip()

        return jsonify({"response": ai_response}), 200
        
    except Exception as e:
        print(f"Chat API Error: {e}")
        return jsonify({"error": f"An error occurred while getting the AI response: {str(e)}"}), 500


@app.route('/api/recommend-videos', methods=['POST'])
def recommend_videos():
    """Generate YouTube video recommendations based on PDF content"""
    data = request.get_json(silent=True) or {}
    pdf_id = data.get('pdfId')
    
    if not pdf_id:
        return jsonify({"error": "PDF ID is required."}), 400
    
    pdf_id_obj = validate_object_id(pdf_id)
    if not pdf_id_obj:
        return jsonify({"error": "Invalid PDF ID."}), 400
    
    try:
        cache_key = str(pdf_id_obj)
        cached_recs = _lru_get(_video_recs_cache, cache_key)
        if cached_recs is not None:
            return jsonify({"recommendations": cached_recs}), 200

        text_slices = _lru_get(_pdf_text_cache, cache_key)
        projection = {"_id": 0, "video_recommendations": 1}
        if text_slices is None:
            projection["extracted_text"] = 1

        pdf_doc = pdfs_collection.find_one({"_id": pdf_id_obj}, projection)
        # Note: when projection excludes _id and video_recommendations doesn't exist yet,
        # PyMongo returns {} (falsy) for an existing document and None only when missing.
        if pdf_doc is None:
            return jsonify({"error": "PDF not found or has no text content."}), 404

        stored_recs = pdf_doc.get("video_recommendations")
        if isinstance(stored_recs, list) and stored_recs:
            valid_stored = [
                r for r in stored_recs
                if isinstance(r, dict)
                and str(r.get("title", "")).strip()
                and str(r.get("url", "")).startswith("https://www.youtube.com/")
            ]
            if valid_stored:
                _lru_set(_video_recs_cache, cache_key, valid_stored)
                return jsonify({"recommendations": valid_stored}), 200

        if text_slices is None:
            if not pdf_doc.get("extracted_text"):
                return jsonify({"error": "PDF not found or has no text content."}), 404
            text_slices = _prepare_text_slices(pdf_doc["extracted_text"])
            _lru_set(_pdf_text_cache, cache_key, text_slices)
        
        text_content = text_slices["video"]
        
        prompt = f"""Analyze this educational text and recommend exactly 5 relevant YouTube study topics.
For each item provide a clear descriptive title and a concise searchQuery.

Text:
---
{text_content}
---"""
        
        response = generate_with_retry(VIDEO_MODEL, prompt, config=VIDEO_CONFIG)
        
        try:
            recommendations_data = _parse_json_response(response.text)
        except json.JSONDecodeError:
            print(f"Failed to parse video recommendations: {(response.text or '')[:500]}")
            return jsonify({"error": "Failed to parse recommendations. Please try again."}), 500
        
        if "recommendations" not in recommendations_data or not isinstance(recommendations_data["recommendations"], list):
            return jsonify({"error": "Invalid response format from AI."}), 500
        
        validated_recommendations = []
        for rec in recommendations_data["recommendations"]:
            if isinstance(rec, dict):
                title = str(rec.get("title", "")).strip()
                search_query = str(rec.get("searchQuery", "")).strip() or title
                if title:
                    validated_recommendations.append({
                        "title": title,
                        "url": f"https://www.youtube.com/results?search_query={quote_plus(search_query)}",
                    })

        if validated_recommendations:
            _lru_set(_video_recs_cache, cache_key, validated_recommendations)
            try:
                pdfs_collection.update_one(
                    {"_id": pdf_id_obj},
                    {"$set": {"video_recommendations": validated_recommendations}},
                )
            except Exception as cache_err:
                print(f"Failed to persist video recommendations cache: {cache_err}")
        
        return jsonify({"recommendations": validated_recommendations}), 200
        
    except json.JSONDecodeError as e:
        print(f"JSON decode error: {e}")
        return jsonify({"error": "Failed to parse AI response. Please try again."}), 500
    except Exception as e:
        print(f"Video recommendations error: {e}")
        return jsonify({"error": f"Failed to generate video recommendations: {str(e)}"}), 500


@app.route('/api/score-quiz', methods=['POST'])
def score_quiz():
    """Score quiz submission using fast local grading + lightweight AI evaluation"""
    data = request.get_json(silent=True) or {}
    pdf_id_str = data.get('pdfId')
    quiz_questions = data.get('quizQuestions')
    user_answers = data.get('userAnswers')
    
    # Validate inputs
    if not isinstance(quiz_questions, dict) or not isinstance(user_answers, dict) or not quiz_questions or not user_answers:
        return jsonify({"error": "Quiz questions and user answers are required."}), 400

    mcqs = quiz_questions.get("mcqs") if isinstance(quiz_questions.get("mcqs"), list) else []
    saqs = quiz_questions.get("saqs") if isinstance(quiz_questions.get("saqs"), list) else []
    laqs = quiz_questions.get("laqs") if isinstance(quiz_questions.get("laqs"), list) else []

    question_feedback = []
    scores = []
    ai_items = []
    ai_positions = []
    mcq_total = 0
    mcq_right = 0
    q_num = 1

    # Grade MCQs locally to avoid unnecessary LLM tokens and latency
    for mcq in mcqs:
        key = f"q{q_num}"
        q_num += 1
        user_ans = str(user_answers.get(key, "")).strip()
        correct_ans = _resolve_mcq_answer(mcq) if isinstance(mcq, dict) else None
        if correct_ans is not None:
            mcq_total += 1
            is_right = user_ans.lower() == correct_ans.lower()
            if is_right:
                mcq_right += 1
            scores.append(100 if is_right else 0)
            question_feedback.append({
                "feedback": "Correct! Well done." if is_right else f"Wrong. The right answer is: {correct_ans}."
            })
        elif not user_ans:
            scores.append(0)
            question_feedback.append({"feedback": "No answer provided."})
        else:
            ai_items.append({
                "q": mcq.get("question", "") if isinstance(mcq, dict) else "",
                "ideal": mcq.get("correctAnswer", "") if isinstance(mcq, dict) else "",
                "ans": user_ans,
            })
            ai_positions.append(len(question_feedback))
            question_feedback.append({"feedback": "No feedback returned."})
            scores.append(0)

    for group in (saqs, laqs):
        for item in group:
            key = f"q{q_num}"
            q_num += 1
            user_ans = str(user_answers.get(key, "")).strip()
            ideal_ans = str(item.get("idealAnswer", "")).strip() if isinstance(item, dict) else ""
            if not user_ans:
                scores.append(0)
                question_feedback.append({"feedback": "No answer provided."})
            elif ideal_ans and " ".join(user_ans.lower().split()) == " ".join(ideal_ans.lower().split()):
                scores.append(100)
                question_feedback.append({"feedback": "Correct! Matches the ideal answer."})
            else:
                ai_items.append({
                    "q": item.get("question", "") if isinstance(item, dict) else "",
                    "ideal": ideal_ans,
                    "ans": user_ans,
                })
                ai_positions.append(len(question_feedback))
                question_feedback.append({"feedback": "No feedback returned."})
                scores.append(0)
    
    try:
        if ai_items:
            prompt = (
                "Grade each student answer (ans) vs ideal answer (ideal). "
                "Return questionFeedback in the exact same order: integer score (0-100) "
                "and one short sentence of feedback (max 20 words).\n"
                + json.dumps(ai_items, separators=(",", ":"))
            )
            response = generate_with_retry(SCORE_MODEL, prompt, config=SCORE_CONFIG)
            try:
                ai_result = _parse_json_response(response.text)
            except json.JSONDecodeError:
                print(f"Failed to parse scoring result: {(response.text or '')[:500]}")
                return jsonify({"error": "Failed to parse scoring results. Please try again."}), 500

            ai_feedback_list = ai_result.get("questionFeedback")
            if isinstance(ai_feedback_list, list):
                for idx, pos in enumerate(ai_positions):
                    if idx < len(ai_feedback_list) and isinstance(ai_feedback_list[idx], dict):
                        raw_score = ai_feedback_list[idx].get("score", 0)
                        try:
                            scores[pos] = max(0, min(100, int(round(float(raw_score)))))
                        except (TypeError, ValueError):
                            scores[pos] = 0
                        fb_text = str(ai_feedback_list[idx].get("feedback", "")).strip()
                        if fb_text:
                            question_feedback[pos] = {"feedback": fb_text}

        overall_pct = round(sum(scores) / len(scores)) if scores else 0
        if overall_pct == 100:
            summary = "Perfect score! Great job mastering these questions."
        elif overall_pct >= 80:
            summary = "Great work! You have a strong grasp of the material."
        elif overall_pct >= 60:
            summary = "Solid effort! Review the feedback below to strengthen your answers."
        else:
            summary = "Keep practicing! Review the feedback below and try again."

        if mcq_total > 0:
            overall_feedback = f"You got {mcq_right}/{mcq_total} MCQs right. {summary}"
        else:
            overall_feedback = summary

        scoring_result = {
            "score": f"{overall_pct}%",
            "overallFeedback": overall_feedback,
            "questionFeedback": question_feedback,
        }

        # Save to database
        pdf_id_obj = validate_object_id(pdf_id_str) if pdf_id_str else None
        attempt_doc = {
            "pdfId": pdf_id_obj,
            "answers": user_answers,
            "score": scoring_result["score"],
            "feedback": scoring_result["overallFeedback"],
            "timestamp": datetime.datetime.utcnow()
        }
        insert_res = quiz_attempts_collection.insert_one(attempt_doc)
        _prepend_progress_cache({
            "_id": str(insert_res.inserted_id),
            "pdfId": str(pdf_id_obj) if pdf_id_obj else None,
            "score": attempt_doc["score"],
            "feedback": attempt_doc["feedback"],
            "timestamp": attempt_doc["timestamp"].isoformat(),
        })

        return jsonify(scoring_result), 200
        
    except Exception as e:
        print(f"Score quiz error: {e}")
        return jsonify({"error": f"Failed to score quiz: {str(e)}"}), 500


@app.route('/api/progress', methods=['GET'])
def get_progress():
    """Get user's quiz attempt history and progress"""
    try:
        # Pagination and limit
        limit = max(1, min(request.args.get('limit', 50, type=int), 100))

        cached = _get_progress_cache(limit)
        if cached is not None:
            return jsonify(cached), 200
        
        fetch_limit = _PROGRESS_CACHE_LIMIT if limit <= _PROGRESS_CACHE_LIMIT else limit
        # Exclude unused `answers` field to shrink payload and serialization overhead
        attempts = list(
            quiz_attempts_collection.find({}, {"answers": 0})
            .sort("timestamp", -1)
            .limit(fetch_limit)
        )
        # Skip a second MongoDB round-trip when results weren't truncated
        if len(attempts) < fetch_limit:
            total = len(attempts)
        else:
            total = quiz_attempts_collection.estimated_document_count()

        serialized_attempts = [serialize_doc(attempt) for attempt in attempts]
        if limit <= _PROGRESS_CACHE_LIMIT:
            _set_progress_cache(serialized_attempts, total)

        return jsonify({
            "attempts": serialized_attempts[:limit],
            "total": total
        }), 200
        
    except Exception as e:
        print(f"Get progress error: {e}")
        return jsonify({"error": f"Failed to retrieve progress: {str(e)}"}), 500


# FIXED: Add health check endpoint
@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint for monitoring"""
    try:
        # Test database connection
        client.admin.command('ping')
        return jsonify({
            "status": "healthy",
            "database": "connected",
            "timestamp": datetime.datetime.utcnow().isoformat()
        }), 200
    except Exception as e:
        return jsonify({
            "status": "unhealthy",
            "error": str(e)
        }), 500


# --- Frontend Serving ---
@app.route('/')
def index():
    return render_template('index.html')


# FIXED: Add error handlers
@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({"error": "File too large. Maximum size is 16MB."}), 413


@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found."}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error. Please try again."}), 500


if __name__ == '__main__':
    app.run(debug=True)