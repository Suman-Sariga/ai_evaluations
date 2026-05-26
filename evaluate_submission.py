"""

Usage:
    python evaluate_submission.py \
        --problem  "problem_statement.pdf" \
        --submission "submission.pdf" \
        --week 4 \
        [--team "TEAM-1"] \
        [--model "qwen2.5vl:7b"]


"""

import argparse
import gc
import os
import sys
import tempfile
import time

import fitz  # PyMuPDF
import ollama
import docx 


# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────

# How many pages to analyse in one Ollama call.
# Lower  → less VRAM pressure, more API calls
# Higher → richer context per call, more VRAM
BATCH_SIZE = 1

# Render DPI scale (1 = 72 dpi, 2 = 144 dpi).
# Lower saves memory; 1.5 is a good balance for 4 GB VRAM.
RENDER_SCALE = 1.0

# Max chars of extracted text sent alongside the image.
# Keeps prompts from exploding for dense pages.
MAX_TEXT_CHARS_PER_PAGE = 1500

# Model to use – must already be pulled in Ollama.
DEFAULT_MODEL = "gemma4:e4b"
DEFAULT_TEXT_MODEL = "gemma4:e4b"


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def render_pages_to_images(doc: fitz.Document, page_indices: list[int],
                            scale: float, tmp_dir: str) -> list[str]:
    """Render a list of page indices to PNG files; return their paths."""
    paths = []
    mat = fitz.Matrix(scale, scale)
    for idx in page_indices:
        page = doc[idx]
        pix = page.get_pixmap(matrix=mat)
        path = os.path.join(tmp_dir, f"page_{idx}.png")
        pix.save(path)
        pix = None          # free pixmap immediately
        paths.append(path)
    return paths


def extract_text_snippet(page: fitz.Page, max_chars: int) -> str:
    text = page.get_text().strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "\n[...text truncated for brevity...]"
    return text

def extract_text_from_docx(path: str, max_chars: int = 12000) -> str:
    """Extract plain text from a .docx file."""
    doc = docx.Document(path)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    full_text = "\n\n".join(paragraphs)
    if len(full_text) > max_chars:
        full_text = full_text[:max_chars] + "\n[...document truncated...]"
    return full_text

def call_ollama(model: str, prompt: str, image_paths: list[str]) -> str:
    """Single Ollama call with retry on OOM-like errors."""
    for attempt in range(1, 4):
        try:
            response = ollama.chat(
                model=model,
                messages=[{
                    "role": "user",
                    "content": prompt,
                    "images": image_paths,
                }],
                options={
                    # Keep GPU layers modest to avoid VRAM OOM
                    "num_gpu": 10,
                    # Limit context to avoid RAM spikes
                    "num_ctx": 4096,
                },
            )
            return response["message"]["content"].strip()
        except Exception as exc:
            print(f"  [Attempt {attempt}/3] Ollama error: {exc}")
            if attempt < 3:
                time.sleep(5)
            else:
                return f"[ERROR: model call failed after 3 attempts – {exc}]"


def cleanup_images(paths: list[str]) -> None:
    for p in paths:
        try:
            os.remove(p)
        except OSError:
            pass


# ─────────────────────────────────────────────
#  Core pipeline
# ─────────────────────────────────────────────

# def extract_week_instructions(problem_doc: fitz.Document, week_no: int,
#                                model: str, tmp_dir: str) -> str:
#     """
#     Extract instructions relevant to a specific week from the problem statement.
#     Scans all pages, asks the model to pull out week-specific content.
#     """
#     print(f"\n[1/3] Extracting Week {week_no} instructions from problem statement …")

#     total_pages = len(problem_doc)
#     all_texts: list[str] = []

#     for i in range(total_pages):
#         page = problem_doc[i]
#         snippet = extract_text_snippet(page, max_chars=3000)  # more generous here
#         if snippet:
#             all_texts.append(f"[Page {i+1}]\n{snippet}")

#     combined_text = "\n\n".join(all_texts)

#     # Truncate if problem statement is very long
#     if len(combined_text) > 12000:
#         combined_text = combined_text[:12000] + "\n[...document truncated...]"


#     prompt = f"""You are reviewing a program/internship problem statement document.

# FULL PROBLEM STATEMENT TEXT (all pages):
# {combined_text}

# TASK:
# Extract and list ONLY the instructions, evaluation criteria, deliverables, and 
# requirements that apply to WEEK {week_no}.

# Be specific and comprehensive. Include all bullet points, rubrics, or criteria
# mentioned for Week {week_no}. Ignore all other weeks entirely.

# Output format: A clear, numbered list of Week {week_no} requirements.
# """

#     # For this step we only need text (no images needed)
#     response = ollama.chat(
#         model=model,
#         messages=[{"role": "user", "content": prompt}],
#         options={"num_ctx": 6000},
#     )
#     instructions = response["message"]["content"].strip()
#     print(f"  → Week {week_no} instructions extracted ({len(instructions)} chars)")
#     return instructions

def extract_week_instructions(problem_text: str, week_no: int, model: str, tmp_dir: str) -> str:
    """
    Extract instructions relevant to a specific week from the problem statement text.
    """
    print(f"\n[1/3] Extracting Week {week_no} instructions from problem statement …")

    prompt = f"""You are reviewing a program/internship problem statement document.

FULL PROBLEM STATEMENT TEXT (all pages):
{problem_text}

TASK:
Extract and list ONLY the instructions, evaluation criteria, deliverables, and 
requirements that apply to WEEK {week_no}.

Be specific and comprehensive. Include all bullet points, rubrics, or criteria
mentioned for Week {week_no}. Ignore all other weeks entirely.

Output format: A clear, numbered list of Week {week_no} requirements.
"""

    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"num_ctx": 6000},
    )
    instructions = response["message"]["content"].strip()
    print(f"  → Week {week_no} instructions extracted ({len(instructions)} chars)")
    return instructions

def analyse_submission_pages(submission_doc: fitz.Document, model: str,
                             week_instructions: str, week_no: int,
                             tmp_dir: str) -> list[dict]:
    """
    Process the submission PDF in batches.
    Returns a list of {pages, analysis} dicts.
    """
    total_pages = len(submission_doc)
    print(f"\n[2/3] Analysing submission ({total_pages} pages, batch size={BATCH_SIZE}) …")

    page_analyses: list[dict] = []

    for batch_start in range(0, total_pages, BATCH_SIZE):
        batch_indices = list(range(batch_start,
                                   min(batch_start + BATCH_SIZE, total_pages)))
        page_labels = [str(i + 1) for i in batch_indices]
        print(f"  Batch: pages {page_labels} …", end=" ", flush=True)

        t0 = time.time()

        # Render images
        img_paths = render_pages_to_images(submission_doc, batch_indices,
                                           RENDER_SCALE, tmp_dir)

        # Gather text snippets
        text_blocks = []
        for idx in batch_indices:
            snippet = extract_text_snippet(submission_doc[idx], MAX_TEXT_CHARS_PER_PAGE)
            if snippet:
                text_blocks.append(f"[Page {idx+1}] {snippet}")
        text_context = "\n\n".join(text_blocks) if text_blocks else "(no extractable text)"

        prompt = f"""
            You are analyzing pages from a student's submission document.

            CURRENT PAGES:
            {', '.join(page_labels)}

            EXTRACTED TEXT:
            {text_context}

            TASK:
            Carefully inspect these pages and produce a concise factual summary of what is present.

            Include:
            - Main topics discussed
            - Charts, tables, graphs, or visualizations present
            - Key analyses, findings, or explanations shown
            - Important observations visible in the content
            - Any incomplete or unclear sections if obvious

            IMPORTANT:
            - DO NOT evaluate quality
            - DO NOT mention strengths or weaknesses
            - DO NOT provide feedback
            - DO NOT reference internship requirements
            - DO NOT score or judge the work
            - ONLY describe what is present on these pages

            Return a concise structured summary.
            """

        analysis = call_ollama(model, prompt, img_paths)

        summary_file = os.path.join(
            tmp_dir,
            f"summary_pages_{'_'.join(page_labels)}.txt"
        )

        with open(summary_file, "w", encoding="utf-8") as f:
            f.write(f"PAGES: {', '.join(page_labels)}\n")
            f.write("=" * 60 + "\n\n")
            f.write(analysis)

        cleanup_images(img_paths)
        gc.collect()

        elapsed = time.time() - t0
        print(f"done ({elapsed:.1f}s)")

        page_analyses.append({
            "pages": page_labels,
            "analysis": analysis,
        })

    return page_analyses


def generate_final_feedback(week_instructions: str, page_analyses: list[dict],
                            week_no: int, team_name: str, model: str) -> str:
    """
    Synthesise all page analyses into structured feedback in the required format.
    """
    print(f"\n[3/3] Generating final feedback …")

    # Build a condensed digest of all page analyses
    digest_parts = []
    for item in page_analyses:
        pages_str = ", ".join(item["pages"])
        digest_parts.append(f"[Pages {pages_str}]\n{item['analysis']}")
    full_digest = "\n\n".join(digest_parts)

    # Truncate digest if very long to avoid context overflow
    # if len(full_digest) > 10000:
    #     full_digest = full_digest[:10000] + "\n\n[...additional pages analysed but truncated for synthesis...]"
    if len(full_digest) > 50000:
        full_digest = full_digest[:50000] + "\n\n[...additional pages analysed but truncated for synthesis...]"

    prompt = f"""
        You have the complete internship problem statement in your context.

        Now evaluate this student's Week {week_no} submission.

        WEEK {week_no} REQUIREMENTS:
        {week_instructions}

        SUBMISSION SUMMARY:
        {full_digest}

        Provide your evaluation as JSON with this EXACT structure:

        {{
        "student_file": "{team_name}",
        "week": "Week {week_no}",
        "evaluation": {{
            "areas_of_positives": [
            "<A single flowing descriptive sentence about a strength, referencing specific content from the submission>"
            ],
            "areas_of_improvement": [
            "<A single flowing descriptive sentence about what needs improvement, explaining WHY it matters and HOW to address it>"
            ],
            "conclusion": "<A cohesive paragraph summarizing the submission holistically.>"
        }}
        }}

        Rules:
        - Do NOT assign scores or grades
        - Provide 3-6 positives
        - Provide 2-5 improvements
        - Positives must reference actual submission content
        - Improvements must explain WHY it matters and HOW to improve
        - Conclusion must be holistic and professional
        - Output ONLY valid JSON
        """

    feedback = call_ollama(model, prompt, [])
    return feedback


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a PDF submission against a problem statement."
    )
    parser.add_argument("--problem",     required=True, help="Path to problem statement PDF")
    parser.add_argument("--submission",  required=True, help="Path to submission PDF")
    parser.add_argument("--week",        required=True, type=int, help="Week number to evaluate")
    parser.add_argument("--team",        default="TEAM",  help='Team label, e.g. "TEAM-1"')
    parser.add_argument("--model",       default=DEFAULT_MODEL, help="Ollama model name")
    parser.add_argument(
    "--text-model",
    default=DEFAULT_TEXT_MODEL,
    help="Text model for final synthesis"
)
    parser.add_argument("--output",      default=None,
                        help="Optional path to save feedback as .txt file")
    args = parser.parse_args()

    # ── Validate inputs ──────────────────────────────────────────────────
    for label, path in [("Problem statement", args.problem),
                        ("Submission", args.submission)]:
        if not os.path.isfile(path):
            print(f"ERROR: {label} file not found: {path}")
            sys.exit(1)

    print("=" * 60)
    print(f"  PDF Submission Evaluator")
    print(f"  Team      : {args.team}")
    print(f"  Week      : {args.week}")
    print(f"  Model     : {args.model}")
    print(f"  Problem   : {args.problem}")
    print(f"  Submission: {args.submission}")
    print("=" * 60)

    total_start = time.time()

    # ── Open documents ───────────────────────────────────────────────────
    try:
        # problem_doc   = fitz.open(args.problem)
        submission_doc = fitz.open(args.submission)
        problem_ext = os.path.splitext(args.problem)[1].lower()

        if problem_ext == ".pdf":
            try:
                problem_doc = fitz.open(args.problem)
            except Exception as e:
                print(f"ERROR opening problem PDF: {e}")
                sys.exit(1)
            print(f"Problem statement : {len(problem_doc)} pages (PDF)")

            # Extract text from all pages
            all_texts = []
            for i in range(len(problem_doc)):
                snippet = extract_text_snippet(problem_doc[i], max_chars=3000)
                if snippet:
                    all_texts.append(f"[Page {i+1}]\n{snippet}")
            problem_text = "\n\n".join(all_texts)
            if len(problem_text) > 12000:
                problem_text = problem_text[:12000] + "\n[...document truncated...]"

        elif problem_ext in (".docx", ".doc"):
            print(f"Problem statement : (DOCX)")
            problem_text = extract_text_from_docx(args.problem)

        else:
            print(f"ERROR: Unsupported problem statement format '{problem_ext}'. Use .pdf or .docx.")
            sys.exit(1)
    except Exception as e:
        print(f"ERROR opening PDF: {e}")
        sys.exit(1)

    #print(f"Problem statement : {len(problem_doc)} pages")
    print(f"Submission        : {len(submission_doc)} pages")

    # ── Use a temp dir for all intermediate images ────────────────────────
    # with tempfile.TemporaryDirectory(prefix="pdf_eval_") as tmp_dir:

    #     # Step 1 – extract week-specific instructions
    #     week_instructions = extract_week_instructions(
    #         problem_doc, args.week, args.model, tmp_dir
    #     )

    #     # Step 2 – analyse submission page by page
    #     page_analyses = analyse_submission_pages(
    #         submission_doc, args.model, week_instructions, args.week, tmp_dir
    #     )

    #     # Step 3 – generate final feedback
    #     feedback = generate_final_feedback(
    #         week_instructions, page_analyses, args.week, args.team, args.model
    #     )
    # ── Create persistent output folder ───────────────────────────────────
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    tmp_dir = f"evaluation_output_{timestamp}"
    os.makedirs(tmp_dir, exist_ok=True)

    print(f"\nSaving outputs to: {tmp_dir}\n")

    # Step 1 – extract week-specific instructions
    week_instructions = extract_week_instructions(
        problem_text, args.week, args.model, tmp_dir
    )

    # Step 2 – analyse submission page by page
    page_analyses = analyse_submission_pages(
        submission_doc, args.model, week_instructions, args.week, tmp_dir
    )

    # Step 3 – generate final feedback
    # feedback = generate_final_feedback(
    #     week_instructions, page_analyses, args.week, args.team, args.model
    # )

    feedback = generate_final_feedback(
    week_instructions,
    page_analyses,
    args.week,
    args.team,
    args.text_model
)

    # Save final feedback
    final_feedback_path = os.path.join(tmp_dir, "final_feedback.txt")

    with open(final_feedback_path, "w", encoding="utf-8") as f:
        f.write(feedback)

    print(f"\nFinal feedback saved → {final_feedback_path}")

    # ── Print results ─────────────────────────────────────────────────────
    elapsed = time.time() - total_start
    print("\n" + "=" * 60)
    print("  FINAL FEEDBACK")
    print("=" * 60)
    print(feedback)
    print("=" * 60)
    print(f"\nTotal time: {elapsed:.1f} seconds")

    # ── Save to file if requested ─────────────────────────────────────────
    output_path = args.output or f"feedback_{args.team}_week{args.week}.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"Team: {args.team} | Week: {args.week}\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")
        f.write(feedback)
    print(f"Feedback saved to: {output_path}")


if __name__ == "__main__":
    main()
