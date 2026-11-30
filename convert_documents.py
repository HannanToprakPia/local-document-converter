
import os
import argparse
import shutil
import statistics
import subprocess
import copy
import re
import unicodedata
import time
import json
import hashlib
import traceback
import tempfile
from pathlib import Path

# ==========================================================
# 1. OFFLINE CONFIGURATION
# ==========================================================

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"

# ==========================================================
# 2. SETTINGS
# ==========================================================

BASE = Path(__file__).resolve().parent

INPUT_DIR = BASE / "input"
OUTPUT_DIR = BASE / "output"
STATE_DIR = BASE / ".work"
STATE = {}
STATE_PATH = None

MODELS = BASE / "models"

CLASSIFIER_PATH = MODELS / "figure-classifier"
OCR_PATH = MODELS / "RapidOcr"

CPU_THREADS = 8
IMAGE_SCALE = 2.0

OCR_CONFIDENCE = 0.60
CLASSIFICATION_CONFIDENCE = 0.70
DECORATIVE_CONFIDENCE = 0.95

# Safe defaults for first test
MAX_FILES = 10
SKIP_DECORATIVE = True
SKIP_EXISTING = True



IMAGE_CACHE = {}
CACHE_DIR = STATE_DIR / "image_cache"
DIAGRAMS = True
TADPOLE = BASE
LLAMA_EXE = None
TADPOLE_MODEL = None
TADPOLE_PROJECTOR = None
DOC_CACHE = {}
CONFIG_KEY = "v2-row-layout-1"


# ==========================================================
# 3. LOCAL OCR MODEL PATHS
# ==========================================================

def find_ocr_model(model_type):

    candidates = [
        path
        for path in OCR_PATH.rglob("*.onnx")
        if model_type in path.stem.lower()
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one {model_type} model. "
            f"Found: {candidates}"
        )

    return str(candidates[0])


# ==========================================================
# 4. LOAD MODELS ONCE
# ==========================================================

def load_models():
    global torch, np, RapidOCR, AutoImageProcessor, AutoModelForImageClassification, InputFormat, PdfPipelineOptions, RapidOcrOptions, AcceleratorDevice, AcceleratorOptions, DocumentConverter, PdfFormatOption, ImageRefMode, MarkdownDocSerializer, MarkdownPictureSerializer, MarkdownParams, create_ser_result
    import torch
    import numpy as np
    
    from rapidocr import RapidOCR
    
    from transformers import (
        AutoImageProcessor,
        AutoModelForImageClassification,
    )
    
    from docling.datamodel.base_models import InputFormat
    
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        RapidOcrOptions,
    )
    
    from docling.datamodel.accelerator_options import (
        AcceleratorDevice,
        AcceleratorOptions,
    )
    
    from docling.document_converter import (
        DocumentConverter,
        PdfFormatOption,
    )
    
    from docling_core.types.doc import ImageRefMode
    
    from docling_core.transforms.serializer.markdown import (
        MarkdownDocSerializer,
        MarkdownPictureSerializer,
        MarkdownParams,
    )
    
    from docling_core.transforms.serializer.common import (
        create_ser_result,
    )
    

    global ocr_engine, classifier_processor, classifier_model
    torch.set_num_threads(CPU_THREADS)
    print("[INIT] Loading local OCR models...", flush=True)
    
    ocr_engine = RapidOCR(
        params={
            "Det.model_path": find_ocr_model("det"),
            "Cls.model_path": find_ocr_model("cls"),
            "Rec.model_path": find_ocr_model("rec"),
        }
    )
    
    print("[INIT] Loading image classifier...", flush=True)
    
    classifier_processor = AutoImageProcessor.from_pretrained(
        str(CLASSIFIER_PATH),
        local_files_only=True,
        trust_remote_code=False,
    )
    
    classifier_model = AutoModelForImageClassification.from_pretrained(
        str(CLASSIFIER_PATH),
        local_files_only=True,
        trust_remote_code=False,
    )
    
    classifier_model.to("cpu")
    classifier_model.eval()
    
    print("[INIT] Models ready.", flush=True)
    
    

# ==========================================================
# 5. IMAGE CLASSIFICATION
# ==========================================================

def classify_image(image):

    inputs = classifier_processor(
        images=image,
        return_tensors="pt",
    )

    with torch.inference_mode():

        logits = classifier_model(**inputs).logits

        probabilities = torch.softmax(
            logits,
            dim=-1,
        )[0]

    scores, indices = torch.topk(
        probabilities,
        k=min(3, len(probabilities)),
    )

    predictions = []

    for score, index in zip(scores, indices):

        label = classifier_model.config.id2label[
            index.item()
        ]

        predictions.append({
            "label": str(label).lower(),
            "confidence": float(score.item()),
        })

    return predictions


# ==========================================================
# 6. CLASSIFICATION ROUTING
# ==========================================================

def route_image(predictions):

    best = predictions[0]

    label = best["label"]
    confidence = best["confidence"]

    # High-confidence decorative classification wins over weak diagram candidates.
    if (label in {"logo", "icon", "company_logo", "brand_logo"}
            and confidence >= DECORATIVE_CONFIDENCE):
        return "DECORATIVE"

    # Prioritize diagram detection
    for prediction in predictions:

        candidate = prediction["label"]

        diagram_candidate = (
            "diagram" in candidate
            or "chart" in candidate
            or "flowchart" in candidate
        )

        if (
            diagram_candidate
            and prediction["confidence"] >= 0.15
        ):
            return "DIAGRAM"

    # Decorative images
    if (
        label in {"logo", "icon"}
        and confidence >= DECORATIVE_CONFIDENCE
    ):
        return "DECORATIVE"

    # Screenshots and table images
    if (
        "screenshot" in label
        or "table" in label
    ):

        if confidence >= CLASSIFICATION_CONFIDENCE:
            return "TEXTUAL"

    return "UNKNOWN"


# ==========================================================
# 7. OCR IMAGE CONTENT
# ==========================================================

def extract_image_text(image):

    # Convert PIL RGB to OpenCV-style BGR
    array = np.array(image.convert("RGB"))
    array = array[:, :, ::-1].copy()

    result = ocr_engine(array)

    texts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)
    boxes = getattr(result, "boxes", None)

    lines = []

    if texts is None or scores is None:
        return lines

    for index, (text, score) in enumerate(
        zip(texts, scores)
    ):

        text = text.strip()
        score = float(score)

        if not text or score < OCR_CONFIDENCE:
            continue

        entry = {
            "text": text,
            "confidence": round(score, 4),
        }

        if boxes is not None:

            entry["box"] = np.asarray(
                boxes[index]
            ).tolist()

        lines.append(entry)

    return lines


# ==========================================================
# 8. IMAGE HASH
# ==========================================================

def get_image_hash(image):

    image = image.convert("RGB")

    hasher = hashlib.sha256()

    hasher.update(
        str(image.size).encode()
    )

    hasher.update(
        image.tobytes()
    )

    return hasher.hexdigest()


# ==========================================================
# 9. PROCESS ONE IMAGE
# ==========================================================

def process_image(image):

    image = image.convert("RGB")

    image_hash = get_image_hash(image)

    cache_path = CACHE_DIR / f"{CONFIG_KEY}-{image_hash}.json"
    if image_hash not in IMAGE_CACHE and cache_path.is_file():
        try:
            IMAGE_CACHE[image_hash] = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    if image_hash in IMAGE_CACHE:
        return {**copy.deepcopy(IMAGE_CACHE[image_hash]), "cached": True, "seconds": 0.0}

    start = time.perf_counter()

    predictions = classify_image(image)

    category = route_image(predictions)

    best = predictions[0]

    ocr_lines = []

    skipped = (
        category == "DECORATIVE"
        and SKIP_DECORATIVE
    )

    if not skipped:
        ocr_lines = extract_image_text(image)

    record = {
        "hash": image_hash,
        "category": category,
        "predicted_class": best["label"],
        "confidence": best["confidence"],
        "predictions": predictions,
        "ocr_lines": ocr_lines,
        "skipped": skipped,
        "cached": False,
        "width": image.width,
        "height": image.height,
        "seconds": round(
            time.perf_counter() - start,
            3,
        ),
    }

    IMAGE_CACHE[image_hash] = copy.deepcopy(record)
    save_json(cache_path, record)
    return record


# ==========================================================
# 10. IMAGE MARKDOWN CONTENT
# ==========================================================

def clean_ocr_lines(lines):
    """Conservative, export-only cleanup; retain original OCR in JSON."""
    cleaned = []
    for entry in lines:
        text = re.sub(r"\s+", " ", entry["text"]).strip()
        if not text:
            continue
        # Remove isolated punctuation/symbols, not letters or numbers.
        if all(unicodedata.category(c)[0] in {"P", "S", "Z"}
               for c in text):
            continue
        # Remove obvious screenshot weather widgets, not arbitrary dates.
        if re.fullmatch(r"\d{1,3}\s*°?\s*[℉℃](?:\s+(?:partly sunny|sunny|cloudy|clear|rainy))?", text, re.I):
            continue
        cleaned.append({**entry, "text": text})
    return cleaned


def spatial_rows(lines):
    """Group vertically overlapping OCR boxes, never infer field/value relations."""
    positioned, other = [], []
    for entry in lines:
        try:
            xs, ys = zip(*entry["box"])
            positioned.append((min(xs), min(ys), max(xs), max(ys), entry["text"]))
        except (KeyError, TypeError, ValueError):
            other.append(entry["text"])
    rows = []
    for x1, y1, x2, y2, text in sorted(positioned, key=lambda r: ((r[1]+r[3])/2,r[0])):
        candidates = [(min(y2,r[1])-max(y1,r[0]), r) for r in rows
                      if min(y2,r[1])-max(y1,r[0]) >= .6*min(max(1,y2-y1),max(1,r[1]-r[0]))]
        if candidates:
            row = max(candidates,key=lambda t:t[0])[1]
            row[2].append((x1,text))
        else:
            rows.append([y1,y2,[(x1,text)]])
    return [" | ".join(t for _,t in sorted(r[2])) for r in rows] + other


def parse_dgm(raw):
    nodes, edges, warnings = {}, [], []
    kind = "unknown"
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("diagram "):
            kind = line.split()[1]
        elif line.startswith(("node ", "group ")):
            m = re.match(r'^(node|group)\s+(\S+)\s*(.*)$', line)
            if not m: continue
            tag, key, tail = m.groups()
            q = re.search(r'"((?:\\.|[^"\\])*)"', tail)
            typ = tail.split()[0] if tail and not tail.startswith('"') else tag
            label = q.group(1).replace(r"\n", " ") if q else f"{typ} ({key})"
            if key in nodes: warnings.append(f"Duplicate ID: {key}")
            nodes[key] = {"type":typ,"label":label,"raw":line}
        elif line.startswith("edge "):
            m = re.match(r'^edge\s+(\S+)\s+(\S+)(?:\s+(.*))?$',line)
            if not m: continue
            a,b,tail=m.groups(); tail=tail or ""
            q=re.search(r'"((?:\\.|[^"\\])*)"',tail)
            edges.append({"source":a,"target":b,"label":q.group(1).replace(r"\n"," ") if q else "", "attributes":tail,"raw":line})
    for e in edges:
        if e["source"] not in nodes or e["target"] not in nodes:
            warnings.append("Unresolved edge: "+e["raw"])
    return {"type":kind,"nodes":nodes,"edges":edges,"warnings":warnings}


def diagram_candidate(image_path):
    """Load or generate an unverified graph using the V2 cache."""
    exe = LLAMA_EXE
    model = TADPOLE_MODEL
    proj = TADPOLE_PROJECTOR
    if not exe or not model.is_file() or not proj.is_file():
        raise FileNotFoundError("Tadpole executable or models missing")
    key=hashlib.sha256(image_path.read_bytes()+str([(p.stat().st_size,p.stat().st_mtime_ns) for p in (exe,model,proj)]).encode()+b"1024-1225-1536-v2").hexdigest()
    path=CACHE_DIR/f"dgm-{key}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    cmd=[str(exe),"-m",str(model),"--mmproj",str(proj),"--image",str(image_path),"--jinja","-p","Convert this diagram to DGM.","--temp","0","-n","1536","-t",str(CPU_THREADS),"-ngl","0","--image-min-tokens","1024","--image-max-tokens","1225"]
    result=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=180,check=True)
    graph=parse_dgm(result.stdout)
    if not graph["nodes"]: raise ValueError("No DGM nodes produced")
    data={"raw":result.stdout,"graph":graph,"status":"REVIEW_REQUIRED"}
    save_json(path,data)
    return data


def md_inline(value):
    """Keep model output as literal, single-line Markdown text."""
    text = re.sub(r"\s+", " ", str(value)).strip()
    return re.sub(r"([\\`*_{}\[\]<>|])", r"\\\1", text)


def diagram_markdown(record):
    """Render candidate graph without treating graph validity as visual truth."""
    candidate = record.get("diagram_candidate") or {}
    # Reparse raw DGM so cached outputs use the current parser.
    graph = parse_dgm(candidate["raw"]) if candidate.get("raw") else candidate.get("graph", {})
    nodes = graph.get("nodes", {})
    edges = graph.get("edges", [])
    if not nodes:
        record["diagram_markdown_status"] = "OCR_ONLY"
        return ["*Diagram relationships unavailable; source verification required.*"]

    parts = [
        "",
        "**Diagram Structure**",
        "*Source: Automated visual extraction. Relationships are unverified; explicit document requirements take precedence.*",
        "",
        f"- Predicted diagram type: {md_inline(graph.get('type', 'unknown'))}",
        "",
        "**Predicted components:**",
    ]
    for key, node in nodes.items():
        parts.append(f"- {md_inline(key)}: {md_inline(node.get('label', key))} ({md_inline(node.get('type', 'unknown'))})")

    flows, annotations, unresolved = [], [], []
    for edge in edges:
        a, b = edge.get("source"), edge.get("target")
        if a not in nodes or b not in nodes:
            unresolved.append(edge)
            continue
        label = md_inline(edge.get("label", ""))
        left = f"{md_inline(nodes[a].get('label', a))} ({md_inline(a)})"
        right = f"{md_inline(nodes[b].get('label', b))} ({md_inline(b)})"
        # Do not interpret anchor links as process transitions.
        attrs = re.sub(r'"(?:\\.|[^"\\])*"', '', edge.get("attributes", ""))
        is_anchor = "anchor" in attrs.lower().split()
        suffix = f": {label}" if label else ""
        if is_anchor:
            annotations.append(f"- [UNVERIFIED ANNOTATION] {left} — {right}{suffix}")
        else:
            flows.append(f"- [UNVERIFIED] {left} → {right}{suffix}")

    if flows:
        parts.extend(["", "**Candidate directed connections (model output order):**", *flows])
    if annotations:
        parts.extend(["", "**Candidate annotation links (not workflow transitions):**", *annotations])
    if unresolved:
        parts.extend(["", f"*{len(unresolved)} unresolved connection(s) excluded; source verification required.*"])
    if graph.get("warnings"):
        parts.append(f"*Parser warnings: {len(graph['warnings'])}; source verification required.*")
    record["diagram_markdown_status"] = "REVIEW_REQUIRED"
    record["diagram_export_counts"] = {"nodes": len(nodes), "connections": len(flows), "annotations": len(annotations), "unresolved": len(unresolved)}
    return parts


def build_image_markdown(record):
    if record["skipped"]: return ""
    category=record["category"]
    lines=clean_ocr_lines(record["ocr_lines"])
    title={"DIAGRAM":"Diagram — OCR text (connections not verified)","TEXTUAL":"Screenshot / image — spatial OCR (same-row grouping)","UNKNOWN":"Image — OCR text (type uncertain)"}.get(category,"Image — OCR text")
    parts=[f"**{title}:**"]
    texts=spatial_rows(lines) if category=="TEXTUAL" else [r["text"] for r in lines]
    if texts:
        parts.extend("- "+t.replace("![",r"\![") for t in texts)
    else:
        parts.append("*No readable image text extracted; review required.*")
    if category=="DIAGRAM":
        parts.extend(diagram_markdown(record))
    return "\n".join(parts)


# ==========================================================
# 11. DOCLING CONVERTER
# ==========================================================

def create_converter():

    options = PdfPipelineOptions()

    options.artifacts_path = MODELS

    options.enable_remote_services = False
    options.allow_external_plugins = False

    options.accelerator_options = AcceleratorOptions(
        num_threads=CPU_THREADS,
        device=AcceleratorDevice.CPU,
    )

    options.do_ocr = True
    options.ocr_options = RapidOcrOptions(force_full_page_ocr=False)

    options.do_table_structure = True

    options.images_scale = IMAGE_SCALE
    options.generate_page_images = False
    options.generate_picture_images = True

    # No slow generative models
    options.do_picture_description = False
    options.do_picture_classification = False

    return DocumentConverter(
        allowed_formats=[
            InputFormat.PDF,
            InputFormat.DOCX,
        ],
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=options
            )
        },
    )


# ==========================================================
# 12. CUSTOM MARKDOWN SERIALIZER
# ==========================================================

def export_document(doc, document_output):

    records = []

    review_dir = document_output / "review_images"
    review_dir.mkdir(parents=True, exist_ok=True)

    class LocalPictureSerializer(
        MarkdownPictureSerializer
    ):

        def serialize(
            self,
            *,
            item,
            doc_serializer,
            doc,
            **kwargs,
        ):

            # Preserve original Docling caption
            # and default reading order.
            parent_result = super().serialize(
                item=item,
                doc_serializer=doc_serializer,
                doc=doc,
                **kwargs,
            )

            original_text = parent_result.text.strip()

            caption = item.caption_text(doc).strip()

            image_id = len(records) + 1

            print(
                f"  [IMAGE {image_id}] Processing...",
                flush=True,
            )

            try:

                image = item.get_image(doc)

                if image is None:

                    raise RuntimeError(
                        "Picture pixels unavailable"
                    )

                record = process_image(image)

                record["image_id"] = image_id
                record["caption"] = caption
                record["self_ref"] = item.self_ref


                print(
                    f"    Class: "
                    f"{record['predicted_class']} | "
                    f"Route: {record['category']} | "
                    f"OCR lines: "
                    f"{len(record['ocr_lines'])} | "
                    f"Cached: {record['cached']}",
                    flush=True,
                )

                if DIAGRAMS and record["category"] == "DIAGRAM":
                    try:
                        image_path = review_dir / f"image_{image_id:04d}.png"
                        image.save(image_path)
                        record["diagram_candidate"] = diagram_candidate(image_path)
                    except Exception as exc:
                        record["diagram_error"] = str(exc)
                        print(f"    [DIAGRAM REVIEW] {exc}", flush=True)

                image_text = build_image_markdown(
                    record
                )

                parts = []

                # Keep the caption, without duplicating it
                if original_text:
                    parts.append(original_text)

                elif caption:
                    parts.append(
                        f"**Image Name:** {caption}"
                    )

                if image_text:
                    parts.append(image_text)

                text = "\n\n".join(parts)
                records.append(record)

            except Exception as error:

                print(
                    f"    [IMAGE ERROR] {error}",
                    flush=True,
                )

                records.append({
                    "image_id": image_id,
                    "caption": caption,
                    "category": "ERROR",
                    "error": str(error),
                })

                parts = []

                if original_text:
                    parts.append(original_text)

                elif caption:
                    parts.append(
                        f"**Image Name:** {caption}"
                    )

                parts.append(
                    "*Image content could not be "
                    "extracted. Review required.*"
                )

                text = "\n\n".join(parts)

            return create_ser_result(
                text=text,
                span_source=item,
            )

    serializer = MarkdownDocSerializer(
        doc=doc,
        picture_serializer=LocalPictureSerializer(),
        params=MarkdownParams(
            image_mode=ImageRefMode.PLACEHOLDER,
            image_placeholder="",
        ),
    )

    markdown = serializer.serialize().text

    return markdown, records


# ==========================================================
# 13. SAVE JSON
# ==========================================================

def save_json(path, data):

    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    temp.replace(path)


# ==========================================================
# 14. CONVERT ONE DOCUMENT
# ==========================================================

def output_path(source):
    return OUTPUT_DIR / source.relative_to(INPUT_DIR).with_suffix(".md")


def output_key(path):
    return str(path.relative_to(OUTPUT_DIR)).replace("\\", "/").casefold()


def write_markdown(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def valid_entry(entry, path):
    return (entry.get("complete") and path.is_file()
            and entry.get("markdown_hash") == file_hash(path))


def commit_state(key, summary, path, complete):
    STATE[key] = {"summary": summary, "output": str(path.relative_to(OUTPUT_DIR)),
                  "markdown_hash": file_hash(path), "complete": complete}
    save_json(STATE_PATH, STATE)


def convert_document(converter, source):
    start = time.perf_counter()
    relative = source.relative_to(INPUT_DIR)
    key = relative.as_posix()
    md_path = output_path(source)
    source_hash = file_hash(source)
    old = STATE.get(key, {})
    if SKIP_EXISTING and old.get("summary", {}).get("source_hash") == source_hash and valid_entry(old, md_path):
        print("  [SKIP] Already converted.", flush=True)
        return {**old["summary"], "status": "SKIPPED", "seconds": 0,
                "docling_seconds": 0, "export_seconds": 0}
    cache_key = (source_hash, source.suffix.lower())
    previous = DOC_CACHE.get(cache_key)
    if previous and previous != key:
        entry = STATE[previous]
        previous_md = OUTPUT_DIR / entry["output"]
        if valid_entry(entry, previous_md):
            write_markdown(md_path, previous_md.read_text(encoding="utf-8"))
            summary = {**entry["summary"], "source": str(relative),
                       "markdown_name": md_path.name, "source_hash": source_hash,
                       "status": "DUPLICATE_REUSED", "seconds": round(time.perf_counter()-start,2),
                       "docling_seconds": 0, "export_seconds": 0, "duplicate_of": previous}
            commit_state(key, summary, md_path, True)
            return summary
    print("  [DOCLING] Converting...", flush=True)
    t = time.perf_counter()
    result = converter.convert(source)
    docling_seconds = time.perf_counter()-t
    status = str(getattr(result.status, "value", result.status)).lower()
    if status not in {"success", "partial_success"}:
        raise RuntimeError(f"Docling conversion status: {status}")
    t = time.perf_counter()
    # Diagram PNGs exist only during inference; cache keys remain unchanged.
    with tempfile.TemporaryDirectory(prefix="diagram-", dir=STATE_DIR) as temp:
        markdown, records = export_document(result.document, Path(temp))
    export_seconds = time.perf_counter()-t
    review = sum(r["category"] in {"DIAGRAM", "UNKNOWN", "ERROR"} or
                 (not r.get("ocr_lines") and not r.get("skipped")) for r in records)
    complete = status == "success" and not any(r["category"] == "ERROR" or r.get("diagram_error") for r in records)
    summary = {"source": str(relative), "source_hash": source_hash,
               "markdown_name": md_path.name, "status": status if complete else "PARTIAL_REVIEW",
               "docling_seconds": round(docling_seconds,2), "export_seconds": round(export_seconds,2),
               "pictures": len(records), "diagrams": sum(r["category"] == "DIAGRAM" for r in records),
               "review_required": review,
               "diagram_candidates_exported": sum(r.get("diagram_markdown_status") == "REVIEW_REQUIRED" for r in records),
               "diagram_connections_exported": sum(r.get("diagram_export_counts", {}).get("connections",0) for r in records),
               "diagram_unresolved_edges": sum(r.get("diagram_export_counts", {}).get("unresolved",0) for r in records),
               "cached_images": sum(bool(r.get("cached")) for r in records),
               "seconds": round(time.perf_counter()-start,2)}
    if not complete:
        print("  [REVIEW] Partial result saved; will retry on next run.", flush=True)
    write_markdown(md_path, markdown)
    commit_state(key, summary, md_path, complete)
    if complete:
        DOC_CACHE[cache_key] = key
    print(f"  [DONE] {summary['seconds']:.2f}s", flush=True)
    return summary


# ==========================================================
# 15. BATCH PROCESSING
# ==========================================================

def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    global DIAGRAMS, INPUT_DIR, OUTPUT_DIR, STATE_DIR, CACHE_DIR, MODELS, CLASSIFIER_PATH, STATE, STATE_PATH, CPU_THREADS, LLAMA_EXE, TADPOLE_MODEL, TADPOLE_PROJECTOR, CONFIG_KEY,OCR_PATH
    parser=argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=BASE/"input")
    parser.add_argument("--output", type=Path, default=BASE/"output")
    parser.add_argument("--work", type=Path, default=BASE/".work")
    parser.add_argument("--models", type=Path, default=BASE/"models")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--llama-exe", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--projector", type=Path)
    parser.add_argument("--limit",type=int,default=0,help="0 means all files")
    parser.add_argument("--diagrams", action=argparse.BooleanOptionalAction, default=True)
    args=parser.parse_args()
    if args.limit < 0: parser.error("limit must be nonnegative")
    DIAGRAMS=args.diagrams
    INPUT_DIR = args.input.resolve()
    OUTPUT_DIR = args.output.resolve()
    
    STATE_DIR = args.work.resolve()
    MODELS = args.models.resolve()
    
    CLASSIFIER_PATH = MODELS / "figure-classifier"
    OCR_PATH = MODELS / "RapidOcr"
    
    CPU_THREADS = args.threads
    if CPU_THREADS < 1: parser.error("threads must be positive")
    if not INPUT_DIR.is_dir(): parser.error("input directory does not exist")
    if OUTPUT_DIR == INPUT_DIR or OUTPUT_DIR.is_relative_to(INPUT_DIR) or INPUT_DIR.is_relative_to(OUTPUT_DIR):
        parser.error("input and output must be separate directories")
    LLAMA_EXE=args.llama_exe.resolve() if args.llama_exe else next(iter(sorted((BASE/"llama").rglob("llama-mtmd-cli.exe" if os.name=="nt" else "llama-mtmd-cli"))),None)
    TADPOLE_MODEL=(args.model or MODELS/"tadpole-0.8b-Q4_K_M.gguf").resolve()
    TADPOLE_PROJECTOR=(args.projector or MODELS/"mmproj-tadpole-0.8b-f16.gguf").resolve()
    if DIAGRAMS and not all(p and p.is_file() for p in (LLAMA_EXE,TADPOLE_MODEL,TADPOLE_PROJECTOR)):
        parser.error("diagram mode requires llama executable, model and projector; see README or use --no-diagrams")
    # State namespace is specific to the input/output roots and settings.
    from importlib.metadata import version
    signature = json.dumps([str(INPUT_DIR),str(OUTPUT_DIR),str(MODELS),DIAGRAMS,IMAGE_SCALE,CPU_THREADS, version("docling"),version("rapidocr"),version("transformers"), [(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in (LLAMA_EXE,TADPOLE_MODEL,TADPOLE_PROJECTOR) if DIAGRAMS and p]],sort_keys=True)
    config_id=hashlib.sha256(signature.encode()).hexdigest()[:16]
    CONFIG_KEY="generic-v1-"+config_id
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    STATE_DIR=STATE_DIR/config_id
    STATE_DIR.mkdir(parents=True,exist_ok=True)
    CACHE_DIR=STATE_DIR/"image_cache"; CACHE_DIR.mkdir(exist_ok=True)
    STATE_PATH=STATE_DIR/"state.json"
    STATE=json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.is_file() else {}
    DOC_CACHE.clear()
    for key, entry in STATE.items():
        r=entry["summary"]
        if valid_entry(entry, OUTPUT_DIR/entry["output"]):
            DOC_CACHE[(r["source_hash"],Path(key).suffix.lower())]=key
    files = sorted([
        path
        for path in INPUT_DIR.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower() in {
                ".pdf",
                ".docx",
            }
            and not path.name.startswith("~$")
        )
    ])

    if args.limit:
        files = files[:args.limit]

    if not files:

        raise RuntimeError(
            f"No PDF or DOCX files in {INPUT_DIR}"
        )

    # Fail before conversion rather than silently overwriting same-stem files.
    owners = {output_key(OUTPUT_DIR / entry["output"]): key for key, entry in STATE.items()}
    for source in files:
        key = source.relative_to(INPUT_DIR).as_posix()
        path = output_path(source)
        out_key = output_key(path)
        owner = owners.get(out_key)
        if owner is not None and owner != key:
            raise RuntimeError(f"Markdown filename collision: {owner} / {key}")
        if path.exists() and owner is None:
            raise RuntimeError(f"Untracked output exists; refusing overwrite: {path}")
        owners[out_key] = key

    load_models()
    converter = create_converter()

    batch_results = []

    start = time.perf_counter()

    print("\n" + "=" * 60)
    print("OFFLINE DOCUMENT CONVERSION")
    print("=" * 60)

    print(f"Documents: {len(files)}")
    print("Device: CPU")
    print(f"Tadpole candidates in Markdown: {DIAGRAMS}")

    for index, source in enumerate(files, 1):

        print("\n" + "=" * 60)

        print(
            f"[{index}/{len(files)}] "
            f"{source.name}",
            flush=True,
        )

        try:

            summary = convert_document(
                converter,
                source,
            )

        except Exception as error:

            print(
                f"[DOCUMENT ERROR] {error}",
                flush=True,
            )

            traceback.print_exc()

            summary = {
                "source": str(
                    source.relative_to(INPUT_DIR)
                ),
                "status": "ERROR",
                "error": str(error),
            }

        batch_results.append(summary)

        # One rolling batch summary outside the Markdown delivery tree.
        save_json(STATE_DIR / "batch.json", batch_results)

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 60)
    print("BATCH SUMMARY")
    print("=" * 60)

    for item in batch_results:

        print(
            f"{item['source']} | "
            f"{item['status']} | "
            f"{item.get('seconds', 0)}s"
        )

    print(f"\nTotal time: {elapsed:.2f}s")
    print(f"Unique images cached: {len(IMAGE_CACHE)}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"State and batch summary: {STATE_DIR}")
    print("=" * 60)
    if any(r["status"] in {"ERROR", "PARTIAL_REVIEW"} for r in batch_results):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
