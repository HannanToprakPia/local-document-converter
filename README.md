[README.md](https://github.com/user-attachments/files/35617960/README.md)
# Local Document Converter

CPU-oriented PDF/DOCX to Markdown conversion with local OCR, figure classification and optional diagram extraction. Designed for technical-document knowledge bases, without sending documents to external vision APIs.

## Pipeline

```mermaid
flowchart TD
    A[PDF or DOCX] --> B[Docling]
    B --> C[Text and native tables]
    B --> D[Extracted figures]
    D --> E[Figure classifier]
    E --> F[Screenshot or unknown: RapidOCR]
    E --> G[Diagram: RapidOCR and Tadpole]
    E --> H[High-confidence logo: skip]
    C --> I[Markdown serializer]
    F --> I
    G --> I
    H --> I
```

- [Docling](https://github.com/docling-project/docling): layout, text, tables and figure extraction.
- [DocumentFigureClassifier](https://huggingface.co/docling-project/DocumentFigureClassifier): route figures by type.
- [RapidOCR](https://github.com/RapidAI/RapidOCR) and [ONNX Runtime](https://github.com/microsoft/onnxruntime): recognize text with bounding boxes; group screenshot text by row.
- [Tadpole / Diagram-OCR](https://github.com/GhoshSrinjoy/Diagram-OCR) and [GGUF weights](https://huggingface.co/Srinjoy99/tadpole-0.8b-GGUF): predict diagram nodes and edges in DGM format.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): local quantized multimodal inference.

## 1. Install (Windows PowerShell, Python 3.12)

From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The dependency list is not an exact lock of the original environment. After confirming a successful smoke test, capture the resolved versions with `python -m pip freeze > requirements-lock.txt`. For exact reproduction, use a lock exported from the original working environment if available.

## 2. Download models (online setup only)

```powershell
python setup_models.py
```

This downloads Docling layout/table/OCR artifacts, warms the standalone RapidOCR model cache, and downloads the figure classifier and Tadpole files. For OCR-only mode, use `python setup_models.py --no-diagrams`.

Download the appropriate CPU build from [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases), extract the executable and its accompanying libraries into `llama/`. The earlier Windows experiments used build b12359; use a compatible release supporting `llama-mtmd-cli` and its image-token options. Check the executable with `--version` and `--help`. Do not use an Ubuntu/CUDA archive on Windows CPU.

Expected layout:

```text
local-document-converter/
  README.md
  requirements.txt
  setup_models.py
  convert_documents.py
  test_converter.py
  .gitignore
  models/
    figure-classifier/
    RapidOcr/             # created by Docling model download
    tadpole-0.8b-Q4_K_M.gguf
    mmproj-tadpole-0.8b-f16.gguf
    ...                   # other Docling artifacts
  llama/
    llama-mtmd-cli.exe
    ...                   # DLLs from same release
  input/
  output/
  .work/
```

## 3. Offline smoke test and batch conversion

Create `input/` and place a small representative PDF or DOCX in it. Disconnect from the network or enforce an outbound network restriction before running confidential documents. The converter sets Hugging Face/Transformers offline flags and disables Docling remote services and external plugins. These flags are not a general network firewall. RapidOCR must already have its checkpoints locally.

```powershell
python -m unittest -v test_converter
python -u convert_documents.py --limit 1
python -u convert_documents.py --limit 0
```

For another project's documents:

```powershell
python -u convert_documents.py --input 'C:\data\documents' --output 'C:\data\markdown' --threads 8 --limit 5
```

Use a separate output folder when changing conversion settings. To reuse your existing model directory or llama installation:

```powershell
python -u convert_documents.py --models 'C:\dev\docling-test\models' `
  --llama-exe 'C:\dev\tadpole-test\llama\llama-mtmd-cli.exe' `
  --model 'C:\dev\tadpole-test\models\tadpole-0.8b-Q4_K_M.gguf' `
  --projector 'C:\dev\tadpole-test\models\mmproj-tadpole-0.8b-f16.gguf' --limit 1
```

Adjust executable paths to the actual extracted location. For no VLM inference:

```powershell
python -u convert_documents.py --no-diagrams --output output_ocr --limit 1
```

## 4. Standalone diagram test

```powershell
.\llama\llama-mtmd-cli.exe `
  -m .\models\tadpole-0.8b-Q4_K_M.gguf `
  --mmproj .\models\mmproj-tadpole-0.8b-f16.gguf `
  --image .\diagram.png --jinja `
  -p 'Convert this diagram to DGM.' --temp 0 -n 1536 -t 8 -ngl 0 `
  --image-min-tokens 1024 --image-max-tokens 1225
```

Example (synthetic, not a benchmark result):

```text
diagram flowchart
node n1 process "Client"
node n2 process "API Gateway"
edge n1 n2 "Request"
```

The converter turns this into a candidate relationship, marked `[UNVERIFIED]`, with OCR evidence kept separately. Annotation links are separated; edges with unknown nodes are excluded.

## 5. Outputs and resume

The converter recursively processes `.pdf` and `.docx`, preserving relative directories and filename stems in the output. The output contains Markdown only. It refuses collisions, including PDF/DOCX with the same filename stem in one directory. State, batch summaries and image caches stay under `.work/`, outside the delivery tree. Rerun the same command to skip complete unchanged documents; partial documents are retried. A 180-second timeout applies to each Tadpole invocation, not to an entire document. Avoid concurrent runs targeting the same output. If interrupted between Markdown writing and state commit, an untracked-output error may require moving that particular Markdown file aside before resuming.

## 6. Limitations and data handling

- OCR, figure classification, node labels and arrow directions can be incorrect. Diagram predictions are not verified requirements. Prefer explicit source text over conflicting predicted edges.
- Original raster images are not included in Markdown; only extracted text and predicted structure are included. Raster table extraction is OCR, not guaranteed cell reconstruction.
- Some DOCX DrawingML objects may require LibreOffice; it is optional and not bundled. Scans and complex tables need manual checks.
- Local processing does not anonymize personal or confidential data. Markdown, logs and caches can contain sensitive material. Do not commit any real input, output, model cache or credential to GitHub.
- Generic conversion does not perform Jira download, revision selection or KB upload; those are project-specific workflows and are deliberately separate.
- The original CR project processed 949 source documents with 946 technically complete conversions (reported by its state). That is a conversion completion rate, not measured semantic accuracy. 661 documents were subsequently uploaded by the project operator. This generalized package has syntax and lightweight unit tests, not a new end-to-end Windows model benchmark.

## Troubleshooting

- `onnxruntime is not installed`: install the requirements in the activated environment.
- Missing Docling artifacts: rerun the setup while online and verify the `--models` directory.
- RapidOCR empty result: the region may contain no readable text. Review important figures.
- Missing llama executable/projector: verify both files and the release's library dependencies.
- If a new dependency release changes the Docling serializer API, reproduce with the original environment's pinned versions rather than silently changing the parser.

Review upstream licenses and your organization's repository sharing policy before publishing. Model weights and binaries are downloaded separately, not redistributed in this repository.
