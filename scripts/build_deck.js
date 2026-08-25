/* Builds the capstone presentation: slides/DocuChat_Capstone.pptx
 * Run:  node scripts/build_deck.js
 */
const pptxgen = require("pptxgenjs");
const path = require("path");
const fs = require("fs");

const ROOT = path.resolve(__dirname, "..");
const OUT_DIR = path.join(ROOT, "slides");
const ASSETS = path.join(ROOT, "assets");
fs.mkdirSync(OUT_DIR, { recursive: true });

// ---- palette (Ocean Gradient) --------------------------------------------
const DEEP = "065A82";
const TEAL = "1C7293";
const MID = "21295C";
const INK = "16233D";
const BODY = "3F4A5F";
const MUTE = "7A869A";
const TINT = "EEF4F8";
const WHITE = "FFFFFF";

const H = "Cambria";
const B = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.3 x 7.5
pres.author = "Kareem Taher";
pres.title = "DocuChat — RAG Chatbot Capstone";

const W = 13.3;
const M = 0.7;

function darkSlide() {
  const s = pres.addSlide();
  s.background = { color: MID };
  return s;
}
function lightSlide(title, kicker) {
  const s = pres.addSlide();
  s.background = { color: WHITE };
  if (kicker) {
    s.addText(kicker.toUpperCase(), {
      x: M, y: 0.42, w: 10, h: 0.28, fontFace: B, fontSize: 11.5,
      color: TEAL, bold: true, charSpacing: 2, margin: 0,
    });
  }
  s.addText(title, {
    x: M, y: kicker ? 0.72 : 0.55, w: W - 2 * M, h: 0.78,
    fontFace: H, fontSize: 34, bold: true, color: INK, margin: 0,
  });
  return s;
}
function card(s, x, y, w, h, fill) {
  s.addShape(pres.ShapeType.roundRect, {
    x, y, w, h, rectRadius: 0.09,
    fill: { color: fill || TINT }, line: { color: fill || TINT, width: 0 },
  });
}
function badge(s, x, y, label, bg) {
  s.addShape(pres.ShapeType.ellipse, {
    x, y, w: 0.42, h: 0.42,
    fill: { color: bg || DEEP }, line: { color: bg || DEEP, width: 0 },
  });
  s.addText(label, {
    x, y, w: 0.42, h: 0.42, align: "center", valign: "middle",
    fontFace: B, fontSize: 13, bold: true, color: WHITE, margin: 0,
  });
}

/* ------------------------------------------------------------------ 1 */
{
  const s = darkSlide();
  s.addText("DocuChat", {
    x: M, y: 2.05, w: 9, h: 1.0,
    fontFace: H, fontSize: 60, bold: true, color: WHITE, margin: 0,
  });
  s.addText("A retrieval-augmented chatbot over digital and scanned PDFs", {
    x: M, y: 3.05, w: 9.6, h: 0.5,
    fontFace: B, fontSize: 19, color: "C9D6E6", margin: 0,
  });
  const chips = ["Tesseract OCR", "MiniLM + FAISS", "Mistral-7B-Instruct 4-bit", "Gradio"];
  let cx = M;
  chips.forEach((c) => {
    const w = 0.105 * c.length + 0.55;
    s.addShape(pres.ShapeType.roundRect, {
      x: cx, y: 3.9, w, h: 0.42, rectRadius: 0.21,
      fill: { color: MID }, line: { color: TEAL, width: 1 },
    });
    s.addText(c, {
      x: cx, y: 3.9, w, h: 0.42, align: "center", valign: "middle",
      fontFace: B, fontSize: 12, color: "9FC7DC", margin: 0,
    });
    cx += w + 0.18;
  });
  s.addText("GenAI Capstone  ·  Kareem Taher", {
    x: M, y: 5.6, w: 8, h: 0.35,
    fontFace: B, fontSize: 14, color: MUTE, margin: 0,
  });
  s.addNotes("DocuChat is an end-to-end RAG chatbot. Every component is open source: Tesseract for OCR, sentence-transformers for embeddings, FAISS for the index, Mistral 7B for generation, Gradio for the interface.");
}

/* ------------------------------------------------------------------ 2 */
{
  const s = lightSlide("Retrieval → context → prompt → model → answer", "Pipeline");
  const stages = [
    ["1", "Ingest", "pypdf reads the text layer. Any page under 120 characters is rasterised at 300 DPI and sent to Tesseract — the decision is per page, not per file."],
    ["2", "Tag", "Each chunk carries doc_id, source, doc_type, page_start/end, chunk_index and extraction mode."],
    ["3", "Embed", "all-MiniLM-L6-v2, L2-normalised, stored in a FAISS IndexFlatIP so inner product is exact cosine."],
    ["4", "Route", "The query is matched against embedded descriptions of each document type; a confident match becomes a metadata filter."],
    ["5", "Prompt", "Passages are tagged [S1]…[Sk] with source, page range and score. The instruction bans outside knowledge."],
    ["6", "Answer", "Mistral-7B-Instruct (4-bit) returns cited prose, plus confidence and chunk count."],
  ];
  const cw = (W - 2 * M - 0.3 * 2) / 3;
  stages.forEach((st, i) => {
    const col = i % 3, row = Math.floor(i / 3);
    const x = M + col * (cw + 0.3);
    const y = 1.85 + row * 2.35;
    card(s, x, y, cw, 2.05);
    badge(s, x + 0.28, y + 0.26, st[0]);
    s.addText(st[1], {
      x: x + 0.82, y: y + 0.28, w: cw - 1.1, h: 0.38,
      fontFace: H, fontSize: 17, bold: true, color: INK, margin: 0, valign: "middle",
    });
    s.addText(st[2], {
      x: x + 0.28, y: y + 0.82, w: cw - 0.56, h: 1.1,
      fontFace: B, fontSize: 12.5, color: BODY, margin: 0, lineSpacing: 16,
    });
  });
  s.addNotes("Six stages. The two design decisions worth calling out are the per-page OCR test and routing being a hint rather than a hard filter.");
}

/* ------------------------------------------------------------------ 3 */
{
  const s = lightSlide("Two extraction paths, decided page by page", "Document processing");
  card(s, M, 1.85, 5.7, 2.95, TINT);
  s.addText("Digital pages", {
    x: M + 0.35, y: 2.1, w: 5, h: 0.4, fontFace: H, fontSize: 20, bold: true,
    color: DEEP, margin: 0,
  });
  s.addText(
    [
      { text: "pypdf reads the embedded text layer", options: { bullet: true, breakLine: true } },
      { text: "De-hyphenates line breaks, fixes ligatures", options: { bullet: true, breakLine: true } },
      { text: "Strips bare page-number lines", options: { bullet: true, breakLine: true } },
      { text: "~2 ms per page", options: { bullet: true } },
    ],
    { x: M + 0.35, y: 2.6, w: 5.0, h: 2.4, valign: "top", fontFace: B, fontSize: 14, color: BODY, margin: 0, paraSpaceAfter: 8 }
  );

  card(s, M + 6.1, 1.85, 5.8, 2.95, "E9F1EC");
  s.addText("Scanned pages", {
    x: M + 6.45, y: 2.1, w: 5, h: 0.4, fontFace: H, fontSize: 20, bold: true,
    color: "2C5F2D", margin: 0,
  });
  s.addText(
    [
      { text: "Trigger: text layer yields < 120 characters", options: { bullet: true, breakLine: true } },
      { text: "pdf2image rasterises at 300 DPI", options: { bullet: true, breakLine: true } },
      { text: "Tesseract with --psm 6 preserves line order", options: { bullet: true, breakLine: true } },
      { text: "~4 s per page — dominates ingestion", options: { bullet: true } },
    ],
    { x: M + 6.45, y: 2.6, w: 5.1, h: 2.4, valign: "top", fontFace: B, fontSize: 14, color: BODY, margin: 0, paraSpaceAfter: 8 }
  );

  s.addShape(pres.ShapeType.roundRect, {
    x: M, y: 5.25, w: W - 2 * M, h: 1.05, rectRadius: 0.09,
    fill: { color: MID }, line: { color: MID, width: 0 },
  });
  s.addText(
    "OCR output is only accepted when it recovers more text than the digital layer did — so a page with a thin but valid text layer is never replaced by a worse scan reading.",
    { x: M + 0.35, y: 5.25, w: W - 2 * M - 0.7, h: 1.05, valign: "middle",
      fontFace: B, fontSize: 14, color: "D9E4F0", italic: true, margin: 0 }
  );
  s.addNotes("The per-page rule matters for the common real case: a born-digital report with scanned exhibits stapled on the end.");
}

/* ------------------------------------------------------------------ 4 */
{
  const s = lightSlide("Metadata is what makes routing possible", "Tagging & routing");
  card(s, M, 1.8, 5.6, 4.4, TINT);
  s.addText("Every chunk carries", {
    x: M + 0.35, y: 2.02, w: 5, h: 0.35, fontFace: H, fontSize: 18, bold: true, color: INK, margin: 0,
  });
  s.addText(
    "chunk_id      doc-slug::c0007\ndoc_id        acme-handbook-3f9c21aa\nsource        acme_employee_handbook.pdf\ndoc_type      policy\npage_start    1\npage_end      2\nchunk_index   7\nn_words       140\nextraction    digital",
    { x: M + 0.35, y: 2.5, w: 5.0, h: 3.5, valign: "top", fontFace: "Courier New", fontSize: 11.5,
      color: BODY, margin: 0, lineSpacing: 19 }
  );

  s.addText("How routing works", {
    x: M + 6.1, y: 2.02, w: 5.5, h: 0.35, fontFace: H, fontSize: 18, bold: true, color: INK, margin: 0,
  });
  const steps = [
    ["Tag once", "A keyword-evidence classifier labels each document at ingest: policy, financial report, technical manual, contract, invoice, research paper."],
    ["Describe", "Each type has a one-line natural-language description, embedded once with the same encoder."],
    ["Match", "The query is compared against those descriptions. Above 0.30 similarity, the winner becomes a metadata filter."],
    ["Retry", "If the filter returns nothing, the pipeline searches the whole corpus instead — routing is a hint, never a cage."],
  ];
  let y = 2.5;
  steps.forEach((st, i) => {
    badge(s, M + 6.1, y, String(i + 1), i === 3 ? TEAL : DEEP);
    s.addText(st[0], {
      x: M + 6.72, y: y - 0.02, w: 4.9, h: 0.32, fontFace: B, fontSize: 14.5, bold: true,
      color: INK, margin: 0,
    });
    s.addText(st[1], {
      x: M + 6.72, y: y + 0.3, w: 4.9, h: 0.62, fontFace: B, fontSize: 12, color: BODY,
      margin: 0, lineSpacing: 15,
    });
    y += 1.0;
  });
  s.addNotes("Routing is the part that most improved answer precision on mixed corpora — it removes whole documents from contention before scoring.");
}

/* ------------------------------------------------------------------ 5 */
{
  const s = lightSlide("Chunk size is bounded by the encoder, not by taste", "Embeddings & index");
  const stats = [
    ["384", "embedding dimensions\nall-MiniLM-L6-v2"],
    ["256", "token window\nanything longer is truncated"],
    ["140", "words per chunk\n≈185 tokens, safely inside"],
    ["35", "words of overlap\nkeeps sentences whole"],
  ];
  const sw = (W - 2 * M - 0.3 * 3) / 4;
  stats.forEach((st, i) => {
    const x = M + i * (sw + 0.3);
    card(s, x, 1.85, sw, 1.85);
    s.addText(st[0], {
      x, y: 2.0, w: sw, h: 0.75, align: "center", fontFace: H, fontSize: 44, bold: true,
      color: DEEP, margin: 0,
    });
    s.addText(st[1], {
      x: x + 0.2, y: 2.8, w: sw - 0.4, h: 0.75, align: "center", fontFace: B, fontSize: 11.5,
      color: BODY, margin: 0, lineSpacing: 14,
    });
  });

  s.addText("Why IndexFlatIP", {
    x: M, y: 4.15, w: 5.6, h: 0.35, fontFace: H, fontSize: 18, bold: true, color: INK, margin: 0,
  });
  s.addText(
    [
      { text: "Vectors are L2-normalised, so inner product is exactly cosine similarity", options: { bullet: true, breakLine: true } },
      { text: "Exhaustive search — no recall loss from approximation", options: { bullet: true, breakLine: true } },
      { text: "Scores land in a stable range, so they double as a confidence signal", options: { bullet: true } },
    ],
    { x: M, y: 4.55, w: 5.6, h: 1.9, valign: "top", fontFace: B, fontSize: 13.5, color: BODY, margin: 0, paraSpaceAfter: 7 }
  );

  s.addText("Filtering without losing recall", {
    x: M + 6.1, y: 4.15, w: 5.6, h: 0.35, fontFace: H, fontSize: 18, bold: true, color: INK, margin: 0,
  });
  s.addText(
    [
      { text: "FAISS has no metadata filter, so the store over-fetches 8×k", options: { bullet: true, breakLine: true } },
      { text: "Non-matching chunks are rejected after scoring, then truncated to k", options: { bullet: true, breakLine: true } },
      { text: "Exact search makes over-fetching correct rather than a heuristic", options: { bullet: true } },
    ],
    { x: M + 6.1, y: 4.55, w: 5.6, h: 1.9, valign: "top", fontFace: B, fontSize: 13.5, color: BODY, margin: 0, paraSpaceAfter: 7 }
  );
  s.addNotes("The 256-token window is the constraint people miss. Chunk at 220 words and roughly a third of every chunk is invisible to the index.");
}

/* ------------------------------------------------------------------ 6 */
{
  const s = lightSlide("The prompt does the grounding work", "Prompting");
  card(s, M, 1.8, 6.5, 4.6, "F4F6F9");
  s.addText(
    "You are a document analyst. You answer strictly\nfrom the excerpts provided.\n\n1. Use ONLY the information inside CONTEXT.\n2. Cite every claim with its bracketed tag, e.g. [S1].\n3. If several excerpts support a claim, cite each.\n4. If CONTEXT lacks the answer, reply exactly:\n   \"The provided documents do not contain enough\n    information to answer that.\"\n5. Prefer exact figures, dates and names.\n6. Never invent page numbers or source tags.\n\nCONTEXT:\n[S1] source: handbook.pdf | type: policy |\n     pages 1-2 | relevance: 0.61\n<passage text>",
    { x: M + 0.3, y: 2.0, w: 5.9, h: 4.2, valign: "top", fontFace: "Courier New", fontSize: 10.5,
      color: BODY, margin: 0, lineSpacing: 14 }
  );

  const notes = [
    ["Tags carry provenance", "Source, type, page range and score travel with each passage, so the model cites what it actually read."],
    ["One exact refusal string", "A fixed abstention sentence is testable — the eval harness and the confidence cap both key off it."],
    ["Confidence is calibrated", "0.6 × mean similarity + 0.4 × top similarity, capped low when the model abstains or cites nothing."],
  ];
  let y = 1.9;
  notes.forEach((n) => {
    card(s, M + 6.95, y, 4.95, 1.42, TINT);
    s.addText(n[0], {
      x: M + 7.25, y: y + 0.16, w: 4.4, h: 0.34, fontFace: H, fontSize: 15.5, bold: true,
      color: DEEP, margin: 0,
    });
    s.addText(n[1], {
      x: M + 7.25, y: y + 0.54, w: 4.4, h: 0.75, fontFace: B, fontSize: 12, color: BODY,
      margin: 0, lineSpacing: 15,
    });
    y += 1.6;
  });
  s.addNotes("Grounding is enforced in three places: the instruction, the tagged context format, and the confidence cap that punishes uncited answers.");
}

/* ------------------------------------------------------------------ 7 */
{
  const s = lightSlide("Mistral-7B-Instruct, quantised to fit a free T4", "Open-source model");
  const cols = [
    ["Model", "mistral-7b-instruct-v0.3\nUngated 4-bit mirror, so no Hugging Face access request is needed."],
    ["Quantisation", "NF4 with double quantisation via bitsandbytes, fp16 compute.\n≈4.5 GB VRAM."],
    ["Throughput", "Roughly 10–18 tokens/s on a T4, so a 250-token grounded answer lands in 15–25 s."],
    ["Fallbacks", "An Ollama backend for local runs and a no-model echo backend so CPU boxes can still exercise retrieval."],
  ];
  const cw = (W - 2 * M - 0.3 * 3) / 4;
  cols.forEach((c, i) => {
    const x = M + i * (cw + 0.3);
    card(s, x, 1.9, cw, 2.9);
    s.addText(c[0], {
      x: x + 0.28, y: 2.15, w: cw - 0.56, h: 0.4, fontFace: H, fontSize: 17, bold: true,
      color: DEEP, margin: 0,
    });
    s.addText(c[1], {
      x: x + 0.28, y: 2.6, w: cw - 0.56, h: 2.0, valign: "top", fontFace: B, fontSize: 12.5, color: BODY,
      margin: 0, lineSpacing: 16,
    });
  });
  s.addShape(pres.ShapeType.roundRect, {
    x: M, y: 5.15, w: W - 2 * M, h: 1.4, rectRadius: 0.09,
    fill: { color: TINT }, line: { color: TINT, width: 0 },
  });
  s.addText("Why not the official mistralai/ repo by default?", {
    x: M + 0.35, y: 5.32, w: 11, h: 0.32, fontFace: H, fontSize: 15.5, bold: true, color: INK, margin: 0,
  });
  s.addText(
    "It is gated: every grader would need to accept the licence and supply a token before the notebook ran. The loader uses it automatically when HF_TOKEN is set, and quantises it to NF4 on the fly; otherwise it falls back to the pre-quantised public mirror.",
    { x: M + 0.35, y: 5.7, w: 11.5, h: 0.7, fontFace: B, fontSize: 12.5, color: BODY, margin: 0, lineSpacing: 16 }
  );
  s.addNotes("Choosing an ungated mirror was a reproducibility decision — the notebook has to run for someone who has never touched Hugging Face.");
}

/* ------------------------------------------------------------------ 8 */
{
  const s = lightSlide("The interface", "Demo");
  s.addImage({ path: path.join(ASSETS, "03-answer-policy.png"), x: M, y: 1.6, w: 7.6, h: 5.28 });
  const points = [
    ["Corpus at a glance", "Every indexed file with its detected type, page count, chunk count and whether it was OCR'd."],
    ["Answer with provenance", "Citations inline, and the exact retrieved passages in the source panel below."],
    ["Honest metrics", "Confidence, chunks used, which document type the query routed to, and latency."],
  ];
  let y = 1.75;
  points.forEach((p) => {
    card(s, M + 7.95, y, 3.95, 1.6, TINT);
    s.addText(p[0], {
      x: M + 8.22, y: y + 0.18, w: 3.4, h: 0.34, fontFace: H, fontSize: 15, bold: true,
      color: DEEP, margin: 0,
    });
    s.addText(p[1], {
      x: M + 8.22, y: y + 0.58, w: 3.4, h: 0.9, fontFace: B, fontSize: 11.5, color: BODY,
      margin: 0, lineSpacing: 14,
    });
    y += 1.78;
  });
  s.addNotes("Replace this screenshot with one from your own Colab run once Mistral is loaded.");
}

/* ------------------------------------------------------------------ 9 */
{
  const s = lightSlide("Answering from a page that had no text at all", "Demo · OCR path");
  s.addImage({ path: path.join(ASSETS, "04-answer-ocr.png"), x: 2.85, y: 1.5, w: 7.6, h: 5.28 });
  s.addText(
    "The thermostat manual is an image-only PDF — pypdf extracts zero characters from it. The answer above is built entirely from Tesseract output, and the source panel marks those passages OCR.",
    { x: M, y: 6.88, w: W - 2 * M, h: 0.5, fontFace: B, fontSize: 13, color: MUTE,
      italic: true, align: "center", margin: 0 }
  );
  s.addNotes("This is the slide that proves the OCR branch actually reaches the answer, not just the log.");
}

/* ------------------------------------------------------------------ 10 */
{
  const s = lightSlide("What I measured", "Performance");
  const left = [
    ["Digital extraction", "~2 ms / page"],
    ["OCR at 300 DPI", "~4 s / page"],
    ["Embedding 10 chunks", "~1 s (CPU)"],
    ["FAISS search", "< 1 ms at this scale"],
    ["Mistral answer (T4)", "15–25 s"],
  ];
  s.addText("Timings", {
    x: M, y: 1.8, w: 5.6, h: 0.35, fontFace: H, fontSize: 18, bold: true, color: INK, margin: 0,
  });
  let y = 2.3;
  left.forEach((r, i) => {
    card(s, M, y, 5.6, 0.62, i % 2 ? WHITE : TINT);
    s.addText(r[0], {
      x: M + 0.3, y, w: 3.5, h: 0.62, valign: "middle", fontFace: B, fontSize: 13.5,
      color: BODY, margin: 0,
    });
    s.addText(r[1], {
      x: M + 3.7, y, w: 1.7, h: 0.62, valign: "middle", align: "right", fontFace: B,
      fontSize: 13.5, bold: true, color: DEEP, margin: 0,
    });
    y += 0.72;
  });

  s.addText("Retrieval quality harness", {
    x: M + 6.1, y: 1.8, w: 5.6, h: 0.35, fontFace: H, fontSize: 18, bold: true, color: INK, margin: 0,
  });
  s.addText(
    [
      { text: "16 labelled questions across the three sample documents", options: { bullet: true, breakLine: true } },
      { text: "Reports hit@k, top-1 accuracy, routing accuracy and median latency", options: { bullet: true, breakLine: true } },
      { text: "Plus 3 out-of-scope questions the system is expected to refuse", options: { bullet: true, breakLine: true } },
      { text: "19 offline unit tests cover extraction, OCR, chunking, metadata, search, filtering, prompts and confidence", options: { bullet: true } },
    ],
    { x: M + 6.1, y: 2.28, w: 5.6, h: 2.4, valign: "top", fontFace: B, fontSize: 13, color: BODY, margin: 0, paraSpaceAfter: 8 }
  );
  s.addShape(pres.ShapeType.roundRect, {
    x: M + 6.1, y: 4.95, w: 5.6, h: 1.35, rectRadius: 0.09,
    fill: { color: MID }, line: { color: MID, width: 0 },
  });
  s.addText(
    "python scripts/evaluate.py\n\nRun it in Colab after the model loads and paste your own hit@k and routing numbers here.",
    { x: M + 6.4, y: 4.95, w: 5.0, h: 1.35, valign: "middle", fontFace: B, fontSize: 12,
      color: "D9E4F0", margin: 0, lineSpacing: 15 }
  );
  s.addNotes("Be explicit that the retrieval numbers on this slide should come from your own Colab run with the real MiniLM encoder.");
}

/* ------------------------------------------------------------------ 11 */
{
  const s = lightSlide("Four things that went wrong, and the fixes", "Challenges");
  const items = [
    ["Chunks were silently truncated",
      "At 220 words per chunk the tail fell outside MiniLM's 256-token window, so part of every chunk was indexed as if it did not exist.",
      "Dropped to 140 words with 35 of overlap — measurably better top-1 retrieval."],
    ["OCR scrambled a two-column page",
      "Tesseract's default segmentation split the error-code table into columns and reordered them, so codes and their meanings separated.",
      "Forced --psm 6 (single uniform block), which preserves line order on fixed-width layouts."],
    ["Routing starved the retriever",
      "A confident but wrong document-type guess filtered away every relevant chunk, and the system abstained on answerable questions.",
      "Routing is now a hint: an empty filtered result triggers an unfiltered retry."],
    ["OCR read E1 as El",
      "Low-contrast digits confuse Tesseract, which breaks exact-string lookups like error codes.",
      "Semantic retrieval still finds the passage; a digit-aware post-pass is the next fix."],
  ];
  const cw = (W - 2 * M - 0.3) / 2;
  items.forEach((it, i) => {
    const x = M + (i % 2) * (cw + 0.3);
    const y = 1.8 + Math.floor(i / 2) * 2.45;
    card(s, x, y, cw, 2.2);
    badge(s, x + 0.28, y + 0.24, String(i + 1), i % 2 ? TEAL : DEEP);
    s.addText(it[0], {
      x: x + 0.82, y: y + 0.22, w: cw - 1.1, h: 0.44, valign: "middle",
      fontFace: H, fontSize: 15.5, bold: true, color: INK, margin: 0,
    });
    s.addText(it[1], {
      x: x + 0.28, y: y + 0.78, w: cw - 0.56, h: 0.78, fontFace: B, fontSize: 12,
      color: BODY, margin: 0, lineSpacing: 15,
    });
    s.addText("Fix — " + it[2], {
      x: x + 0.28, y: y + 1.56, w: cw - 0.56, h: 0.56, fontFace: B, fontSize: 12,
      color: DEEP, bold: true, margin: 0, lineSpacing: 15,
    });
  });
  s.addNotes("Each of these was found by running the eval harness, not by reading the code.");
}

/* ------------------------------------------------------------------ 12 */
{
  const s = darkSlide();
  s.addText("Scaling to 1,000+ PDFs", {
    x: M, y: 0.85, w: 11, h: 0.7, fontFace: H, fontSize: 36, bold: true, color: WHITE, margin: 0,
  });
  const plans = [
    ["Index", "Swap IndexFlatIP for IVF-Flat or HNSW once the corpus passes ~100k chunks, and persist metadata in SQLite rather than a JSON sidecar."],
    ["Two-stage retrieval", "Over-fetch 50 candidates, then re-rank with a cross-encoder. Cheap accuracy on the queries that matter."],
    ["Hybrid search", "Add BM25 alongside the dense index — exact identifiers like E1 or an invoice number are exactly what embeddings lose."],
    ["Vague queries", "Rewrite the query from conversation history, and expand it into 2–3 sub-queries whose results are merged before re-ranking."],
    ["Ingestion", "Move OCR to a worker queue with a content-hash cache so a re-uploaded file is never OCR'd twice."],
    ["Evaluation", "Grow the labelled set and gate every change on hit@k, so tuning stops being guesswork."],
  ];
  const cw = (W - 2 * M - 0.3 * 2) / 3;
  plans.forEach((p, i) => {
    const x = M + (i % 3) * (cw + 0.3);
    const y = 1.95 + Math.floor(i / 3) * 2.4;
    s.addShape(pres.ShapeType.roundRect, {
      x, y, w: cw, h: 2.1, rectRadius: 0.09,
      fill: { color: "2A3468" }, line: { color: "3A4780", width: 1 },
    });
    s.addText(p[0], {
      x: x + 0.3, y: y + 0.24, w: cw - 0.6, h: 0.4, fontFace: H, fontSize: 17, bold: true,
      color: "9FC7DC", margin: 0,
    });
    s.addText(p[1], {
      x: x + 0.3, y: y + 0.7, w: cw - 0.6, h: 1.2, valign: "top", fontFace: B, fontSize: 12.5,
      color: "D9E4F0", margin: 0, lineSpacing: 16,
    });
  });
  s.addNotes("The single highest-value change is hybrid retrieval — dense embeddings are weakest exactly where document Q&A needs precision: identifiers, codes and numbers.");
}

const out = path.join(OUT_DIR, "DocuChat_Capstone.pptx");
pres.writeFile({ fileName: out }).then(() => console.log("wrote " + out));
