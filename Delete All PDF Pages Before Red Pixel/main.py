#!/usr/bin/env python3
# pip install pymupdf numpy
import argparse
import fitz  # PyMuPDF
import numpy as np
from pathlib import Path

def page_has_red(pix, r_thresh=180, dominance=60):
    """
    Return True if the rasterized page contains any 'red' pixel.
    'Red' := R >= r_thresh and R exceeds G and B by at least `dominance`.
    """
    # pix.samples is bytes, layout: [RGB] or [RGBA] (pix.n = channels)
    arr = np.frombuffer(pix.samples, dtype=np.uint8)
    arr = arr.reshape(pix.h, pix.w, pix.n)
    rgb = arr[..., :3]  # drop alpha if present
    R = rgb[..., 0].astype(np.int16)
    G = rgb[..., 1].astype(np.int16)
    B = rgb[..., 2].astype(np.int16)
    mask = (R >= r_thresh) & ((R - G) >= dominance) & ((R - B) >= dominance)
    return bool(mask.any())

def find_first_red_page(doc, dpi=72, r_thresh=180, dominance=60, max_pages=None):
    """
    Rasterize pages one by one; return index of first page with red, or None.
    """
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    n = len(doc) if max_pages is None else min(len(doc), max_pages)
    for i in range(n):
        page = doc[i]
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB, alpha=False)
        if page_has_red(pix, r_thresh, dominance):
            return i
    return None

def main():
    ap = argparse.ArgumentParser(description="Trim all pages before the first page that contains red pixels.")
    ap.add_argument("input_pdf", help="Path to input PDF")
    ap.add_argument("output_pdf", nargs="?", help="Path to output PDF (default: <input>_trimmed.pdf)")
    ap.add_argument("--dpi", type=int, default=72, help="Rasterization DPI (higher = slower but more accurate). Default 72.")
    ap.add_argument("--r-thresh", type=int, default=180, help="Minimum red channel value to count as red. Default 180.")
    ap.add_argument("--dominance", type=int, default=60, help="How much R must exceed G and B. Default 60.")
    ap.add_argument("--max-pages", type=int, default=None, help="Optional limit if you only want to scan first N pages.")
    args = ap.parse_args()

    in_path = Path(args.input_pdf)
    if not in_path.exists():
        raise SystemExit(f"Input not found: {in_path}")

    out_path = Path(args.output_pdf) if args.output_pdf else in_path.with_name(in_path.stem + "_trimmed.pdf")

    with fitz.open(in_path) as doc:
        idx = find_first_red_page(
            doc, dpi=args.dpi, r_thresh=args.r_thresh, dominance=args.dominance, max_pages=args.max_pages
        )
        if idx is None:
            print("No red page found. No output written.")
            return

        # Write pages from idx .. end into a new PDF
        new_doc = fitz.open()
        new_doc.insert_pdf(doc, from_page=idx, to_page=len(doc) - 1)
        new_doc.save(out_path)
        new_doc.close()
        print(f"Found red on page {idx+1} (0-based index {idx}). Wrote trimmed PDF to: {out_path}")

if __name__ == "__main__":
    main()
