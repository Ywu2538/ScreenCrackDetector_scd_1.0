import argparse
import re
from pathlib import Path


def _set_default_font(document, font_name="微软雅黑", font_size_pt=11):
    style = document.styles["Normal"]
    font = style.font
    font.name = font_name
    try:
        font.size = int(font_size_pt)
    except Exception:
        pass
    try:
        font.size = None
    except Exception:
        pass


def _inline_cleanup(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    text = text.replace("`", "")
    return text


def convert_md_to_docx(md_path: Path, docx_path: Path):
    try:
        from docx import Document
        from docx.shared import Pt
    except Exception as e:
        raise SystemExit(
            "Missing dependency python-docx. Install with: python -m pip install python-docx"
        ) from e

    md_text = md_path.read_text(encoding="utf-8")
    lines = md_text.splitlines()

    document = Document()
    _set_default_font(document)

    in_code_block = False
    code_lines = []

    for raw in lines:
        line = raw.rstrip("\n")

        if line.strip().startswith("```"):
            if in_code_block:
                p = document.add_paragraph()
                run = p.add_run("\n".join(code_lines))
                run.font.name = "Consolas"
                run.font.size = Pt(10)
                in_code_block = False
                code_lines = []
            else:
                in_code_block = True
                code_lines = []
            continue

        if in_code_block:
            code_lines.append(line)
            continue

        if not line.strip():
            document.add_paragraph("")
            continue

        if line.startswith("### "):
            document.add_heading(_inline_cleanup(line[4:].strip()), level=3)
            continue
        if line.startswith("## "):
            document.add_heading(_inline_cleanup(line[3:].strip()), level=2)
            continue
        if line.startswith("# "):
            document.add_heading(_inline_cleanup(line[2:].strip()), level=1)
            continue

        if line.startswith("- "):
            document.add_paragraph(_inline_cleanup(line[2:].strip()), style="List Bullet")
            continue

        document.add_paragraph(_inline_cleanup(line))

    if in_code_block and code_lines:
        p = document.add_paragraph()
        run = p.add_run("\n".join(code_lines))
        run.font.name = "Consolas"
        run.font.size = Pt(10)

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(docx_path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    md_path = Path(args.input)
    docx_path = Path(args.output)

    if not md_path.exists():
        raise SystemExit(f"Input not found: {md_path}")

    convert_md_to_docx(md_path, docx_path)
    print(f"Wrote: {docx_path}")


if __name__ == "__main__":
    main()

