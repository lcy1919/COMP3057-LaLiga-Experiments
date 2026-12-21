"""Build the report PDF from ../3_Project_Report/report_source.html with LibreOffice (headless).

    .venv/Scripts/python tools/build_report.py

Figures come from tools/report_figures.py. Images are inlined as data URIs for the conversion (headless
LibreOffice does not load linked images from an HTML file). Writes ../3_Project_Report/COMP3057_Report.pdf and prints
the page count (the course asks for 3-6 pages).
"""
import base64, re, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT.parent / '3_Project_Report'
SOFFICE = shutil.which('soffice') or r'C:\Program Files\LibreOffice\program\soffice.exe'

def main():
    html = (REPORT / 'report_source.html').read_text(encoding='utf-8')
    html = re.sub(r'src="(figures/[^"]+)"', lambda m: 'src="data:image/png;base64,'
                  + base64.b64encode((REPORT / m.group(1)).read_bytes()).decode() + '"', html)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / 'COMP3057_Report.html'
        src.write_text(html, encoding='utf-8')
        subprocess.run([SOFFICE, '--headless', '--convert-to', 'pdf:writer_web_pdf_Export', '--outdir', tmp, str(src)],
                       check=True, capture_output=True)
        shutil.copy2(Path(tmp) / 'COMP3057_Report.pdf', REPORT / 'COMP3057_Report.pdf')
    pages = len(re.findall(rb'/Type\s*/Page[^s]', (REPORT / 'COMP3057_Report.pdf').read_bytes()))
    print(f'wrote 3_Project_Report/COMP3057_Report.pdf, {pages} pages' + ('' if 3 <= pages <= 6 else '  <-- outside 3-6 pages'))

if __name__ == '__main__':
    sys.exit(main())
