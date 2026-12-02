"""Build and verify the SIVP submission archives from the current paper files."""

import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FINAL = ROOT / "finalization"
EPOCH = 1795305600  # 22 November 2026 00:00 UTC
STAMP = datetime.fromtimestamp(EPOCH, timezone.utc)
TEX_ENV = os.environ | {"SOURCE_DATE_EPOCH": str(EPOCH), "FORCE_SOURCE_DATE": "1", "TZ": "UTC"}
RESOURCES = dict(enumerate((
    "Historical same-block follow-up timings",
    "Historical same-block HPatches sequence comparisons",
    "Pixel-pair count distributions by exit position",
    "Optimized Full SSE group timings, descriptive intervals, and work",
    "Optimized Full SSE and DualMatch paired case medians",
    "Checkpoint stratum summaries",
    "Checkpoint case medians, read counts, and trace IDs",
), 1)) | {9: "Independent stereo and tied-fixture case medians, work and geometry diagnostics"}
SOURCE_FILES = (
    "main.tex", "main.bib", "evidence_values.tex", "confirmation_values.tex", "sn-jnl.cls", "sn-mathphys-num.bst",
    "appendix.sty", "cuted.sty", "threeparttable.sty", "wrapfig.sty",
    *(f"figures/Fig{i}.pdf" for i in range(1, 5)), "figures/dualmatch-verification.svg",
    "supplementary/ESM_8.tex",
)
PROTOCOL_FILES = tuple(f"finalization/PROTOCOL_LOCK.{ext}" for ext in ("md", "json", "sha256"))


def run(*command, cwd):
    job = subprocess.run(command, cwd=cwd, env=TEX_ENV, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if job.returncode:
        raise RuntimeError(job.stdout[-8000:])
    return job.stdout


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compile_pdfs(root):
    options = ("-pdf", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error")
    rerun_warning = "Label(s) may have changed"
    for directory, stem in ((root, "main"), (root / "supplementary", "ESM_8")):
        run("latexmk", *options, f"{stem}.tex", cwd=directory)
        log_path = directory / f"{stem}.log"
        log = log_path.read_text(errors="replace")
        if rerun_warning in log:
            # latexmk can report an up-to-date target while LaTeX still requests a pass.
            run("latexmk", "-g", *options, f"{stem}.tex", cwd=directory)
            log = log_path.read_text(errors="replace")
        fault = re.search(r"Overfull \\[hv]box|Missing character|undefined on input line|"
                          r"There were undefined|Label\(s\) may have changed", log)
        if fault:
            raise RuntimeError(f"{log_path.name} contains {fault.group(0)}")
    text = run("pdftotext", "-raw", "main.pdf", "-", cwd=root).rstrip()
    supplement = run("pdftotext", "-layout", "ESM_8.pdf", "-", cwd=root / "supplementary")
    total_pages = len(text.split("\f"))
    # Count the latest body or float page. The journal excludes references.
    aux = (root / "main.aux").read_text(encoding="utf-8")
    page_labels = dict(re.findall(
        r"\\newlabel\{(manuscript:end|(?:fig|tab):[^}]+)\}\{\{[^}]*\}\{(\d+)\}", aux
    ))
    if "manuscript:end" not in page_labels:
        raise RuntimeError("The manuscript body lacks its final page label.")
    body_pages = max(map(int, page_labels.values()))
    if not body_pages <= min(10, total_pages):
        raise RuntimeError("The two-column manuscript body exceeds the SIVP page limit.")
    if not re.search(r"^References\s*$", text, re.MULTILINE):
        raise RuntimeError("The PDF lacks its bibliography.")
    if not all(f"Fig. {i}" in text for i in range(1, 3)) or not all(f"Table {i}" in text for i in range(1, 6)):
        raise RuntimeError("Expected manuscript figures or tables are missing.")
    if not all(f"Figure S{i}" in supplement for i in range(1, 3)):
        raise RuntimeError("Expected supplement figures are missing.")
    resources = {int(number) for number in re.findall(r"Online\s+Resource\s+(\d+)\b", text)}
    if resources != set(range(1, 10)):
        raise RuntimeError("Expected nine individually cited Online Resources.")
    return body_pages, total_pages


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


def metadata():
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    title, = re.findall(r"\\title\[[^]]+\]\{([^}]+)\}", tex)
    first, family, email = re.search(
        r"\\author\*\[\d+\]\{\\fnm\{([^}]+)\} \\sur\{([^}]+)\}\}\\email\{([^}]+)\}", tex
    ).groups()
    affiliation = ", ".join(re.search(pattern, tex).group(1) for pattern in
                            (r"\\orgdiv\{([^}]+)\}", r"\\orgname\{([^}]+)\}",
                             r"\\city\{([^}]+)\}", r"\\country\{([^}]+)\}"))
    return (("Article", title), ("Journal", "Signal, Image and Video Processing"),
            ("Author", f"{first} {family}"), ("Affiliation", affiliation),
            ("Corresponding author email", email))


def workbook(number, packet, article):
    name = f"ESM_{number}"
    content = read_csv(PAPER / "supplementary" / f"{name}.csv")
    output = packet / "supplementary" / f"{name}.xlsx"
    book = Workbook()
    book.properties.creator = dict(article)["Author"]
    book.properties.created = STAMP.replace(tzinfo=None)
    cover = book.active
    cover.title = "Article information"
    for item in (*article, ("Online Resource", number), ("Contents", RESOURCES[number]),
                 ("Field values", "Exact text from the case tables, including empty fields.")):
        cover.append(item)
    cover.column_dimensions["A"].width = 31
    cover.column_dimensions["B"].width = 103
    for cell in cover["A"]:
        cell.font = Font(bold=True)
    data = book.create_sheet("Data")
    for line, values in enumerate(content, 1):
        for column, value in enumerate(values, 1):
            data.cell(line, column, value).data_type = "s"
    data.freeze_panes = "A2"
    data.auto_filter.ref = data.dimensions
    for cell in data[1]:
        cell.font = Font(bold=True)
    for column, values in enumerate(zip(*content), 1):
        data.column_dimensions[get_column_letter(column)].width = min(70, max(12, max(map(len, values)) + 2))
    book.save(output)
    # Keep core-document and ZIP timestamps fixed across repeat builds.
    with ZipFile(output) as packaged:
        entries = {name: packaged.read(name) for name in packaged.namelist()}
    entries["docProps/core.xml"] = re.sub(
        rb"(<dcterms:modified[^>]*>)[^<]+", rb"\g<1>" + STAMP.strftime("%Y-%m-%dT%H:%M:%SZ").encode(),
        entries["docProps/core.xml"]
    )
    write_zip(output, entries)
    restored = load_workbook(output, read_only=True, data_only=True)
    try:
        observed = [list("" if val is None else val for val in row)
                    for row in restored["Data"].iter_rows(values_only=True)]
        assert observed == content, name
        assert tuple(restored["Article information"].values)[:len(article)] == article
    finally:
        restored.close()
    return len(content) - 1


def write_zip(target, entries):
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(entries.items()):
            entry = ZipInfo(name, date_time=STAMP.timetuple()[:6])
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)


def manifest(packet, names, zip_role):
    lengths = [f"| {name} | {(packet / name).stat().st_size} | {digest(packet / name)} |" for name in sorted(names)]
    return (f"# DualMatch {zip_role} manifest\n\n"
            "Digests are SHA-256 over the archive payload files.\n\n"
            "| File | Bytes | SHA-256 |\n| --- | ---: | --- |\n" +
            "\n".join(lengths) + "\n").encode()


def check_zip(archive, expected, packet, clean):
    clean.mkdir()
    with ZipFile(archive) as packaged:
        assert set(packaged.namelist()) == set(expected) and len(packaged.namelist()) == len(expected)
        assert packaged.testzip() is None
        packaged.extractall(clean)
    for name, data in expected.items():
        assert sha256((clean / name).read_bytes()).digest() == sha256(data).digest(), name
    packaged_pdfs = {name: digest(packet / name) for name in ("main.pdf", "supplementary/ESM_8.pdf")}
    for name in packaged_pdfs:
        if (clean / name).exists():
            (clean / name).unlink()
    pages = compile_pdfs(clean)
    if any(digest(clean / name) != value for name, value in packaged_pdfs.items()):
        raise RuntimeError(f"The clean build from {archive.name} differs from the packaged PDFs.")
    return pages


def main():
    with TemporaryDirectory(prefix="dualmatch-submission-") as tmp:
        build = Path(tmp) / "build"
        packet = Path(tmp) / "submission"
        for directory in (build, packet):
            (directory / "figures").mkdir(parents=True)
            (directory / "supplementary").mkdir()
        for name in SOURCE_FILES:
            shutil.copyfile(PAPER / name, build / name)
            shutil.copyfile(PAPER / name, packet / name)
        pages = compile_pdfs(build)
        for name in ("main.pdf", "supplementary/ESM_8.pdf"):
            shutil.copyfile(build / name, packet / name)
        article = metadata()
        counts = {i: workbook(i, packet, article) for i in RESOURCES}
        (packet / "README.md").write_text(
            "# DualMatch submission files\n\n"
            "Use `main.tex` as the manuscript entry point. The article uses the "
            "Springer Nature `sn-jnl` two-column template. Run `latexmk -pdf main.tex` "
            "and `latexmk -cd -pdf supplementary/ESM_8.tex` to build the two PDFs. "
            "The archived build sets `SOURCE_DATE_EPOCH=1795305600`, "
            "`FORCE_SOURCE_DATE=1` and `TZ=UTC`.\n\n"
            "The nine numbered attachments are `ESM_1.xlsx` through `ESM_7.xlsx`, "
            "`ESM_8.pdf`, and `ESM_9.xlsx` in `supplementary/`. The workbooks retain the exact "
            "recorded field text and include article metadata. `ESM_8.tex` is the editable "
            "source for attachment 8. The article supplies a caption for each attachment.\n\n"
            "The editable manuscript archive is paired with the compiled main PDF. "
            "The title page, abstract and cover letter are separate author documents in "
            "the project checkout. The journal uses single-blind review, so the manuscript "
            "and Online Resources carry the byline.\n\n"
            "The manuscript uses `Fig1.pdf` and `Fig2.pdf`. The first is a vector "
            "schematic with editable SVG. The supplementary figures S1 and S2 use "
            "`Fig3.pdf` and `Fig4.pdf`, respectively. The figures are PDF artwork.\n",
            encoding="utf-8"
        )
        names = sorted(str(path.relative_to(packet)) for path in packet.rglob("*") if path.is_file())
        source_names = [name for name in names if name != "main.pdf"]
        source = {name: (packet / name).read_bytes() for name in source_names}
        source["MANIFEST.md"] = manifest(packet, source_names, "source package")
        protocol = json.loads((ROOT / PROTOCOL_FILES[1]).read_bytes())
        repeat_files = (*PROTOCOL_FILES, *protocol["source_sha256"],
                        "finalization/measurements/confirmation_sources.json")
        for name in repeat_files:
            destination = packet / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination)
        reproduce = packet / "REPRODUCE.md"
        reproduce.write_text(
            "# Independent confirmation\n\n"
            "The machine-readable protocol and runtime code are included in this ZIP. "
            "Obtain the image archive from the provider in finalization/PROTOCOL_LOCK.md. "
            "Verify its SHA-256 and the source hashes before replay.\n\n"
            "Commands, Linux dependencies, complete evidence index and the historical replay are in "
            "[the companion repository](https://github.com/Hqa77880011/dualmatch-sivp/blob/main/REPRODUCE.md). "
            "When rerunning the case-median export from this ZIP, set --paper-csv to a new output path.\n",
            encoding="utf-8",
        )
        names = [*names, *repeat_files, reproduce.name]
        final = {name: (packet / name).read_bytes() for name in names}
        final["MANIFEST.md"] = manifest(packet, names, "submission")
        source_zip = Path(tmp) / "dualmatch-sivp-source.zip"
        final_zip = Path(tmp) / "final_submission_package.zip"
        write_zip(source_zip, source)
        write_zip(final_zip, final)
        assert pages == check_zip(source_zip, source, packet, Path(tmp) / "source-check")
        assert pages == check_zip(final_zip, final, packet, Path(tmp) / "final-check")

        shutil.copyfile(packet / "main.pdf", PAPER / "main.pdf")
        shutil.copyfile(packet / "supplementary/ESM_8.pdf", PAPER / "supplementary/ESM_8.pdf")
        shutil.copyfile(source_zip, PAPER / source_zip.name)
        shutil.copyfile(final_zip, FINAL / final_zip.name)
        body_pages, total_pages = pages
        print(f"Clean builds match byte-for-byte. Main: {body_pages} body pages, "
              f"{total_pages} PDF pages. Spreadsheet rows: {counts}.")
        for archive in (source_zip, final_zip):
            print(f"{archive.name}: {archive.stat().st_size} bytes, SHA-256 {digest(archive)}")


if __name__ == "__main__":
    main()
