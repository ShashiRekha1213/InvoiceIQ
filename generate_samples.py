"""Creates the mock vendor master, PO list and sample invoice PDFs (happy path + edge cases).

Invoice dates are relative to today so the date rules (stale / future) behave the same whenever you run it.
Run:  python generate_samples.py
"""
import io
import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

BASE = Path(__file__).resolve().parent
DATA, SAMPLES = BASE / "data", BASE / "samples"
DATA.mkdir(exist_ok=True)
SAMPLES.mkdir(exist_ok=True)
for old in SAMPLES.glob("*.pdf"):
    old.unlink()

# ----------------------------------------------------------------------------- reference data
pd.DataFrame([
    ["Acme Supplies Ltd", "approved", 30, "ap@acme-supplies.example"],
    ["Globex Logistics", "approved", 45, "billing@globex.example"],
    ["Initech Services", "approved", 30, "accounts@initech.example"],
    ["Umbrella Industrial Co", "approved", 60, "ar@umbrella-industrial.example"],
    ["Hooli Cloud Inc", "approved", 30, "invoices@hooli.example"],
    ["Shady Traders Co", "blocked", 0, "sales@shady-traders.example"],
], columns=["vendor", "status", "terms_days", "contact_email"]).to_csv(DATA / "vendors.csv", index=False)

pd.DataFrame([
    ["PO-5001", "Acme Supplies Ltd", 1050.00, "USD", "open", "Widgets and shipping"],
    ["PO-5002", "Globex Logistics", 10000.00, "USD", "open", "Freight services Q4"],
    ["PO-5003", "Initech Services", 2500.00, "USD", "open", "Consulting retainer"],
    ["PO-5004", "Umbrella Industrial Co", 7800.00, "USD", "open", "Industrial parts"],
    ["PO-5005", "Hooli Cloud Inc", 4200.00, "USD", "open", "Cloud hosting"],
    ["PO-5006", "Acme Supplies Ltd", 600.00, "USD", "closed", "Office supplies (fully received)"],
    ["PO-5007", "Acme Supplies Ltd", 4400.00, "USD", "open", "Packaging materials"],
    ["PO-5008", "Initech Services", 1500.00, "USD", "open", "Training workshop"],
], columns=["po_number", "vendor", "amount", "currency", "status", "description"]).to_csv(DATA / "pos.csv", index=False)


# ----------------------------------------------------------------------------- invoice rendering
def ago(days: int) -> str:
    return (date.today() - timedelta(days=days)).isoformat()


def lines_for(vendor, inv, inv_date, po, items, tax, total, currency="USD", subtotal=None):
    sub = sum(a for _, a in items) if subtotal is None else subtotal
    lines = [vendor, "INVOICE", f"Invoice No: {inv}" if inv else "", f"Date: {inv_date}" if inv_date else "",
             f"PO Reference: {po}" if po else "", f"Currency: {currency}", ""]
    lines += [f"{desc}  {amount:,.2f}" for desc, amount in items]
    lines += ["", f"Subtotal: {sub:,.2f}", f"Tax: {tax:,.2f}"]
    if total is not None:
        lines.append(f"Total Due: {total:,.2f}")
    return lines


def text_pdf(name, *args, **kwargs):
    pdf = canvas.Canvas(str(SAMPLES / f"{name}.pdf"), pagesize=letter)
    y = 740
    for line in lines_for(*args, **kwargs):
        pdf.setFont("Helvetica-Bold" if line == "INVOICE" else "Helvetica", 12)
        pdf.drawString(60, y, line)
        y -= 22
    pdf.save()


def scanned_pdf(name, *args, **kwargs):
    image = Image.new("RGB", (1240, 1000), "white")
    draw = ImageDraw.Draw(image)
    font = None
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                      "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            font = ImageFont.truetype(candidate, 34)
            break
        except OSError:
            continue
    font = font or ImageFont.load_default(size=34)
    y = 60
    for line in lines_for(*args, **kwargs):
        draw.text((80, y), line, fill="black", font=font)
        y += 55
    save_scan(image, SAMPLES / f"{name}.pdf")


# ----------------------------------------------------------------------------- degraded-scan helpers
def _font(size: int):
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                      "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render_lines(lines) -> Image.Image:
    image = Image.new("RGB", (1240, 1000), "white")
    draw, font, y = ImageDraw.Draw(image), _font(34), 60
    for line in lines:
        draw.text((80, y), line, fill="black", font=font)
        y += 55
    return image


def save_scan(image: Image.Image, path: Path) -> None:
    image.convert("RGB").save(path, "PDF", resolution=150.0)      # 150 dpi page, like a real scan


def degrade(image: Image.Image, blur: float = 0, noise: float = 0, jpeg: int = 60, seed: int = 1) -> Image.Image:
    """Blur, sensor grain and JPEG squashing, applied in that order. Seeded, so the samples are reproducible."""
    grey = image.convert("L")
    if blur:
        grey = grey.filter(ImageFilter.GaussianBlur(blur))
    if noise:
        rng = random.Random(seed)
        size = grey.size
        grain = Image.frombytes("L", size, bytes(min(255, max(0, int(rng.gauss(128, noise))))
                                                 for _ in range(size[0] * size[1])))
        grey = ImageChops.add(grey, grain, scale=1.0, offset=-128)
    buffer = io.BytesIO()
    grey.convert("RGB").save(buffer, "JPEG", quality=jpeg)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def phone_photo(image: Image.Image) -> Image.Image:
    """Slightly tilted, with a shadow falling across one side of the page."""
    tilted = image.convert("RGB").rotate(3.5, expand=True, fillcolor="white")
    width, height = tilted.size
    ramp = Image.linear_gradient("L").rotate(90, expand=True).resize((width, height))
    shade = ramp.point(lambda p: 175 + p * 80 // 255)
    return ImageChops.multiply(tilted, Image.merge("RGB", (shade, shade, shade)))


def fax_copy(image: Image.Image) -> Image.Image:
    """Low resolution and hard black-and-white, like a fax."""
    width, height = image.size
    small = image.convert("L").resize((int(width * 0.42), int(height * 0.42)), Image.BILINEAR)
    black_white = small.point(lambda p: 255 if p > 150 else 0)
    return black_white.resize((width, height), Image.NEAREST).convert("RGB")


def stamp_over(image: Image.Image, at=(300, 560)) -> Image.Image:
    """A red 'PAID' rubber stamp sitting on top of the totals."""
    layer = Image.new("RGBA", (440, 150), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    red = (176, 28, 40, 205)
    draw.rounded_rectangle((6, 6, 434, 144), radius=18, outline=red, width=9)
    draw.text((36, 22), "PAID", font=_font(92), fill=red)
    base = image.convert("RGBA")
    base.alpha_composite(layer.rotate(-12, expand=True), dest=at)
    return base.convert("RGB")


def lines_pdf(name: str, lines) -> None:
    """Several invoices on one page of text (used by the multi-invoice edge case)."""
    pdf = canvas.Canvas(str(SAMPLES / f"{name}.pdf"), pagesize=letter)
    y = 780
    for line in lines:
        pdf.setFont("Helvetica-Bold" if line == "INVOICE" else "Helvetica", 11)
        pdf.drawString(60, y, line)
        y -= 18
    pdf.save()


ACME, GLOBEX, INITECH = "Acme Supplies Ltd", "Globex Logistics", "Initech Services"
UMBRELLA, HOOLI = "Umbrella Industrial Co", "Hooli Cloud Inc"
widgets = [("Widgets x100", 800.00), ("Shipping", 150.00)]

# Core scenarios
text_pdf("01_happy_path", ACME, "INV-1001", ago(27), "PO-5001", widgets, 100.00, 1050.00)
text_pdf("02_duplicate_resubmit", ACME, "INV 1001", ago(24), "PO-5001", widgets, 100.00, 1050.00)
text_pdf("03_split_invoice_part1", GLOBEX, "GL-201", ago(26), "PO-5002", [("Freight batch 1", 3500.00)], 500.00, 4000.00)
text_pdf("04_split_invoice_part2", GLOBEX, "GL-202", ago(19), "PO-5002", [("Freight batch 2", 5000.00)], 1000.00, 6000.00)
text_pdf("05_split_invoice_overbill", GLOBEX, "GL-203", ago(9), "PO-5002", [("Freight batch 3", 900.00)], 100.00, 1000.00)
text_pdf("06_missing_fields", INITECH, None, ago(21), "PO-5003", [("Consulting", 2000.00)], 200.00, None)
text_pdf("07_unapproved_vendor", "Shady Traders Co", "ST-77", ago(20), "PO-5003", [("Misc goods", 2300.00)], 200.00, 2500.00)
scanned_pdf("08_scanned_image", INITECH, "IN-900", ago(17), "PO-5003", [("Consulting", 2300.00)], 200.00, 2500.00)

# Extra edge cases
text_pdf("09_no_po_reference", UMBRELLA, "UM-310", ago(15), None, [("Gearbox units", 7000.00), ("Handling", 500.00)], 300.00, 7800.00)
text_pdf("10_math_mismatch", UMBRELLA, "UM-311", ago(14), "PO-5004", [("Gearbox units", 7000.00)], 500.00, 7800.00)
text_pdf("11_currency_mismatch", HOOLI, "HC-882", ago(13), "PO-5005", [("Hosting - annual", 4000.00)], 200.00, 4200.00, currency="EUR")
text_pdf("12_closed_po", ACME, "AS-290", ago(12), "PO-5006", [("Office supplies", 550.00)], 50.00, 600.00)
text_pdf("13_vendor_name_variant", "ACME SUPPLIES LIMITED", "AS-300", ago(11), "PO-5007", [("Cartons", 2000.00)], 200.00, 2200.00)
text_pdf("14_possible_duplicate", ACME, "AS-301", ago(10), "PO-5007", [("Cartons", 2000.00)], 200.00, 2200.00)
text_pdf("15_future_dated", INITECH, "IN-950", (date.today() + timedelta(days=45)).isoformat(), "PO-5008", [("Workshop", 1400.00)], 100.00, 1500.00)

# Edge cases added for the hardened pipeline
text_pdf("16_discount_line_approve", INITECH, "IN-960", ago(8), "PO-5008",
         [("Training workshop", 1650.00), ("Early payment discount", -150.00)], 0.00, 1500.00, subtotal=1500.00)
scanned_degraded = lambda name, *args, **kwargs: save_scan(
    degrade(render_lines(lines_for(*args, **kwargs)), blur=2.0, noise=12, jpeg=30), SAMPLES / f"{name}.pdf")
scanned_degraded("17_blurry_scan", HOOLI, "HC-901", ago(16), "PO-5005", [("Hosting - annual", 4000.00)], 200.00, 4200.00)
lines_pdf("18_multi_invoice_pdf",
          lines_for(UMBRELLA, "UM-320", ago(5), "PO-5004", [("Spare shafts", 900.00)], 90.00, 990.00)
          + [""] + lines_for(UMBRELLA, "UM-321", ago(5), "PO-5004", [("Spare bearings", 1100.00)], 110.00, 1210.00))
save_scan(degrade(render_lines(lines_for(HOOLI, "HC-902", ago(5), "PO-5005", [("Hosting - monthly", 4200.00)],
                                         0.00, 4200.00)).rotate(90, expand=True), jpeg=80),
          SAMPLES / "19_rotated_scan.pdf")

# Messy set: harder scans kept OUT of the demo dropdown (samples/messy). Ground truth is written beside them,
# so evaluate_messy.py can measure how many fields each engine recovers.
import json  # noqa: E402

MESSY = SAMPLES / "messy"
MESSY.mkdir(exist_ok=True)
for old in MESSY.glob("*.pdf"):
    old.unlink()
messy_cases = [
    ("m01_blurred_medium.pdf", ACME, "INV-2201", ago(12), "PO-5007", [("Cartons", 2000.00)], 200.00, 2200.00,
     lambda img: degrade(img, blur=1.8, noise=10, jpeg=40)),
    ("m02_blurred_heavy.pdf", GLOBEX, "GL-310", ago(9), "PO-5002", [("Freight batch 4", 1800.00)], 200.00, 2000.00,
     lambda img: degrade(img, blur=2.8, noise=18, jpeg=20)),
    ("m03_phone_photo.pdf", INITECH, "IN-955", ago(7), "PO-5008", [("Training workshop", 1200.00)], 100.00, 1300.00,
     lambda img: degrade(phone_photo(img), blur=0.9, noise=8, jpeg=35)),
    ("m04_fax_copy.pdf", UMBRELLA, "UM-330", ago(6), "PO-5004", [("Gearbox units", 5000.00)], 500.00, 5500.00,
     lambda img: fax_copy(img)),
    ("m05_stamped_paid.pdf", ACME, "INV-2215", ago(4), "PO-5007", [("Packaging", 1500.00)], 150.00, 1650.00,
     lambda img: degrade(stamp_over(img), blur=1.0, noise=6, jpeg=45)),
]
ground_truth = {}
for filename, vendor, inv, inv_date, po, items, tax, total, transform in messy_cases:
    save_scan(transform(render_lines(lines_for(vendor, inv, inv_date, po, items, tax, total))), MESSY / filename)
    ground_truth[filename] = {"vendor": vendor, "invoice_no": inv, "date": inv_date, "po": po,
                              "currency": "USD", "total": total}
(MESSY / "ground_truth.json").write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")

print(f"Done: data/ and {len(list(SAMPLES.glob('*.pdf')))} sample PDFs + {len(messy_cases)} messy scans created.")
