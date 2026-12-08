"""PDF report generation (fpdf2)."""
import os
from datetime import datetime

from fpdf import FPDF
from fpdf.enums import XPos, YPos
from PIL import Image

from src import fit_profiles as fp

STATUS_TXT = {'ok': 'In range', 'watch': 'Borderline', 'fix': 'Adjust', 'na': 'n/a'}
STATUS_RGB = {'ok': (22, 163, 74), 'watch': (217, 119, 6), 'fix': (220, 38, 38), 'na': (120, 120, 120)}
ACCENT = (97, 98, 12)        # brand olive (readable form of the logo yellow)
BRAND_YELLOW = (226, 227, 44)
INK = (23, 23, 6)


def _latin(text):
    """Core PDF fonts are latin-1 only; map common unicode to safe equivalents."""
    repl = {'°': ' deg', '\u2014': '-', '–': '-', '’': "'", '‘': "'", '“': '"', '”': '"',
            '…': '...', '•': '-', '≈': '~', '×': 'x'}
    for a, b in repl.items():
        text = text.replace(a, b)
    return text.encode('latin-1', 'replace').decode('latin-1')


def _image_h(path, w):
    """Rendered height (mm) of an image placed at width w."""
    with Image.open(path) as im:
        return w * im.height / float(im.width)


class BikeFitPDF(FPDF):
    def header(self):
        self.set_fill_color(*INK)
        self.rect(0, 0, 210, 18, 'F')
        self.set_fill_color(*BRAND_YELLOW)
        self.rect(0, 18, 210, 1.2, 'F')
        self.set_text_color(*BRAND_YELLOW)
        self.set_font('Helvetica', 'B', 14)
        self.set_xy(10, 4)
        self.cell(0, 10, 'OpenVelo  |  Bike Fit Report', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_text_color(0, 0, 0)
        self.ln(6)

    def footer(self):
        self.set_y(-14)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 4, 'OpenVelo - open-source bike fitting. Created with love for the passion of triathlon by Pruthvi',
                  align='C', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.cell(0, 4, f'Page {self.page_no()}  -  2D video estimate, not medical advice.', align='C')
        self.set_text_color(0, 0, 0)

    def section(self, title):
        self.ln(2)
        self.set_font('Helvetica', 'B', 12)
        self.set_text_color(*ACCENT)
        self.cell(0, 8, _latin(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(*ACCENT)
        self.line(10, self.get_y(), 200, self.get_y())
        self.set_text_color(0, 0, 0)
        self.ln(2)


def generate_fit_report(result, snapshot_paths, output_path=None, coach_text=None, rider_name=""):
    """
    Build the PDF. Returns the PDF as bytes (and writes it to output_path if given).
    result: dict from engine.analyze_video / analyze_image.
    """
    prof = fp.PROFILES[result['profile']]
    pdf = BikeFitPDF()
    pdf.set_auto_page_break(True, margin=18)
    pdf.add_page()

    # Summary line
    pdf.set_font('Helvetica', '', 10)
    who = f"Rider: {rider_name}   |   " if rider_name else ""
    pdf.cell(0, 6, _latin(f"{who}Style: {prof['name']}   |   {datetime.now():%d %b %Y %H:%M}   |   "
                          f"Source: {result['mode']}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    bio = result.get('biomech') or {}
    extras = []
    if bio.get('cadence_rpm'):
        extras.append(f"Cadence {bio['cadence_rpm']:.0f} rpm")
    if bio.get('cycles_detected'):
        extras.append(f"{bio['cycles_detected']} pedal strokes modelled")
    if (result.get('quality') or {}).get('grade'):
        extras.append(f"{result['quality']['grade'].capitalize()} capture quality")
    if extras:
        pdf.set_font('Helvetica', '', 9)
        pdf.set_text_color(90, 90, 90)
        pdf.cell(0, 5, _latin('   |   '.join(extras)), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_text_color(0, 0, 0)
    if result.get('score') is not None:
        pdf.set_font('Helvetica', 'B', 22)
        sc = result['score']
        col = STATUS_RGB['ok'] if sc >= 80 else STATUS_RGB['watch'] if sc >= 55 else STATUS_RGB['fix']
        pdf.set_text_color(*col)
        pdf.cell(0, 12, f"Fit score: {sc}/100", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_text_color(0, 0, 0)

    # Images
    pdf.section('Visual assessment')
    order = [k for k in ('bdc', 'tdc', 'front', 'photo') if k in snapshot_paths]
    if len(order) == 1:
        # Shrink portrait photos so they fit on the page instead of running off the bottom
        w = 190.0
        avail = pdf.page_break_trigger - pdf.get_y() - 1
        h = _image_h(snapshot_paths[order[0]], w)
        if h > avail:
            w = max(60.0, w * avail / h)
        pdf.image(snapshot_paths[order[0]], x=10 + (190 - w) / 2, w=w)
    else:
        y = pdf.get_y()
        x_positions = [10, 105]
        row_h = 0
        for i, k in enumerate(order):
            col = i % 2
            if col == 0 and i > 0:
                y += row_h + 4
            # An explicit y disables fpdf's auto page break: start a new page when the row won't fit
            if col == 0 and y + _image_h(snapshot_paths[k], 93) > pdf.page_break_trigger:
                pdf.add_page()
                y = pdf.get_y()
            info = pdf.image(snapshot_paths[k], x=x_positions[col], y=y, w=93)
            row_h = max(row_h if col else 0, info.rendered_height)
        pdf.set_y(y + row_h + 4)

    # Metrics table
    pdf.section('Measured angles')
    widths = [64, 38, 40, 30]
    ranges = result.get('ranges') or prof['ranges']
    detail = result.get('metric_detail') or {}
    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_fill_color(246, 246, 222)
    for w, h in zip(widths, ['Metric', 'Value (95% range)', 'Target range', 'Status']):
        pdf.cell(w, 8, h, border=1, align='C', fill=True)
    pdf.ln()
    pdf.set_font('Helvetica', '', 10)
    for k, meta in fp.METRICS.items():
        v = result['metrics'].get(k, 0)
        st = result['statuses'].get(k, 'na')
        lo, hi = ranges[k]
        ci = (detail.get(k) or {}).get('ci')
        val = f"{v:.1f} deg" + (f" +/-{(ci[1] - ci[0]) / 2:.1f}" if ci else "") if v else "-"
        pdf.cell(widths[0], 8, _latin(meta['label']), border=1)
        pdf.cell(widths[1], 8, val, border=1, align='C')
        pdf.cell(widths[2], 8, f"{lo:g}-{hi:g} deg", border=1, align='C')
        pdf.set_text_color(*STATUS_RGB[st])
        pdf.cell(widths[3], 8, STATUS_TXT[st], border=1, align='C')
        pdf.set_text_color(0, 0, 0)
        pdf.ln()

    # Back & posture
    post = result.get('posture') or {}
    check = result.get('posture_check') or {}
    if post.get('available') or check.get('checks'):
        pdf.section('Back & posture')
        if post.get('available'):
            pdf.set_font('Helvetica', 'B', 11)
            pdf.set_text_color(*STATUS_RGB[post['status']])
            bulge = f" ({post['bulge_mm']:.0f} mm)" if post.get('bulge_mm') else ''
            pdf.cell(0, 7, _latin(f"{post['label']}: back curve {post['roundness']:.1f}% of back length{bulge}, "
                                  f"rounded in {post['rounded_share'] * 100:.0f}% of frames"),
                     new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_text_color(0, 0, 0)
            if 'posture' in snapshot_paths:
                if pdf.get_y() > 150:
                    pdf.add_page()
                pdf.image(snapshot_paths['posture'], x=10, w=190)
                pdf.ln(2)
            tm = post.get('timing')
            if tm:
                pdf.set_font('Helvetica', '', 9)
                pdf.set_text_color(90, 90, 90)
                pdf.cell(0, 5, _latin(f"Avg stroke {tm['avg']:.2f} s   |   fastest stroke {tm['fastest']['n']} "
                                      f"({tm['fastest']['duration']:.2f} s)   |   slowest stroke {tm['slowest']['n']} "
                                      f"({tm['slowest']['duration']:.2f} s)   |   variation {tm['cv_pct']:.0f}%"),
                         new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                pdf.set_text_color(0, 0, 0)
        if check.get('checks'):
            pdf.ln(1)
            pdf.set_font('Helvetica', 'B', 10)
            pdf.cell(0, 7, f"Posture score: {check['score']}/100", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            for c in check['checks']:
                pdf.set_font('Helvetica', 'B', 9)
                pdf.set_text_color(*STATUS_RGB[c['status']])
                pdf.cell(38, 5.5, _latin(STATUS_TXT[c['status']]))
                pdf.set_text_color(0, 0, 0)
                pdf.cell(32, 5.5, _latin(c['label']))
                pdf.set_font('Helvetica', '', 9)
                pdf.multi_cell(0, 5.5, _latin(f"{c['value']} - {c['detail']}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Recommendations
    pdf.section('What to adjust (in this order)')
    pdf.set_font('Helvetica', '', 10)
    if not result['recommendations']:
        pdf.multi_cell(0, 6, "Everything measured is within range for this style. If you're comfortable, keep it!")
    for i, r in enumerate(result['recommendations'], 1):
        pdf.set_font('Helvetica', 'B', 10)
        pdf.multi_cell(0, 6, _latin(f"{i}. {r['title']}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font('Helvetica', '', 10)
        pdf.multi_cell(0, 5, _latin(r['detail']), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)

    _extended_section(pdf, result)

    if result.get('warnings'):
        pdf.section('Capture quality notes')
        pdf.set_font('Helvetica', 'I', 9)
        for w in result['warnings']:
            pdf.multi_cell(0, 5, _latin(f"- {w}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    if coach_text:
        pdf.add_page()
        pdf.section('Coach notes')
        pdf.set_font('Helvetica', '', 10)
        clean = coach_text.replace('**', '').replace('### ', '').replace('## ', '').replace('# ', '')
        pdf.multi_cell(0, 5.5, _latin(clean))

    data = bytes(pdf.output())
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, 'wb') as fh:
            fh.write(data)
    return data


def _num(v):
    return isinstance(v, (int, float)) and v == v and v not in (float('inf'), float('-inf'))


def _signed(v):
    return f"{v:+.0f} deg" if _num(v) else '-'


def _pitch(hd):
    """Heel drop (+ = heel below toe) in words."""
    if not _num(hd):
        return ''
    if abs(hd) < 2:
        return 'foot level'
    return f"heel down {hd:.0f} deg" if hd > 0 else f"toe down {-hd:.0f} deg"


def _extended_section(pdf, result):
    """'More measurements' (src/extended.py): informational, tolerant of fits saved before it existed."""
    if result.get('mode') != 'video':
        return
    ext = result.get('extended') or {}
    bio = result.get('biomech') or {}
    rows = []

    def val(d, k):
        return ((d or {}).get(k) or {}).get('value')

    ankle = ext.get('ankle')
    for key, label in (('three', "Ankle at 3 o'clock"), ('bdc', 'Ankle at bottom (BDC)')):
        a = val(ankle, f'ankle_{key}')
        if _num(a):
            rows.append((label, f"{a:.0f} deg", _pitch(val(ankle, f'heel_drop_{key}'))))
    neck = ext.get('neck')
    if neck and _num(neck.get('value')):
        line = neck.get('line_deg')
        rows.append(('Neck vs back', _signed(neck['value']),
                     f"ear line {line:.0f} deg above level" if _num(line) else ''))
    wrist = ext.get('wrist')
    if wrist and _num(wrist.get('value')):
        rows.append(('Wrist bend (side view)', _signed(wrist['value']), '+ = hand bent up'))
    cad = ext.get('cadence')
    if cad and _num(cad.get('cv_pct')):
        rows.append(('Cadence variation', f"{cad['cv_pct']:.1f}%",
                     f"{cad['min_rpm']:.0f}-{cad['max_rpm']:.0f} rpm by stroke"))
    sm = ext.get('smoothness')
    if sm:
        rows.append(('Crank speed swing', f"{sm['uniformity_pct']:.0f}%" if sm.get('reliable') else '-',
                     f"slowest near {sm['dead_spot_at']:.0f} deg" if sm.get('reliable') else 'not resolvable on this clip'))
    if _num(bio.get('hip_sway_mm')):
        rows.append(('Hip sway (fore-aft)', f"{bio['hip_sway_mm']:.0f} mm", 'periodic part, per stroke'))
    drift = ext.get('drift') or {}
    names = {'knee_ext': 'Knee extension', 'hip_closed': 'Hip angle (closed)', 'torso': 'Torso angle',
             'back_roundness': 'Back roundness'}
    drift_rows = []
    for k, it in (drift.get('items') or {}).items() if drift.get('available') else ():
        unit = ' pts' if it.get('unit') == 'pp' else ' deg'
        ci = it.get('ci')
        drift_rows.append((names.get(k, k), f"{it['change']:+.1f}{unit}" if _num(it.get('change')) else '-',
                           ('Changed' if it.get('flagged') else 'Steady')
                           + (f" (95% range {ci[0]:+.1f} to {ci[1]:+.1f})" if ci else '')))
    if not rows and not drift_rows:
        return
    pdf.section('More measurements (informational)')
    pdf.set_font('Helvetica', '', 9)
    for label, v, note in rows:
        pdf.cell(60, 5.5, _latin(label))
        pdf.set_font('Helvetica', 'B', 9)
        pdf.cell(30, 5.5, _latin(v))
        pdf.set_font('Helvetica', '', 9)
        pdf.set_text_color(90, 90, 90)
        pdf.cell(0, 5.5, _latin(note), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_text_color(0, 0, 0)
    if drift_rows:
        pdf.ln(1)
        pdf.set_font('Helvetica', 'B', 9)
        pdf.cell(0, 6, _latin(f"Consistency over the clip ({drift.get('strokes')} strokes)"),
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        for label, v, note in drift_rows:
            pdf.set_font('Helvetica', '', 9)
            pdf.cell(60, 5.5, _latin(label))
            pdf.set_font('Helvetica', 'B', 9)
            pdf.cell(30, 5.5, _latin(v))
            pdf.set_font('Helvetica', '', 9)
            pdf.cell(0, 5.5, _latin(note), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)
    pdf.set_font('Helvetica', 'I', 8)
    pdf.set_text_color(110, 110, 110)
    pdf.multi_cell(0, 4.5, _latin(
        "These have no established targets for 2D video, so they don't change the fit or posture score. "
        "Neck vs back: head tilt from the hip-shoulder line (+ = head up). Consistency: robust trend from the first "
        "to the last strokes, flagged only when beyond noise and over 3 deg (2 points of back roundness); a short "
        "clip mostly shows settling in, so film the end of a long interval to see fatigue."),
        new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)
