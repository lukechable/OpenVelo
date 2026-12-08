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


def _bike_section(pdf, bf):
    """'Your bike & saddle height' section: absolute targets, inseam formulas, crank length."""
    if not bf:
        return
    inp = bf.get('inputs') or {}
    crank = bf.get('crank') or {}
    has_inputs = any(inp.get(k) is not None for k in ('inseam_cm', 'saddle_height_mm', 'saddle_setback_mm',
                                                      'bar_drop_mm', 'stem_mm', 'reach_mm'))
    if not has_inputs and crank.get('status') != 'consider':
        return
    pdf.section('Your bike & saddle height')
    labels = [('inseam_cm', 'Inseam', 'cm'), ('saddle_height_mm', 'Saddle height', 'mm'),
              ('saddle_setback_mm', 'Setback', 'mm'), ('bar_drop_mm', 'Bar drop', 'mm'),
              ('stem_mm', 'Stem', 'mm'), ('reach_mm', 'Reach', 'mm'), ('crank_mm', 'Cranks', 'mm')]
    parts = [f"{name} {inp[k]:g} {unit}" for k, name, unit in labels if inp.get(k) is not None]
    pdf.set_font('Helvetica', '', 9)
    pdf.set_text_color(90, 90, 90)
    pdf.multi_cell(0, 5, _latin('   |   '.join(parts)), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)
    if bf.get('target_saddle_mm') is not None:
        pdf.set_font('Helvetica', 'B', 11)
        pdf.cell(0, 7, _latin(f"Target saddle height: {bf['target_saddle_mm']:.0f} mm (centre of BB to top of saddle)"),
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font('Helvetica', '', 9.5)
    for n in bf.get('notes') or []:
        pdf.multi_cell(0, 5, _latin(f"- {n}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    v = bf.get('video') or {}
    rows = []
    if v:
        tgt = bf.get('target_saddle_mm')
        rows.append(('Video: knee angle (Holmes, dynamic)', f"{tgt:.0f} mm" if tgt is not None else
                     (f"{v['step_mm']:+.0f} mm" if v.get('step_mm') else 'keep'),
                     f"knee bend at bottom {v['knee_flex_bdc']:.0f} deg; 25-35 deg static ~ 30-40 deg riding"))
    for f in bf.get('formulas') or []:
        rng = f.get('range')
        val = f"{rng[0]:.0f}-{rng[1]:.0f} mm" if rng else f"{f['mm']:.0f} mm"
        rows.append((f['name'], val, f.get('note') or 'inseam formula, sanity check only'))
    if rows:
        pdf.ln(1)
        widths = [70, 30, 90]
        pdf.set_font('Helvetica', 'B', 9)
        pdf.set_fill_color(246, 246, 222)
        for w, h in zip(widths, ['Method', 'BB to saddle top', 'Basis']):
            pdf.cell(w, 7, h, border=1, align='C', fill=True)
        pdf.ln()
        pdf.set_font('Helvetica', '', 8.5)
        for a, b, c in rows:
            pdf.cell(widths[0], 6.5, _latin(a)[:48], border=1)
            pdf.cell(widths[1], 6.5, _latin(b), border=1, align='C')
            pdf.cell(widths[2], 6.5, _latin(c)[:64], border=1)
            pdf.ln()
    lc = bf.get('leg_check')
    if lc:
        pdf.set_font('Helvetica', 'I', 8.5)
        pdf.multi_cell(0, 4.5, _latin(lc['text']), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    if crank:
        pdf.ln(1)
        pdf.set_font('Helvetica', 'B', 10)
        pdf.cell(0, 6, 'Crank length', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font('Helvetica', '', 9.5)
        pdf.multi_cell(0, 5, _latin(crank.get('summary', '')), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        if crank.get('guide_note'):
            pdf.multi_cell(0, 5, _latin(crank['guide_note']), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        sim = [r for r in crank.get('sim') or [] if r['crank_mm'] <= crank.get('current_mm', 999)][-5:]
        if sim:
            pdf.set_font('Helvetica', 'I', 8.5)
            pdf.multi_cell(0, 4.5, _latin('Simulated (saddle raised by the same amount): ' + '; '.join(
                f"{r['crank_mm']:g} mm: knee {r['knee_flex']:.0f} deg, hip {r['hip_closed']:.0f} deg at the top"
                for r in sim)), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font('Helvetica', 'I', 7.5)
    pdf.set_text_color(110, 110, 110)
    pdf.multi_cell(0, 3.8, _latin('Sources: ' + ' '.join(s['text'] for s in bf.get('sources') or [])),
                   new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)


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

    _bike_section(pdf, result.get('bike_fit'))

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
