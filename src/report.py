"""PDF report generation (fpdf2)."""
import os
from datetime import datetime

from fpdf import FPDF
from fpdf.enums import XPos, YPos
from PIL import Image

from src import fit_profiles as fp
from src import cleat as cleat_mod
from src import flexibility as flextest

STATUS_TXT = {'ok': 'In range', 'watch': 'Borderline', 'fix': 'Adjust', 'na': 'n/a'}
STATUS_RGB = {'ok': (22, 163, 74), 'watch': (217, 119, 6), 'fix': (220, 38, 38), 'na': (120, 120, 120)}
ACCENT = (97, 98, 12)        # brand olive (readable form of the logo yellow)
BRAND_YELLOW = (226, 227, 44)
INK = (23, 23, 6)


def _latin(text):
    """Core PDF fonts are latin-1 only; map common unicode to safe equivalents."""
    repl = {'°': ' deg', '\u2014': '-', '–': '-', '’': "'", '‘': "'", '“': '"', '”': '"',
            '…': '...', '•': '-', '≈': '~', '×': 'x', '−': '-'}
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
                     f"knee bend at bottom {v['knee_flex_bdc']:.0f} deg; 25-35 deg static ~ 30-40 deg riding at easy-steady effort"))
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
    eff = (result.get('effort_targets') or {}).get('label') or fp.EFFORTS.get(
        (result.get('rider') or {}).get('effort') or fp.DEFAULT_EFFORT, {}).get('label', '')
    pdf.cell(0, 6, _latin(f"{who}Style: {prof['name']}   |   {datetime.now():%d %b %Y %H:%M}   |   "
                          f"Source: {result['mode']}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    bio = result.get('biomech') or {}
    extras = [f"Effort while filming: {eff}"] if eff else []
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
    # Flexibility on its own line: a measured summary can be long
    pdf.set_font('Helvetica', '', 9)
    pdf.set_text_color(90, 90, 90)
    pdf.multi_cell(0, 5, _latin(f"Flexibility: {flextest.describe(result.get('rider'))}"),
                   new_x=XPos.LMARGIN, new_y=YPos.NEXT)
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
    primary = (result.get('markers') or {}).get('used_as_primary')
    pdf.section('Measured angles (knee and hip from your markers)' if primary else 'Measured angles')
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
    notes = [n for n in result.get('range_notes') or [] if n == fp.HARD_EFFORT_NOTE]
    acc = result.get('accuracy_deg') or fp.ACCURACY_DEG
    pdf.set_font('Helvetica', 'I', 8)
    pdf.set_text_color(90, 90, 90)
    acc_txt = fp.accuracy_note(acc)
    if result.get('mode') != 'video':  # a photo has no stroke-bootstrap +/- to explain
        acc_txt = acc_txt[acc_txt.index('Accuracy'):]
    for n in notes + [acc_txt.replace('±', '+/-')]:
        pdf.multi_cell(0, 4.5, _latin(n), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)

    _markers_section(pdf, result)
    _bike_section(pdf, result.get('bike_fit'))
    _flex_section(pdf, (result.get('rider') or {}).get('flexibility_test'))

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

    return _finish(pdf, output_path)


def _flex_section(pdf, rec):
    """Measured flexibility tests (src/flexibility.py): values, bands and sources."""
    tests = (rec or {}).get('tests') or {}
    if not tests:
        return
    pdf.section('Flexibility tests')
    pdf.set_font('Helvetica', '', 9)

    def cat(c):
        return fp.FLEXIBILITY[c]['label'] if c in fp.FLEXIBILITY else 'not graded (photo not a valid test)'
    rows = []
    k = tests.get('kea')
    if k:
        hip = f", hip at {k['hip_flexion_deg']:.0f} deg" if k.get('hip_flexion_deg') is not None else ''
        rows.append(f"Knee extension test (hamstrings): deficit {k['deficit_deg']:.0f} deg{hip} -> "
                    f"{cat(k.get('category'))}. Over {flextest.KEA_LIMITED_DEG} deg is limited (convention), "
                    f"{flextest.KEA_FLEXIBLE_DEG} deg or less flexible.")
    t = tests.get('toe_touch')
    if t:
        rows.append(f"Toe touch: fingertips {t['ftf_cm']:+.0f} cm from the floor (+ = above) -> {cat(t.get('category'))}. "
                    f"Above +{flextest.FTF_LIMITED_CM} cm is limited, {flextest.FTF_FLEXIBLE_CM} cm or further "
                    "flexible (heuristic).")
    if tests.get('schober_cm') is not None:
        rows.append(f"Modified Schober: +{tests['schober_cm']:.1f} cm "
                    f"({'under' if tests['schober_cm'] < flextest.SCHOBER_NORMAL_CM else 'at or over'} the "
                    f"{flextest.SCHOBER_NORMAL_CM:g} cm convention for normal lumbar flexion).")
    basis = {'kea': 'the knee extension test', 'toe_touch': 'the toe touch'}.get(rec.get('basis'))
    rows.append(("Category from " + basis if basis else "Category from your self-report") +
                (", moved one step toward limited by the Schober result." if rec.get('schober_adjusted') else ".") +
                " Holliday & Swart 2021: hamstring flexibility predicts saddle height and bar drop. 2D photo "
                "estimate: camera angle and pose tracking add several degrees of error.")
    for r in rows:
        pdf.multi_cell(0, 5, _latin(f"- {r}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)


def _finish(pdf, output_path):
    data = bytes(pdf.output())
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, 'wb') as fh:
            fh.write(data)
    return data


def _markers_section(pdf, result):
    """'Marker calibration' (src/markers.py): sticker vs markerless angles. Absent for fits without stickers."""
    m = result.get('markers') or {}
    if result.get('mode') != 'video' or not m.get('mode') or m.get('mode') == 'off':
        return
    pdf.section('Marker calibration')
    primary = m.get('used_as_primary')
    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(*(STATUS_RGB['ok'] if primary else STATUS_RGB['watch']))
    pdf.multi_cell(0, 5.5, _latin(
        'Measured from your markers: knee extension, knee bend and the closed hip angle above come from the stickers.'
        if primary else f"Stickers not used: {m.get('reason') or 'not found.'} The markerless angles are used."),
        new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)
    cov = m.get('coverage') or {}
    found = m.get('found') or []
    parts = [f"{lm.capitalize()} {cov[lm] * 100:.0f}%" for lm in ('hip', 'knee', 'ankle', 'shoulder', 'elbow', 'foot')
             if (lm in found or lm in ('hip', 'knee', 'ankle')) and _num(cov.get(lm))]
    pdf.set_font('Helvetica', '', 9)
    pdf.set_text_color(90, 90, 90)
    head = f"{m['colour_label']} stickers" if m.get('colour_label') else 'Stickers'
    pdf.multi_cell(0, 5, _latin(f"{head}. Found in: {', '.join(parts) or '-'} of frames"
                                + (f" (all three leg stickers together {m['leg_coverage'] * 100:.0f}%)."
                                   if _num(m.get('leg_coverage')) else '.')),
                   new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)
    rows = list((m.get('metrics') or {}).values())
    if rows:
        widths = [70, 38, 38, 34]
        pdf.ln(1)
        pdf.set_font('Helvetica', 'B', 9)
        pdf.set_fill_color(246, 246, 222)
        for w, hd in zip(widths, ['Angle', 'Stickers', 'Markerless', 'Offset']):
            pdf.cell(w, 7, hd, border=1, align='C', fill=True)
        pdf.ln()
        pdf.set_font('Helvetica', '', 9)
        for r in rows:
            comp = r.get('comparable', True)
            pdf.cell(widths[0], 6.5, _latin(r.get('label', '') + ('' if comp else ' *')), border=1)
            pdf.cell(widths[1], 6.5, f"{r['marker']:.1f} deg" if _num(r.get('marker')) else '-', border=1, align='C')
            pdf.cell(widths[2], 6.5, f"{r['markerless']:.1f} deg" if _num(r.get('markerless')) else '-', border=1,
                     align='C')
            pdf.cell(widths[3], 6.5, f"{r['offset']:+.1f} deg" if comp and _num(r.get('offset')) else '-', border=1,
                     align='C')
            pdf.ln()
    pdf.set_font('Helvetica', 'I', 8)
    pdf.set_text_color(110, 110, 110)
    pdf.multi_cell(0, 4.2, _latin(
        "Offset = stickers - markerless: this rider's calibration for this camera position and pose engine. "
        "Stickers are used when the hip, knee and ankle stickers are all found in at least 80% of frames and their "
        "pedal-stroke model is sound. Limits: the greater-trochanter sticker slides with the skin, colours that "
        "match clothing or the bike confuse detection, and 2D video still differs from 3D capture by about 2 deg at "
        "the knee (Fonda 2014)." + (" * Ankle range uses the 5th-metatarsal sticker, not the toe." if any(
            not r.get('comparable', True) for r in rows) else '')), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)


KOPS_LABEL = "Knee vs pedal spindle, 3 o'clock"
KOPS_NOTE = ("Knee vs pedal spindle is the knee joint centre against the estimated ball of the foot (reference only): "
             "not the classic KOPS plumb line from the tibial tuberosity, and KOPS itself has no biomechanical "
             "basis (Bontrager; Holliday & Swart 2021 class it as anecdotal).")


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
    if _num(bio.get('knee_at_bdc')):
        et = result.get('effort_targets') or fp.effort_targets((result.get('rider') or {}).get('effort'))
        band = et.get('knee_bdc') or fp.KNEE_BDC_BANDS['low']
        rows.append(('Knee at bottom (180 deg crank)', f"{bio['knee_at_bdc']:.0f} deg",
                     f"ref. {band[0]:g}-{band[1]:g} deg, {et.get('knee_bdc_effort', 'low')} effort "
                     f"({fp.KNEE_BDC_SOURCE})"))
    kops, kops_ref = cleat_mod.kops_display(bio)
    if _num(kops):
        rows.append((KOPS_LABEL, f"{kops:+.0f} mm",
                     '+ = knee ahead; reference only, not graded'
                     + ('; vs found spindle' if kops_ref.startswith('found') else '')))
    cl = bio.get('cleat')
    cleat_note = ''
    if cl:
        if cl.get('accepted') and _num(cl.get('a')):
            ci = cl.get('a_ci') or [None, None]
            off = cl.get('offset_mm')
            rows.append(('Pedal spindle (cleat fore-aft)', f"{100 * cl['a']:.0f}% heel-toe",
                         (f"{off:+.0f} mm vs ball of foot; " if _num(off) else '')
                         + (f"95% range {100 * ci[0]:.0f}-{100 * ci[1]:.0f}%; " if _num(ci[0]) and _num(ci[1]) else '')
                         + f"{cl.get('confidence', '')} confidence"))
            cleat_note = ' Pedal spindle: ' + (cl.get('interpretation') or '')
        else:
            rows.append(('Pedal spindle (cleat fore-aft)', '-', 'not located on this clip; ball of foot assumed'))
            cleat_note = (' Pedal spindle: ' + (cl.get('reason') or '') + ' ' + cleat_mod.CONTEXT)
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
        + (KOPS_NOTE if not kops_ref.startswith('found') else
           KOPS_NOTE.replace('the estimated ball of the foot', 'the pedal spindle located from the foot path'))
        + " Neck vs back: head tilt from the hip-shoulder line (+ = head up). Consistency: robust trend from the first "
        "to the last strokes, flagged only when beyond noise and over 3 deg (2 points of back roundness); a short "
        "clip mostly shows settling in, so film the end of a long interval to see fatigue." + cleat_note),
        new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)


FRONT_STATUS_TXT = {'ok': 'Typical', 'watch': 'Worth a look', 'info': 'For reference', 'na': 'n/a'}
FRONT_STATUS_RGB = {'ok': STATUS_RGB['ok'], 'watch': STATUS_RGB['watch'], 'info': (90, 90, 90), 'na': (120, 120, 120)}


def _fmt_check_value(c):
    unit = c.get('unit') or ''
    sep = '' if unit == '°' else ' '

    def one(v):
        return '-' if v is None else f"{v:.0f}{sep}{unit}" if unit != '°' else f"{v:.1f}{unit}"
    v = c.get('value')
    if isinstance(v, (list, tuple)):
        return ' / '.join(one(x) for x in v)
    txt = one(v)
    ci = c.get('ci')
    if ci and v is not None and all(x is not None for x in ci):
        txt += f" (+/-{(ci[1] - ci[0]) / 2:.0f})"
    return txt


def generate_front_report(result, snapshot_paths, output_path=None, coach_text=None, rider_name=""):
    """PDF for a front-view fit (result['mode'] == 'front'): knee paths, pelvis, sway and findings."""
    fr = result.get('frontal') or {}
    pdf = BikeFitPDF()
    pdf.set_auto_page_break(True, margin=18)
    pdf.add_page()

    pdf.set_font('Helvetica', '', 10)
    who = f"Rider: {rider_name}   |   " if rider_name else ""
    cam = 'behind' if fr.get('camera') == 'rear' else 'in front of'
    pdf.cell(0, 6, _latin(f"{who}Front-view analysis (camera {cam} the rider)   |   {datetime.now():%d %b %Y %H:%M}"),
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    bio = result.get('biomech') or {}
    extras = []
    if bio.get('cadence_rpm'):
        extras.append(f"Cadence {bio['cadence_rpm']:.0f} rpm")
    if bio.get('cycles_detected'):
        extras.append(f"{bio['cycles_detected']} pedal strokes modelled")
    if (result.get('quality') or {}).get('grade'):
        extras.append(f"{result['quality']['grade'].capitalize()} capture quality")
    extras.append(f"Distances in {fr.get('unit_label') or 'mm'}"
                  + (f" (scaled from {fr['scale']['source']})" if (fr.get('scale') or {}).get('source') else ''))
    pdf.set_font('Helvetica', '', 9)
    pdf.set_text_color(90, 90, 90)
    pdf.multi_cell(0, 5, _latin('   |   '.join(extras)), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)

    if 'kneetrace' in snapshot_paths:
        pdf.section('Knee paths, seen from the front')
        pdf.image(snapshot_paths['kneetrace'], x=10, w=190)
        pdf.ln(2)

    order = [k for k in ('ltdc', 'rtdc', 'lbdc', 'rbdc') if k in snapshot_paths]
    if order:
        # Front-view clips are often portrait: size frames so a row stays under ~100 mm,
        # and fit as many per row as the page width allows (2 landscape, 3-4 portrait)
        w = min(93.0, 100.0 * 93.0 / _image_h(snapshot_paths[order[0]], 93.0))
        per_row = max(1, min(len(order), int((190 + 3) // (w + 3))))
        if 3 <= per_row < len(order):   # e.g. four portrait frames: one row of four, not 3 + 1
            per_row = len(order)
            w = (190 + 3) / per_row - 3
        row_h0 = max(_image_h(snapshot_paths[k], w) for k in order)
        if pdf.get_y() + 14 + row_h0 > pdf.page_break_trigger:
            pdf.add_page()   # keep the heading with its first row of images
        pdf.section('Key positions')
        y = pdf.get_y()
        row_h = 0
        for i, k in enumerate(order):
            col = i % per_row
            if col == 0 and i > 0:
                y += row_h + 4
            if col == 0 and y + _image_h(snapshot_paths[k], w) > pdf.page_break_trigger:
                pdf.add_page()
                y = pdf.get_y()
            info = pdf.image(snapshot_paths[k], x=10 + (w + 3) * col, y=y, w=w)
            row_h = max(row_h if col else 0, info.rendered_height)
        pdf.set_y(y + row_h + 4)

    checks = result.get('checks') or []
    if checks:
        pdf.section('Front-view measurements')
        widths = [70, 45, 30]
        pdf.set_font('Helvetica', 'B', 10)
        pdf.set_fill_color(246, 246, 222)
        for w, h in zip(widths, ['Measurement', 'Value', 'Status']):
            pdf.cell(w, 8, h, border=1, align='C', fill=True)
        pdf.ln()
        for c in checks:
            pdf.set_font('Helvetica', '', 9)
            pdf.cell(widths[0], 7, _latin(c['label']), border=1)
            pdf.cell(widths[1], 7, _latin(_fmt_check_value(c)), border=1, align='C')
            st = c.get('status', 'info')
            pdf.set_text_color(*FRONT_STATUS_RGB.get(st, FRONT_STATUS_RGB['na']))
            pdf.cell(widths[2], 7, FRONT_STATUS_TXT.get(st, st), border=1, align='C')
            pdf.set_text_color(0, 0, 0)
            pdf.ln()
        pdf.set_font('Helvetica', 'I', 8)
        pdf.set_text_color(90, 90, 90)
        pdf.multi_cell(0, 4.5, _latin("Knee offsets are measured from the hip-ankle line: + inward toward the top tube, "
                                      "- outward. TDC = knee at its highest point. Only pelvic rock is graded (seated "
                                      "riders roll only a few degrees, Sauer et al. 2007; the 5 deg flag is a "
                                      "heuristic). Knee travel varies 2-8 cm between riders (Ruby et al. 1992, via "
                                      "FitzGibbon et al. 2016), so it is for reference and for comparing your "
                                      "own fits before and after a change."),
                       new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_text_color(0, 0, 0)

    pdf.section('Findings')
    finds = result.get('findings') or []
    if not finds:
        pdf.set_font('Helvetica', '', 10)
        pdf.multi_cell(0, 6, "Not enough clear pedal strokes to describe the knee paths.",
                       new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    for f in finds:
        pdf.set_font('Helvetica', 'B', 10)
        pdf.set_text_color(*FRONT_STATUS_RGB.get(f['severity'], FRONT_STATUS_RGB['info']))
        pdf.multi_cell(0, 6, _latin(f"{FRONT_STATUS_TXT.get(f['severity'], '')}: {f['title']}"),
                       new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_text_color(0, 0, 0)
        pdf.set_font('Helvetica', '', 9.5)
        pdf.multi_cell(0, 5, _latin(f['detail']), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)

    if result.get('warnings'):
        pdf.section('Capture quality notes')
        pdf.set_font('Helvetica', 'I', 9)
        for w in result['warnings']:
            pdf.multi_cell(0, 5, _latin(f"- {w}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    if coach_text:
        pdf.section('Coach notes')
        pdf.set_font('Helvetica', '', 10)
        clean = coach_text.replace('**', '').replace('### ', '').replace('## ', '').replace('# ', '')
        pdf.multi_cell(0, 5.5, _latin(clean))
    return _finish(pdf, output_path)
