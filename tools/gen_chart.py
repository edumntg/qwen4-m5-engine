#!/usr/bin/env python3
"""Generate GitHub-ready SVG progress charts with per-point 5-10 word change descriptions."""
import json
import os
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIST_PATH = os.path.join(ROOT, "benchmarks", "history.json")
OUT_SVG = os.path.join(ROOT, "docs", "perf_progress.svg")

os.makedirs(os.path.dirname(OUT_SVG), exist_ok=True)


def esc(s: str) -> str:
    return (
        s.replace("&", "&amp;")
         .replace("<", "&lt;")
         .replace(">", "&gt;")
         .replace('"', "&quot;")
    )


def render_panel(
    entries,
    key: str,
    title: str,
    subtitle: str,
    color: str,
    fill_id: str,
    x0: float,
    y0: float,
    w: float,
    h: float,
) -> str:
    vals = [float(e[key]) for e in entries]
    n = len(vals)
    vmax = max(vals) * 1.18 if vals else 1.0
    raw_step = vmax / 4.0
    mag = 10 ** int(len(str(int(max(raw_step, 1)))) - 1)
    for mult in (1, 2, 2.5, 5, 10):
        if raw_step <= mag * mult:
            step = mag * mult
            break
    else:
        step = mag * 10
    ymax = step * 4
    while ymax < max(vals) * 1.12:
        ymax += step

    pad_l, pad_r, pad_t, pad_b = 58, 56, 54, 92
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    px0 = x0 + pad_l
    py0 = y0 + pad_t

    out = []
    out.append(
        f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="12" '
        f'fill="#161b22" stroke="#30363d" stroke-width="1"/>'
    )

    best = max(vals) if vals else 0.0
    base = vals[0]
    gain = ((best / base) - 1.0) * 100.0 if base > 0 else 0.0
    gain_str = f"+{gain:.1f}%" if gain > 0.05 else "baseline"
    out.append(
        f'<text x="{x0 + 18}" y="{y0 + 26}" fill="#f0f6fc" font-size="14" '
        f'font-weight="700" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">'
        f'{esc(title)}</text>'
    )
    out.append(
        f'<text x="{x0 + 18}" y="{y0 + 42}" fill="#8b949e" font-size="11" '
        f'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">'
        f'{esc(subtitle)}</text>'
    )

    badge_text = f"{best:.1f} tok/s ({gain_str})"
    bw = max(126, len(badge_text) * 7.2 + 16)
    bx = x0 + w - bw - 14
    out.append(
        f'<rect x="{bx:.1f}" y="{y0 + 13}" width="{bw:.1f}" height="24" rx="12" '
        f'fill="{color}" fill-opacity="0.16" stroke="{color}" stroke-opacity="0.6" stroke-width="1"/>'
    )
    out.append(
        f'<text x="{bx + bw / 2:.1f}" y="{y0 + 29}" text-anchor="middle" fill="{color}" '
        f'font-size="11.5" font-weight="700" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">'
        f'{esc(badge_text)}</text>'
    )

    # Grid lines
    for i in range(5):
        val = ymax * i / 4
        gy = py0 + ph - (val / ymax) * ph
        out.append(
            f'<line x1="{px0:.1f}" y1="{gy:.1f}" x2="{px0 + pw:.1f}" y2="{gy:.1f}" '
            f'stroke="#21262d" stroke-width="1" stroke-dasharray="{"" if i == 0 else "3,3"}"/>'
        )
        out.append(
            f'<text x="{px0 - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" fill="#8b949e" '
            f'font-size="10.5" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">'
            f'{val:.0f}</text>'
        )

    pts = []
    for i, e in enumerate(entries):
        v = float(e[key])
        cx = px0 + pw * 0.5 if n == 1 else px0 + (pw * i) / (n - 1)
        cy = py0 + ph - (v / ymax) * ph
        pts.append((cx, cy, v, e))

    if n >= 2:
        area_pts = (
            f"{pts[0][0]:.1f},{py0 + ph:.1f} "
            + " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)
            + f" {pts[-1][0]:.1f},{py0 + ph:.1f}"
        )
        out.append(f'<polygon points="{area_pts}" fill="url(#{fill_id})"/>')
        line_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)
        out.append(
            f'<polyline points="{line_pts}" fill="none" stroke="{color}" '
            f'stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>'
        )

    wrap_w = max(12, min(18, int((pw / max(n - 1, 1)) / 5.4))) if n > 1 else 26
    for i, (cx, cy, v, e) in enumerate(pts):
        out.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.8" fill="#0d1117" '
            f'stroke="{color}" stroke-width="2.5"/>'
        )
        out.append(
            f'<text x="{cx:.1f}" y="{cy - 10:.1f}" text-anchor="middle" fill="#f0f6fc" '
            f'font-size="11" font-weight="700" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">'
            f'{v:.1f}</text>'
        )
        # Version tag + wrapped 5-10 word change description directly under each point
        tag = f"v{e['iter']}"
        out.append(
            f'<text x="{cx:.1f}" y="{py0 + ph + 16:.1f}" text-anchor="middle" fill="{color}" '
            f'font-size="10.2" font-weight="700" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">'
            f'{esc(tag)}</text>'
        )
        desc = e.get("short_desc", e.get("label", ""))
        lines = textwrap.wrap(desc, width=wrap_w)[:5]
        for li, line in enumerate(lines):
            out.append(
                f'<text x="{cx:.1f}" y="{py0 + ph + 28.5 + li * 10.6:.1f}" text-anchor="middle" '
                f'fill="#8b949e" font-size="8.5" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">'
                f'{esc(line)}</text>'
            )

    return "\n".join(out)


def render_changelog(entries, x0: float, y0: float, w: float) -> tuple[str, float]:
    row_h = 24
    h = 34 + len(entries) * row_h + 10
    out = [
        f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="12" fill="#161b22" stroke="#30363d" stroke-width="1"/>',
        f'<text x="{x0 + 18}" y="{y0 + 23}" fill="#f0f6fc" font-size="12" font-weight="700" '
        f'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">'
        f'Iteration Log (exact optimization per point)</text>',
    ]
    for i, e in enumerate(entries):
        ry = y0 + 44 + i * row_h
        tag = f"v{e['iter']}"
        desc = e.get("short_desc", e.get("notes", ""))
        dec = float(e["decode_tps"])
        pf = float(e["prefill_tps"])
        out.append(
            f'<rect x="{x0 + 18}" y="{ry - 12}" width="28" height="17" rx="5" fill="#21262d" stroke="#30363d"/>'
        )
        out.append(
            f'<text x="{x0 + 32}" y="{ry}" text-anchor="middle" fill="#f0f6fc" font-size="10.5" font-weight="700" '
            f'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">{esc(tag)}</text>'
        )
        out.append(
            f'<text x="{x0 + 56}" y="{ry}" fill="#c9d1d9" font-size="11" '
            f'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">{esc(desc)}</text>'
        )
        out.append(
            f'<text x="{x0 + w - 18}" y="{ry}" text-anchor="end" fill="#8b949e" font-size="11" '
            f'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">'
            f'<tspan fill="#3fb950" font-weight="700">{dec:.1f} tok/s write</tspan>  ·  '
            f'<tspan fill="#58a6ff" font-weight="700">{pf:.1f} tok/s read</tspan></text>'
        )
    return "\n".join(out), h


def main():
    with open(HIST_PATH, "r", encoding="utf-8") as f:
        entries = json.load(f)

    W = 1200
    panel_w = W - 40
    panel_h = 296
    y_p1 = 68
    y_p2 = y_p1 + panel_h + 14
    y_log = y_p2 + panel_h + 14
    log_svg, log_h = render_changelog(entries, 20, y_log, panel_w)
    H = int(y_log + log_h + 18)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <linearGradient id="gradDecode" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#3fb950" stop-opacity="0.32"/>
      <stop offset="100%" stop-color="#3fb950" stop-opacity="0.02"/>
    </linearGradient>
    <linearGradient id="gradPrefill" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#58a6ff" stop-opacity="0.32"/>
      <stop offset="100%" stop-color="#58a6ff" stop-opacity="0.02"/>
    </linearGradient>
  </defs>
  <rect width="{W}" height="{H}" rx="14" fill="#0d1117"/>
  <text x="24" y="32" fill="#f0f6fc" font-size="18" font-weight="700" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">Qwen4-35B-A3B (+ 20B Engram) on Apple M5 16GB — Optimization Progress</text>
  <text x="24" y="50" fill="#8b949e" font-size="11.5" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">Bare-metal C + Metal 4 (MSL 4.0) · Warm 148-tok prefill &amp; 96-tok --bench decode · 10.1–10.7 GB Metal GPU · 0 MB Engram RAM (F_NOCACHE NVMe)</text>
  {render_panel(entries, "prefill_tps", "Reading Speed (Prefill)", "Warm 148-token prompt via M5 GPU Neural Accelerators (tok/s, up to 463.7 tok/s on 252-tok prompts)", "#58a6ff", "gradPrefill", 20, y_p1, panel_w, panel_h)}
  {render_panel(entries, "decode_tps", "Writing Speed (Decode)", "Lossless --bench token generation (tok/s · up to 93.6 tok/s C codegen, 101.5 tok/s code refactoring)", "#3fb950", "gradDecode", 20, y_p2, panel_w, panel_h)}
  {log_svg}
</svg>
'''
    with open(OUT_SVG, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"[gen_chart] Wrote {OUT_SVG} ({len(entries)} iterations, {W}x{H})")


if __name__ == "__main__":
    main()
