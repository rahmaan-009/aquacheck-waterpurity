"""
AquaCheck AI — Pure Python + Pure HTML Web App (ZERO JavaScript)
Ideal for Class 12 CBSE Viva when only Python and HTML are allowed.

Run:
    python pure_python_html_app.py
Open http://localhost:8000 in your browser.
"""

import base64
import html
import os
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from analyzer import analyze_water_image

HOST = "0.0.0.0"
PORT = int(os.environ.get("PORT", "8000"))


def parse_multipart(content_type: str, body: bytes) -> dict:
    """Parse multipart/form-data using Python's built-in email.parser (Python 3.8-3.14+)."""
    raw_msg = (
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    )
    msg = BytesParser(policy=default).parsebytes(raw_msg)
    fields = {}
    if msg.is_multipart():
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            payload = part.get_payload(decode=True) or b""
            filename = part.get_filename()
            if filename is not None:
                fields[name] = {"filename": filename, "data": payload}
            else:
                fields[name] = payload.decode("utf-8", errors="replace").strip()
    return fields


def render_html(result: dict = None, img_b64: str = "", error: str = "") -> str:
    result_block = ""
    if error:
        result_block = f"""
        <table width="100%" cellpadding="14" cellspacing="0" border="1" bgcolor="#ffe4e6" bordercolor="#fda4af">
          <tr><td><font color="#9f1239"><b>Error:</b> {html.escape(error)}</font></td></tr>
        </table><br>
        """
    elif result:
        bg_map = {"safe": "#ecfdf5", "caution": "#fffbeb", "unsafe": "#fff1f2"}
        fg_map = {"safe": "#065f46", "caution": "#92400e", "unsafe": "#9f1239"}
        bg = bg_map.get(result["verdict_level"], "#f8fafc")
        fg = fg_map.get(result["verdict_level"], "#0f172a")
        img_tag = (
            f'<img src="data:image/png;base64,{img_b64}" width="220" alt="Uploaded Water Sample"><br>'
            if img_b64
            else ""
        )
        result_block = f"""
        <table width="100%" cellpadding="16" cellspacing="0" border="1" bgcolor="{bg}" bordercolor="#cbd5e1">
          <tr>
            <td>
              <font size="4" color="{fg}"><b>Verdict: {html.escape(result['verdict'])}</b></font><br><br>
              {html.escape(result['advice'])}
            </td>
          </tr>
        </table>
        <br>
        <table width="100%" cellpadding="10" cellspacing="0" border="1" bgcolor="#ffffff" bordercolor="#cbd5e1">
          <tr bgcolor="#f1f5f9">
            <th align="left">Parameter</th>
            <th align="left">Measured Value</th>
            <th align="left">BIS IS 10500:2012 Standard</th>
          </tr>
          <tr>
            <td><b>Purity Score</b></td>
            <td>{result['purity_score']}%</td>
            <td>Higher optical clarity is safer</td>
          </tr>
          <tr>
            <td><b>Estimated pH</b></td>
            <td>{result['estimated_ph']}</td>
            <td>6.5 – 8.5 (No relaxation)</td>
          </tr>
          <tr>
            <td><b>Optical Clarity / Turbidity</b></td>
            <td>{html.escape(result['clarity_status'])}</td>
            <td>1 NTU (Acceptable) / 5 NTU (Permissible)</td>
          </tr>
          <tr>
            <td><b>Dominant Color (RGB / Hex)</b></td>
            <td><font color="{result['dominant_hex']}">&#9632;</font> {result['dominant_hex']} {result['dominant_rgb']} ({html.escape(result['color_label'])})</td>
            <td>Colorless / &le; 5 Hazen units</td>
          </tr>
          <tr>
            <td><b>Analysis Mode &amp; Confidence</b></td>
            <td>{html.escape(result['mode_used'])} ({result['confidence_pct']}%)</td>
            <td>Colorimetric k-NN + ROI Texture</td>
          </tr>
        </table>
        <br>
        {img_tag}
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>AquaCheck AI — Pure Python &amp; HTML (CBSE Class 12)</title>
</head>
<body bgcolor="#f8fafc">
  <center>
    <table width="760" cellpadding="20" cellspacing="0" border="0" bgcolor="#ffffff">
      <tr>
        <td>
          <h2>AquaCheck AI — Water Purity &amp; pH Checker</h2>
          <p><font color="#475569">Class 12 CBSE AI Project &bull; Built using <b>100% Python + Pure HTML</b> (Zero JavaScript)</font></p>
          <hr>
          {result_block}
          <form action="/analyze" method="POST" enctype="multipart/form-data">
            <table width="100%" cellpadding="10" cellspacing="0" border="1" bordercolor="#e2e8f0" bgcolor="#f8fafc">
              <tr>
                <td><b>1. Upload Water or pH Strip Image:</b></td>
                <td><input type="file" name="image" accept="image/*" required></td>
              </tr>
              <tr>
                <td><b>2. Analysis Mode:</b></td>
                <td>
                  <select name="mode">
                    <option value="auto">Auto-Detect</option>
                    <option value="water">Water Sample Photo</option>
                    <option value="strip">Universal pH Strip</option>
                  </select>
                </td>
              </tr>
              <tr>
                <td><b>3. Water Source:</b></td>
                <td>
                  <select name="source_type">
                    <option value="unknown">Unknown / Auto</option>
                    <option value="ro">RO / Filtered</option>
                    <option value="tap">Municipal Tap</option>
                    <option value="borewell">Borewell / Well</option>
                    <option value="seawater">Sea / Salt Water</option>
                  </select>
                </td>
              </tr>
              <tr>
                <td><b>4. Optional TDS (ppm):</b></td>
                <td><input type="number" name="tds_ppm" min="0" max="50000" placeholder="e.g. 150"></td>
              </tr>
              <tr>
                <td colspan="2" align="center">
                  <button type="submit"><b>Analyze Water Sample</b></button>
                </td>
              </tr>
            </table>
          </form>
          <p><font size="2" color="#64748b"><b>Scientific Note:</b> Optical colorimetry detects pH strips and visible turbidity. Dissolved colourless salt (NaCl) requires a TDS meter (&le; 500 ppm acceptable per BIS IS 10500:2012).</font></p>
        </td>
      </tr>
    </table>
  </center>
</body>
</html>
"""


class PureHtmlHandler(BaseHTTPRequestHandler):
    def _send_html(self, status: int, content: str):
        body = content.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send_html(200, render_html())

    def do_POST(self):
        if self.path != "/analyze":
            self._send_html(404, render_html(error="Invalid route"))
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            ctype = self.headers.get("Content-Type", "")
            fields = parse_multipart(ctype, body)
            img_field = fields.get("image")
            if not isinstance(img_field, dict) or not img_field.get("data"):
                self._send_html(400, render_html(error="Please select a valid image file."))
                return

            mode = fields.get("mode", "auto")
            source_type = fields.get("source_type", "unknown")
            tds_raw = fields.get("tds_ppm", "")
            tds_ppm = float(tds_raw) if tds_raw else None

            res = analyze_water_image(
                img_field["data"], mode=mode, tds_ppm=tds_ppm, source_type=source_type
            )
            img_b64 = base64.b64encode(img_field["data"]).decode("ascii")
            self._send_html(200, render_html(result=res, img_b64=img_b64))
        except Exception as exc:
            self._send_html(400, render_html(error=str(exc)))


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), PureHtmlHandler)
    print(f"Pure Python+HTML Server running at http://localhost:{PORT}")
    server.serve_forever()
