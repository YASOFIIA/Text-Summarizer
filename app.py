from flask import Flask, render_template, request, send_file
from summarizer import transformer_summarize, simple_summarize
from docx import Document
from bs4 import BeautifulSoup
import requests
import io
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from  textwrap import wrap


app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    summary = ""
    text = ""
    url = ""
    method = "tfidf"
    input_type = "text"
    error = None

    if request.method == "POST":
        input_type = request.form.get("input_type", "text")
        method = request.form.get("method", "tfidf")

        if input_type == "text":
            text = request.form.get("text", "")
        elif input_type == "url":
            url = request.form.get("url", "")
            try:
                response = requests.get(url)
                soup = BeautifulSoup(response.text, 'html.parser')
                paragraphs = soup.find_all('p')
                text = ' '.join([p.get_text() for p in paragraphs])
            except Exception as e:
                text = "The page could not be loaded."
                error = f"Error loading URL: {str(e)}"

    try:

        if method == "tfidf":
            summary = simple_summarize(text)
        else:
            summary = transformer_summarize(text)

    except Exception as e:
        summary = "An error occurred during summarization."
        error = str(e)

    return render_template("index.html",summary = summary, text = text, url=url, method = method, input_type=input_type,  error=error)

@app.route("/download", methods = ["POST"])
def download():
    summary = request.form["summary"]

    doc = Document()
    doc.add_heading("Text Summary",level=1)
    doc.add_paragraph(summary)

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)

    return send_file(buffer, as_attachment=True, download_name="summary.docx")

@app.route("/download_pdf",methods=["POST"])
def download_pdf():
    summary= request.form["summary"]

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)

    width, height =A4
    x_margin = 40
    y = height - 50

    pdf.setFont("Helvetica",12)
    pdf.drawString(x_margin, y, "Text Summary: ")

    y -=  30
    line_height = 16
    max_width = width -2 * x_margin

    wrapped_lines = wrap(summary, width=100)

    for line in wrapped_lines:
            if y < 50:
                pdf.showPage()
                y = height - 50
            pdf.drawString(x_margin, y, line)
            y -= line_height
    pdf.save()
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name="summary.pdf", mimetype="application/pdf")

if __name__ == "__main__":
    app.run(debug=True)



