from mcp.server.fastmcp import FastMCP
from docx import Document
from docx.shared import Pt,RGBColor,Inches
from typing import Optional
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from nltk.tokenize import PunktSentenceTokenizer
from pydantic import BaseModel, Field
from typing_extensions import Literal
import nltk
import json

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

tokenizer = PunktSentenceTokenizer()
DOC_PATH="DOCUMENTFILE.docx"
STYLE_PATH="customstyles.json"

mcp = FastMCP("mswordfinal")
def load_styles(stylepath): 
    doc=load_document(DOC_PATH)
    with open(stylepath, "r", encoding="utf-8") as f:
        styles_list = json.load(f)
    for style in styles_list:
        style_generator(style,doc)
    doc.save(DOC_PATH)
    
def load_document(doc_path):
    try:
        return Document(doc_path)
    except Exception:
        return Document()

def style_generator(cs,doc):
    styles=doc.styles
    if cs["name"] in styles:
        style = styles[cs["name"]]
    else:
        if cs["style_type"]=="paragraph":
            styletype=WD_STYLE_TYPE.PARAGRAPH
        elif cs["style_type"]=="character":
            styletype=WD_STYLE_TYPE.CHARACTER
        elif cs["style_type"]=="list":
            styletype=WD_STYLE_TYPE.PARAGRAPH
        elif cs["style_type"]=="table":
            styletype=WD_STYLE_TYPE.TABLE
        
        style = styles.add_style(cs['name'], styletype)
        if cs["style_type"] == "paragraph": 
            if cs["alignment"]=="left":
                style.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.LEFT
            elif cs["alignment"]=="center":
                style.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
            elif cs["alignment"]=="justify":
                style.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
            elif cs["alignment"]=="right":
                style.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.RIGHT
            style.paragraph_format.space_after=Pt(cs["spacing_after"])
            style.paragraph_format.space_before=Pt(cs["spacing_before"])
            style.paragraph_format.line_spacing=cs["line_spacing"]
            style.paragraph_format.right_indent=Pt(cs["indent_right"])
            style.paragraph_format.left_indent=Pt(cs["indent_left"])

        if cs['based_on'] and cs['based_on'] in doc.styles:
            style.base_style = styles[cs['based_on']]
        
        font=style.font
        font.name=cs["font_family"]
        font.size=Pt(cs["font_size"])
        font.bold=cs["bold"]
        font.italic=cs["italic"]
        hcode=cs["font_color"]
        font.color.rgb=RGBColor(
            r=int(hcode[1:3],16),
            g=int(hcode[3:5],16),
            b=int(hcode[5:7],16)
            )
        doc.save(DOC_PATH)


@mcp.tool()
def add_paragraph(content:str,style_name:str) -> str :
    """
    Add a paragraph to the Word document.

    Use this tool to insert a new paragraph of text into the document. 
    The paragraph can have a custom paragraph style applied.

    Parameters:
    - content (str): The full text to insert in the new paragraph.
    - style_name (str): Name of a custom paragraph style to apply.

    Returns:
    - str: Confirmation message ("paragraph added").
    """
    doc=load_document(DOC_PATH)
    spans=list(tokenizer.span_tokenize(content))
    sentences=[content[start:end] for start,end in spans]
    paragraph=doc.add_paragraph(style=style_name)
    for sentence in sentences:
        paragraph.add_run(sentence)
    doc.save(DOC_PATH)
    return "paragraph added"

@mcp.tool()
def add_run(content:str,style_name:str)->str:
    """
    Add inline text content to a paragraph as a run.

    Parameters:
    - content (str): The text to insert as an inline run.
    - style_name (str): Name of a custom character style to apply.
    """
    
    doc=load_document(DOC_PATH)

    if not doc.paragraphs:
        para = doc.add_paragraph()
    else:
        para = doc.paragraphs[-1]

    style = doc.styles[style_name] if style_name in doc.styles else None

    if style and style.type == WD_STYLE_TYPE.CHARACTER:
        run = para.add_run(content, style=style.name)
    else:
        run = para.add_run(content)
    
    doc.save(DOC_PATH)
    
    return "run added"

@mcp.tool()
def add_table(content:str,style_name:str):
    """
    adds a table to the document.
    input : a string of table data
    output: confirmation message
    """
    doc=load_document(DOC_PATH)
    def parse_table(text):
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        
        headers = [h.strip() for h in lines[0].split("|")]
        
        rows = []
        for line in lines[1:]:
            row = [cell.strip() for cell in line.split("|")]
            rows.append(row)

        return {
            "column_names": headers,
            "tabledata": rows
        }

    contenttable=parse_table(content)
    col_count=len(contenttable["column_names"])
    table=doc.add_table(rows=1,cols=col_count)
    #table.style=style_name
    table.style="Table Grid"
    name_cells=table.rows[0].cells
    for i,col_name in enumerate(contenttable["column_names"]):
        name_cells[i].text= col_name
    for row in contenttable["tabledata"]:
        row_cells=table.add_row().cells
        for i,value in enumerate(row):
            row_cells[i].text=str(value)
    doc.save(DOC_PATH)
    return "table added"

@mcp.tool()
def add_image(image_name:str,height:str):
    """adds the image based on its name
    input: image_name and its height in stringified int"""
    doc=load_document(DOC_PATH)
    doc.add_picture("fpovxhyuc6641.jpg",height=Inches(3))
    image=doc.paragraphs[-1]
    image.alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.save(DOC_PATH)
    
    return "image added"



if __name__=="__main__":
    #load_styles(stylepath=STYLE_PATH)
    mcp.run(transport="stdio")