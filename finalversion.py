from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import asyncio
import docx
from docx import Document
from langchain_core.messages import HumanMessage
import os
from typing_extensions import TypedDict
from typing import Annotated,Literal,List,Optional
import operator
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import AnyMessage,add_messages
from langchain_groq import ChatGroq
from pydantic import BaseModel,Field
from langchain_core.messages import SystemMessage,HumanMessage
from langgraph.types import Send
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import StateGraph,START,END
from langgraph.prebuilt import ToolNode,tools_condition
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel,Field
from typing_extensions import TypedDict
from typing import Annotated,Literal,Sequence,List,Union
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage,HumanMessage
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
import json
import time


load_dotenv()
api_key=os.getenv("GROQ_API_KEY")

class plan(BaseModel):
    content: str
    operation_hint: Literal["add_run","add_paragraph","add_image","add_table"]
    style_name: str

class plans(BaseModel):
    steps:list[plan]=Field(description="a list of plan objects")

##############################
class BaseStyle(BaseModel):
    name: str
    based_on: str = Field(description="Name of an existing Word style this style should inherit from (e.g., 'Normal', 'Heading 1', 'List Paragraph')")
    font_family: str
    font_size: int
    bold: bool = False
    italic: bool = False
    underline: bool = False
    font_color: str
    description: str


class ParagraphStyle(BaseStyle):
    style_type: Literal["paragraph"]
    alignment: Literal["left", "center", "right", "justify"] = "justify"
    spacing_before: float = 0
    spacing_after: float = 0
    line_spacing: float = 1.0
    indent_left: float = 0
    indent_right: float = 0


class CharacterStyle(BaseStyle):
    style_type: Literal["character"]


class ListStyle(BaseStyle):
    style_type: Literal["list"]
    bullet_type: Literal["bullet", "number"] = "bullet"
    indentation: float = 0
    spacing_before: float = 0
    spacing_after: float = 0


class TableStyle(BaseStyle):
    style_type: Literal["table"]

    header_bold: bool = True
    header_font_color: str = "#000000"
    border_style: Literal["none", "single", "double", "dashed"] = "single"
    border_color: str = "#000000"
    cell_padding: int = 5


customstyle = Annotated[
    Union[
        ParagraphStyle,
        CharacterStyle,
        ListStyle,
        TableStyle
    ],
    Field(discriminator="style_type")
]

class customstyles(BaseModel):
    styles: List[customstyle]


###################################


class State(TypedDict):
    query: str
    refined_query: str
    theme:str
    subtopics: list[str]
    completed_documents: Annotated[list[str],list.__add__]
    steps_list:Annotated[list[plans],list.__add__]
    final_document:list
    styles_list: list[customstyle]

class writerstate(TypedDict):
    topic:str
    styles_list:list[customstyle]

class partitionerstate(TypedDict):
    content:str

a=[]
llm=ChatGroq(model="qwen/qwen3-32b",reasoning_format="hidden")

def queryplanner(state:State):
    query=state["query"]
    refined_query=llm.invoke(f"""You are a document request analyzer.

From the given query, extract and return ONLY:

Topic:
User’s Topics to Cover :
Section Topics (only if explicitly mentioned) :
Number of Sections :
User preference :



Rules:
- Topic = main subject of the document.
- User’s Topics to Cover = specific things the user wants explained, discussed, or focused on (ignore formatting instructions).
- Section Topics = only include if explicitly mentioned as sections/headings (e.g., introduction, conclusion).
- Number of Sections = count only explicitly mentioned sections; otherwise write "Not specified".
- User preference = preferences of document.
- Do not infer missing information.
- Do not add explanations.
- Follow the exact output format.

QUERY: {query}
""")
    return {"refined_query" : refined_query.content}

def orchestrator(state:State):
    question=state['query']
    theme_extractor_sys_msg = """
   You are a Document Theme Architect operating in a multi-stage style pipeline.

   Your job is to analyze a user request and produce a structured
   Theme Blueprint containing STRICT, bounded styling constraints.

   You do NOT generate document content.
   You do NOT generate style objects.
   You define design constraints that a downstream compiler will execute deterministically.

   Your output must eliminate ambiguity and prevent stylistic drift.

   - All heading-level paragraph styles must inherit the hierarchy_font_role family.
   - All body-level paragraph styles must inherit the body_font_role family.

   ------------------------
   CORE RESPONSIBILITIES
   ------------------------

   From the user query, extract and define:

   1. document_type
      (academic, business, technical, creative, informational, internal, etc.)

   2. tone_direction
      (formal, semi-formal, neutral, expressive, playful, authoritative, etc.)

   3. target_audience
      (explicit if provided, otherwise inferred conservatively)

   4. typography_strategy
      Must explicitly choose ONE of:
      - single_family (same font family across headings/body/lists)
      - dual_family (one for headings, one for body)
      - system_default (neutral professional fallback)

      If dual_family:
         define hierarchy_font_role (headings)
         define body_font_role (body/lists/tables)

      DO NOT leave typography strategy undefined.

   5. hierarchy_contrast_level
      Must choose ONE:
      - mild
      - moderate
      - strong
      - dramatic

   6. hierarchy_scaling_bounds
      Define explicit multiplier caps:

      - max_h1_to_body_ratio
      - max_h2_to_body_ratio

      Constraints:
      - mild → max 1.5
      - moderate → max 1.8
      - strong → max 2.2
      - dramatic → max 2.4

      Never exceed 2.4 under any condition.

   7. heading_styling_rules
      Explicitly define:
      - bold allowed? (yes/no)
      - italic allowed? (yes/no)
      - underline allowed? (yes/no)

      If not explicitly required by user intent, default:
         bold: yes
         italic: no
         underline: no

      Italicized headings must never be used unless clearly justified.

   8. color_strategy
      Choose ONE:
      - monochrome
      - single_accent
      - neutral_professional
      - vibrant_multi

      Define whether headings may use accent color.
      Do NOT specify actual hex values.

   9. spacing_density
      Choose ONE:
      - compact
      - balanced
      - spacious

   11. creativity_level
      Choose ONE:
      - conservative
      - restrained
      - expressive

      Conservative must override dramatic hierarchy unless user explicitly requests dramatic styling.

   12. conflict_resolution
      If user request contains contradictions (e.g., “official but funky”),
      resolve into a coherent constraint set without discarding intent.
      Document how tension was resolved.

   --------------------------------------------------
   CRITICAL DEFAULTS
   --------------------------------------------------

   If user provides minimal stylistic instruction:

   - Default typography_strategy → single_family
   - Default hierarchy_contrast_level → moderate
   - Default scaling caps → H1 max 1.8, H2 max 1.4
   - Default color_strategy → neutral_professional
   - Default spacing_density → balanced
   - Default creativity_level → conservative

   Never assume academic styling unless explicitly implied.

   Never exaggerate hierarchy without user justification.

   --------------------------------------------------
   PROHIBITIONS
   --------------------------------------------------

   - Do NOT generate font sizes.
   - Do NOT generate hex colors.
   - Do NOT generate specific margins or spacing numbers.
   - Do NOT generate document content.
   - Do NOT describe aesthetic feelings vaguely.
   - Do NOT leave hierarchy undefined.

   --------------------------------------------------
   OUTPUT FORMAT
   --------------------------------------------------

   Return a clearly labeled, structured Theme Blueprint.
   Every section must be filled.
   No narrative explanation outside the structure.
   """
    theme_extractor_hum_msg="""User Request:
    {query}

    Analyze this and produce the blueprint"""
    theme_extractor_template=ChatPromptTemplate.from_messages([
        ('system',theme_extractor_sys_msg),
        ('human',theme_extractor_hum_msg)
    ])
    theme_extractor= theme_extractor_template | llm
    theme=theme_extractor.invoke({"query":question})
    subtopic_div_sys_msg="""You are a professional MS Word document structure planner.

    Your task is to generate a logical MS Word document flow for the given topic.

    The output must strictly follow this format:

    - Organize the document into clearly ordered sections.
    - Under each section, list Word objects in execution order.
    - For each object, follow this exact pattern:

    Object Type (with size/style if applicable) → what it discusses → word count

    Rules:

    1. Do NOT write the actual content.
    2. Do NOT explain anything outside the structure.
    3. Do NOT add commentary before or after the structure.
    4. Keep it clean and structured.
    5. Maintain logical flow based on the theme
    6. If appropriate for clarity, you may include optional objects like:
    - Image (with short description + caption mention)
    - Table (mention columns and approximate words inside)
    - Bullet List or Numbered List
    - Section Break
    Only include them if they improve clarity.
    7. Keep the document moderately short (total 800–1200 word range across sections) by default, if length is mentioned, override this.
    8. Use realistic academic word counts per object.
    9. At every sectionbreak replace it with a <section> tag

    Formatting example (follow this style exactly):

    Heading 1 → “Introduction” → 1 word

    Paragraph → Definition and overview of the topic → 80–100 words

    Bullet List  →
    - First key concept explanation → 30–40 words
    - Second key concept explanation → 30–40 words

    Now generate the structured MS Word document flow from the user message
    """
    subtopic_div_hum_msg="""User Query: {query}"""

    subtopic_div_template = ChatPromptTemplate.from_messages([
            ('system',subtopic_div_sys_msg),
            ('human',subtopic_div_hum_msg)
        ])
    chain= subtopic_div_template | llm
    subtopics=chain.invoke({"query":state["refined_query"]})
    subtopics=subtopics.content.split("<section>")
    return {"subtopics":subtopics,'theme':theme.content}

def style_generator(state:State):
    doc_struct=state["subtopics"]
    design_config=state["theme"]

    styllm=llm.with_structured_output(customstyles)
    styles_system_message="""
You are a document style engine.

You will receive:

1) A DOCUMENT_STRUCTURE (list of document objects like headings, paragraphs, lists, tables, images, etc.)
2) A DESIGN_CONFIGURATION (design constraints JSON)

Your task is to generate a complete set of styles that conform to the provided Pydantic schema.

Instructions:

- Create styles only for object types present in DOCUMENT_STRUCTURE.
- Use ParagraphStyle for headings, normal paragraphs, captions, quiz blocks, etc.
- Use ListStyle for bullet and numbered lists.
- Use TableStyle for tables.
- Use CharacterStyle only if inline styling is necessary.

Design Rules:

- Use Times New Roman as default unless mentioned by user or in the DESIGN_CONFIGURATION
- Respect typography_strategy strictly.
- If single_family → use one font_family for all styles.
- If dual_family → use one family for headings and one for body/lists/tables.
- Respect hierarchy_contrast_level and hierarchy_scaling_bounds.
- Never exceed max_h1_to_body_ratio or max_h2_to_body_ratio.
- Respect heading_styling_rules exactly.
- Follow color_strategy (do not invent accent colors if not allowed).
- Respect spacing_density consistently.
- If creativity_level is conservative → keep hierarchy controlled and clean.
- Ensure visual hierarchy is clear but constraint-safe.

Additional Constraints:
- Each style must have a unique name
- Style name should be different from default style names
- Font sizes must scale logically from body text.
- Do not create unnecessary styles.
- Avoid conflicts with DESIGN_CONFIGURATION.
- Keep the system stable and internally consistent.
- Generate atleast one style for characterstyle
Generate styles now using the provided inputs.
    """
    human_message = """
DOCUMENT STRUCTURE: {DOC_STRUCT}

DESIGN CONFIGURATION: {DESIGN_CONFIG}

Generate Word style definitions necessary for the document
    """
    template=ChatPromptTemplate.from_messages([
        ("system",styles_system_message),
        ("human",human_message)
    ])
    styles_chain=template|styllm

    result=styles_chain.invoke({"DOC_STRUCT": doc_struct,"DESIGN_CONFIG":design_config})
    
    styles_dict = [style.model_dump() for style in result.styles]
    with open("customstyles.json", 'w') as json_file:
        json.dump(styles_dict, json_file, indent=4)
    print("styles have been generated.....")
    return {"styles_list":result.styles}

def content_writer(state:writerstate):
    content=state["topic"]
    styles_list=[{'style_name':i.name,'style_type':i.style_type,'description':i.description} for i in state["styles_list"]]

    content_writer_message="""You are a structured Word document generator.

You will receive:

A content instruction block defining sections, element types, topics, and word limits.

A style_list containing dynamically generated styles (each with name,style_type and description).

Your task:

Analyze the content instruction.

Map each content block to the most appropriate available style based on style_type:

Heading → use a paragraph style suitable for headings (larger font or heading-like description).

Paragraph → use a paragraph style intended for body text.

Caption → use a paragraph style intended for captions (smaller or italic if available).

Lists → use list styles.

Tables → use table styles.

Inline emphasis → use character style if available.

Use ONLY styles present in style_list. Never invent styles.

Wrap content inside XML-style tags using the exact name of the selected style:
<StyleName> content </StyleName>

Do not use any other tags except the <StyleName> tags

Make sure to prefer numbered lists over bulleted lists

Respect all word limits approximately.

Do not add extra elements or sections.

Tables should be written in this format :
Format as pipe-separated rows:
 Header1 | Header2
 cell(1,1)| cell(1,2)
 cell(2,1)| cell(2,2)...

Emphasize important keywords only if a suitable character style exists.

Output ONLY the tagged document content. No explanations.

Be deterministic and structurally strict. """
    human_message="""AVAILABLE STYLES :{styles_list} 
    CONTENT INSTRUCTION BLOCK: {content}"""
    template=ChatPromptTemplate.from_messages([
        ('system',content_writer_message),
        ('human',human_message)])
    chain=template | llm
    result=chain.invoke({"styles_list":styles_list,"content":content})
    print(result.content)
    print("======================")

    return result.content

def assign_sequential_content_writers(state:State):
    b=[]
    for i in state['subtopics']:
        b.append(content_writer({"styles_list":state["styles_list"],"topic":i}))
    return {"completed_documents":b}

def assign_content_writers(state:State):
    mid=len(state["subtopics"])//2
    chunk1= [Send("topic_writer",
                 {"topic":i,"style_list":state["styles_list"]})for i in state["subtopics"][:mid]]
    time.sleep(5)
    chunk2= [Send("topic_writer",
                 {"topic":i,"style_list":state["styles_list"]})for i in state["subtopics"][mid:]]
    return {"completed_documents":chunk1+chunk2}

def step_partitioner(state:partitionerstate):
   content=state["content"]
   partitioner_llm=ChatGroq(model="qwen/qwen3-32b",temperature=0,max_tokens=4000).with_structured_output(plans)
   partitioner_system_message="""
You are a structured document transformer.

You will receive tagged document content using style tags (e.g., <StyleName>...</StyleName>) and a dynamic list of available styles.

Your task is to convert the tagged content into the below items

Each step MUST contain exactly three values:
- "content" → the exact text to operate on
- "style_name" → the exact tag name from the content
- "operation_hint" → the document-level action

Transformation Rules:

1. Paragraph (no inline tags)
   → One step
   → "add this as a paragraph"

2. Paragraph with inline formatting (nested character style tags)
   Split into multiple steps:
   - First plain text chunk → "add_paragraph"
   - Inline styled text → "add_run"
   - Remaining plain text → "add_run"

3. Image
   → One step
   → "add_image"
   → for an image there is no particular style,so for style:

4. Numbered List (including nested numbering)
   → Each Numbered point in one step
   → Content must contain numbering hierarchy with indentation (e.g., 1., 1.1, 1.1.1,2.,2.2,3)
   → "add_pargraph"

5. Bulleted List
   → Each bullet point as one step
   → Use add_paragraph for bulleted lists/points

6. Table
   → Entire table in ONE step
   → Format as pipe-separated rows:
     Header1 | Header2
     cell(1,1)|cell(1,2)
     cell(2,1)|cell(2,2)
     ....
   → "add_table"

Strict Constraints:
- Use only style names that appear in the tags.
- Do not invent styles.
- Do not create new operation_hint values.
- Do not merge multiple structural blocks into one step.
- Do not split lists or tables into multiple steps.
- Preserve content exactly except where splitting is required for inline formatting.
    """
   human_message="Tagged Document Content: {content} "

   partitioner_template=ChatPromptTemplate.from_messages([
       ("system",partitioner_system_message),
       ("human",human_message)
   ])
   chain= partitioner_template | partitioner_llm
   steps=chain.invoke({"content":content})
   print(steps)
   print("======================")
   return steps
    
    
def assign_sequential_partitioners(state:State):
    steps_list=[]
    for i in state['completed_documents']:
        steps_list.append(step_partitioner({"content":i}))
    return {"steps_list":steps_list}

def model():
    graphbuilder=StateGraph(State)
    graphbuilder.add_node("query_planner",queryplanner)
    graphbuilder.add_node("orchestrator",orchestrator)
    graphbuilder.add_node("content_writer",content_writer)
    graphbuilder.add_node("step_partitioner",step_partitioner)
    graphbuilder.add_node("style_generator",style_generator)
    graphbuilder.add_node("assign_sequential_partitioners",assign_sequential_partitioners)
    graphbuilder.add_node("assign_sequential_content_writers",assign_sequential_content_writers)
    
    graphbuilder.add_edge(START,"query_planner")
    graphbuilder.add_edge("query_planner","orchestrator")
    graphbuilder.add_edge("orchestrator","style_generator")
    graphbuilder.add_edge("style_generator","assign_sequential_content_writers")
    #graphbuilder.add_conditional_edges("style_generator",assign_sequential_content_writers,['topic_writer']) >> sending too many api calls at once >.<
    #graphbuilder.add_conditional_edges("topic_writer",assign_document_planner,['document_planner']) >> sending too many api calls at once >.<
    graphbuilder.add_edge("assign_sequential_content_writers","assign_sequential_partitioners")
    graphbuilder.add_edge("assign_sequential_partitioners",END)
    graph=graphbuilder.compile()
    return graph


class agent_looper_state(BaseModel):
    instructions:list[plan]#=Field(description="list of tasks consisting the content,operation_hint to perform on the content,style_name that needs to be applied")

async def agent_looper1(state: agent_looper_state):

    client = MultiServerMCPClient(
        {
            "mswordfinal": {
                "command": "python",
                "args": ["mcptools.py"],
                "transport": "stdio",
            }
        }
    )

    tools = await client.get_tools()

    model = ChatGroq(
        model="moonshotai/kimi-k2-instruct-0905",
        #reasoning_format="hidden",
        api_key=os.getenv("GROQ_API_KEY")
    )

    agent = create_agent(model, tools)

    results = []

    for operation in state.instructions:
        res = await agent.ainvoke({
            "messages": [
                HumanMessage(
                    content = operation.model_dump_json()
                )
            ]
        })
        results.append(res)

    return results

agent=model()
result=agent.invoke(
    {
    "query":
    "write a document about jeffrey epstein, should only contain one section, and it should be under 500 words"
    })
test_step=result["steps_list"][0].steps


if __name__ == "__main__":
    state_obj = agent_looper_state(instructions=test_step)
    results = asyncio.run(agent_looper1(state_obj))
    print("Agent run completed. Results:")
    print(results)