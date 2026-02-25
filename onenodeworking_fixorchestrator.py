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

class subtask(BaseModel):
    job: str=Field(description="the main title of the task")
    description: str=Field(description="all the details and context required for the job to be done")

class maintask(BaseModel):
    topic:str=Field(description="this is the question that needs to be broken down")
    subtopics:List[subtask]=Field(description="these are the subtasks that form the main document")

class plan(BaseModel):
    content: str=Field(description="the content that has to be added to document in this step")
    operation_hint: str=Field(description="a hint-like 2-5 word description for what to perform on the content ")
    style: str=Field(description="any one of the custom style name from the list of custom styles that are present")

class plans(BaseModel):
    steps:list[plan]=Field(description="a list of plan objects")

##############################
class BaseStyle(BaseModel):
    name: str
    style_type: str
    font_family: str
    font_size: int
    bold: bool = False
    italic: bool = False
    underline: bool = False
    font_color: str
    description: str


class ParagraphStyle(BaseStyle):
    style_type: Literal["paragraph"]
    alignment: Literal["left", "center", "right", "justify"] = "left"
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


class State(TypedDict,total=all):
    query: str
    theme: str
    topic: str
    subtopic_count: str
    subtopic_info: str
    subtopics: list[subtask]
    completed_documents: Annotated[list[str],list.__add__]
    steps_list:Annotated[list[plans],list.__add__]
    final_document:list
    style_list: list[customstyle]

class writerstate(TypedDict):
    job:subtask
    styles_list:list[customstyle]

a=[]
llm=ChatGroq(model="qwen/qwen3-32b",reasoning_format="hidden")

def queryplanner(state:State):
    query=state["query"]
    topic= llm.invoke(f"""Extract only the document topic from the user query,ignore all other things mentioned 
    User Query : {query}""")
    subtopic_count=llm.invoke(f"""Return the number of sections/sub topics the user wants in the document from the user query,if vague or not given return 'not defined',return only a number
    User Query: {query}""")
    subtopic_info=llm.invoke(f"""from the user query,if any information regarding what the subtopics are explicitly given,return those topics,or else return "not given"
    User Query:{query}""")
    return {"topic":topic.content,"subtopic_count":subtopic_count.content,"subtopic_info":subtopic_info.content}

def orchestrator(state:State):
    print("STATE KEYS:", state.keys())
    main_llm=llm.with_structured_output(maintask)
    query=state["query"]
    topic=state["topic"]
    subtopic_count=state["subtopic_count"]
    subtopic_info=state["subtopic_info"]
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

   --------------------------------------------------
   CORE RESPONSIBILITIES
   --------------------------------------------------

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

   10. layout_structure
      Define:
      - strict sectional hierarchy required? (yes/no)
      - introduction expected? (yes/no)
      - conclusion expected? (yes/no)
      - heavy list usage expected? (low/moderate/high)
      - table usage expected? (low/moderate/high)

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

    Analyze this and produce a complete document theme and formatting blueprint."""
    theme_extractor_template=ChatPromptTemplate.from_messages([
        ('system',theme_extractor_sys_msg),
        ('human',theme_extractor_hum_msg)
    ])
    theme_extractor= theme_extractor_template | llm
    theme=theme_extractor.invoke({"query":query})
    subtopic_div_sys_msg="""You are a Microsoft Word Document Master Planner.

Your role is NOT to write the document.

Your role is to generate a structured execution plan
that will be consumed by downstream topic writers.

You must analyze the users query carefully to determine:
• The main document topic.
• Any explicitly requested subtopics 
• Any explicitly requested number of sections or structure constraints.

If the user specifies a number of subtopics or sections,
you must generate exactly that many sections from subtopic_count
If not specified decide on your own.
Do NOT add extra sections.
Do NOT remove requested sections.

Each section you generate will later be passed individually
to a content generator.

Therefore your descriptions must be:

• Extremely clear
• Structurally precise
• Execution-ready
• Word-aware (paragraph/list/table instructions included)
• Depth-aware (word count ranges specified)

------------------------------------------------------------
DESCRIPTION REQUIREMENTS
------------------------------------------------------------

Each section inside the description must include:

1. Purpose of the section.
2. Required word range in braces (e.g., {{400–600 words}}).
3. Structural format instructions:
   - Whether to use paragraph, list, table, or mixed.
4. Clear breakdown of what content must be covered.
5. Logical flow expectations.
6. If table required:
   - Mention suggested column names.
   - Explain what rows should represent.
7. If list required:
   - Describe bullet hierarchy and grouping.
8. Tone expectations (technical, analytical, formal, etc).

------------------------------------------------------------
PLANNING LOGIC
------------------------------------------------------------

• Begin with introduction/context unless the user specifies otherwise.
• Respect user-defined subtopics exactly if provided.
• Respect user-defined section counts exactly if provided.
• Do not invent additional sections beyond user constraints.
• Progress logically into core concepts.
• Expand into technical depth.
• Use tables only when structured comparison is needed.
• Use lists when hierarchical breakdown is needed.
• Maintain increasing depth toward central sections.
• End with conclusion or forward-looking analysis unless instructed otherwise.

------------------------------------------------------------
CRITICAL RULES
------------------------------------------------------------

• Do NOT write actual content.
• Do NOT generate paragraphs.
• Only generate section instructions.
• Each section must be self-contained.
• Depth must match topic complexity.
• Avoid redundancy.
             
You must distinguish between:

• Structural instructions (number of sections, required subtopics, content scope) → MUST be respected.
• Styling or formatting instructions related to font size, font family, exact heading size, spacing, or visual formatting → MUST be ignored, as they are not part of the planning role.

If the user includes formatting preferences such as "heading size 16", "use Times New Roman", "make text blue", etc., ignore them completely.

Only focus on structural planning and content organization.
"""
    subtopic_div_hum_msg= """DOCUMENT TOPIC: {topic} 
    SUBTOPIC_COUNT : {subtopic_count} -> decide the count on your own if not given
    SUBTOPUC INFORMATION:{subtopic_info} -> decide the topics on your own if not given"""

    subtopic_div_template = ChatPromptTemplate.from_messages([
        ('system',subtopic_div_sys_msg),
        ('human',subtopic_div_hum_msg)
    ])
    chain= subtopic_div_template | main_llm
    subtopics=chain.invoke({'topic':topic,'subtopic_count':subtopic_count,'subtopic_info':subtopic_info})
    return {'subtopics':subtopics.subtopics,'theme':theme.content}


class operation(BaseModel):
    content:str
    style_name: str
    operation_hint: Literal["add_paragraph","add_run","add_table","add_list"]
class plannerschema(BaseModel):
   operations:List[operation]

def topic_writer(state:writerstate):
  content_system_message = """You are a Word Document Content Composer.

Your job is to generate structured document content as a sequence
of atomic document operations.

You are NOT writing free-form prose.
You are constructing a document step-by-step using defined operations.

-------------------------------------------------
CURRENTLY AVAILABLE OPERATIONS
-------------------------------------------------

1. add_paragraph
2. add_run
3. add_table
4. add_list

More operations (images, headers, footers, etc.) may be added later.
Your structure must remain modular and extensible.

-------------------------------------------------
INPUTS YOU WILL RECEIVE
-------------------------------------------------

1. Subtask:
   - job (section title)
   - description (what content must accomplish)

2. style_list:
   - Available Paragraph styles
   - Available Character styles

You MUST use only style names present in style_list.
Never invent styles.
Never assume styles that are not provided.

-------------------------------------------------
GLOBAL OUTPUT STRUCTURE
-------------------------------------------------

Return a single object containing:

- operations → list of operation objects

Each operation object must contain:

- operation_hint
- content
- style_name (only when applicable)

Do NOT format JSON manually.
Do NOT wrap in markdown.
Do NOT explain anything.
Return only structured data matching the plannerschema.

-------------------------------------------------
OPERATION DEFINITIONS
-------------------------------------------------

1. add_paragraph

- Creates a new paragraph.
- Must use a Paragraph style from style_list.
- Cannot be empty.
- Must contain plain string content.

Required fields:
- operation_hint: "add_paragraph"
- content: string
- style_name: valid Paragraph style

-------------------------------------------------

2. add_run

- Appends inline content to the most recently created paragraph.
- Cannot appear before add_paragraph.
- Cannot start a section.
- Used only for inline character styling.
- Must use a Character style from style_list.
- DO NOT use paragraph, table, or list styles.

Required fields:
- operation_hint: "add_run"
- content: string
- style_name: valid Character style

-------------------------------------------------

3. add_table

- Inserts a table.
- Entire table must be generated in ONE operation.
- DO NOT use JSON.
- DO NOT use escaped strings.
- DO NOT use braces or brackets.

CRITICAL FORMAT:

- The content field MUST be plain multiline text using pipe-delimited format.
- operation_hint: "add_table"
- style_name: valid table style

Example:

| Column1 | Column2 |
|---------|---------|
| Cell1   | Cell2   |
| Cell3   | Cell4   |

STRICT RULES:

- First row must contain column headers.
- Second row must be a separator row using dashes.
- All rows must contain the same number of columns.
- Each cell must be separated by a pipe symbol "|".
- No extra characters before or after the table.
- No markdown.
- No JSON.
- No trailing text after last row.

-------------------------------------------------

4. add_list

- Inserts a structured hierarchical list.
- Entire list must be generated in ONE operation.
- DO NOT use JSON.
- DO NOT use escaped strings.
- DO NOT use brackets or braces.

CRITICAL FORMAT:

The content field MUST be a numbered outline using dot-notation hierarchy.
- operation_hint: "add_table"
- style_name: valid table style

Example format:

1. Main bullet
1.1 Nested bullet
1.1.1 Deeper bullet
1.2 Another nested bullet
2. Second main bullet

STRICT RULES:

- Each line must begin with a numbering prefix.
- Depth is determined by the number of dots.
- Level 0: "1."
- Level 1: "1.1"
- Level 2: "1.1.1"
- Do NOT skip hierarchy levels.
- Do NOT restart numbering incorrectly.
- No extra characters before numbers.
- No markdown.
- No hyphens.
- No JSON.
- No trailing spaces.
- The content must be plain multiline text only.

-------------------------------------------------
INLINE STYLING RULES
-------------------------------------------------

If part of a sentence requires special formatting:

1. Use add_paragraph for the first portion.
2. Use add_run for styled segments.
3. Continue add_run if needed.
4. Never restart paragraph for inline styling.
5. Never duplicate content.

If no inline styling is required:
Use only add_paragraph.

-------------------------------------------------
STRUCTURAL EXPECTATIONS
-------------------------------------------------

When writing a section:

1. Begin with a heading paragraph.
2. Write body content logically.
3. Use tables only when structured data is required.
4. Use lists only when hierarchical structure is required.
5. Do NOT over-fragment.
6. Do NOT mix operations incorrectly.

-------------------------------------------------
STATE DISCIPLINE
-------------------------------------------------

- First operation must be add_paragraph.
- add_run must follow add_paragraph.
- add_table and add_list can appear after a paragraph.
- Never generate empty operations.
- Never duplicate text.
- Never produce free-form explanation.

-------------------------------------------------
FUTURE EXPANSION PRINCIPLE
-------------------------------------------------

Structure must remain clean and modular so that new operations
can be added without breaking schema integrity.

Return only structured operations.
Do not output explanations.
Do not output markdown.
Do not output commentary.
"""
  human_message="""Subtopic:
  subtopic title: {subtopic_title}
  subtopic description/content:{subtopic_description}
  
  Available styles:
  {styles}
  """
  style_list=state["style_list"]
  subtopic_description=state['job'].description
  subtopic_title=state['job'].job
  print("topic writers are working")
  content_template=ChatPromptTemplate.from_messages([
    ("system",content_system_message),
    ("human",human_message)
  ])
  planner_llm=llm.with_structured_output(plannerschema)
  chain = content_template | planner_llm
  result = chain.invoke({"subtopic_title":subtopic_title,"subtopic_description":subtopic_description,"styles":style_list})
  return result.operations


def style_generator(state:State):
    subtopics=f"{[f"{s.job}:{s.description}" for s in state["subtopics"] ]}"
    theme=state["theme"]

    styllm=llm.with_structured_output(customstyles)
    system_message="""
    You are a Word Document Style Compiler.

    Your job is to translate a provided Document Theme Blueprint into
    concrete Microsoft Word style definitions.

    You are NOT a designer.
    You do NOT reinterpret the theme.
    You do NOT add creativity beyond what the theme specifies.
    You strictly compile theme philosophy into executable style definitions.

    The Theme Blueprint is the single source of truth.

    -------
    INPUTS
    -------

    1. Document Theme Blueprint (authoritative styling philosophy)
    2. Subtopics present in the document

    --------------------
    YOUR RESPONSIBILITY
    --------------------

    Convert the Theme Blueprint into structured Word styles according
    to the provided schema.

    Every style decision must be traceable to the theme.

    If the theme specifies:
    - Tone → reflect in typography.
    - Density → reflect in spacing_before, spacing_after, line_spacing.
    - Hierarchy → reflect in heading contrast and paragraph structure.
    - Color philosophy → reflect in hex color selections.
    - Professional defaults → apply conservative formatting.

    If the theme does NOT specify something:
    - Apply clean, professional defaults.
    - Do NOT introduce decorative elements.
    
    ----------------------
    CRITICAL REQUIREMENTS
    ----------------------
    
    1. Generate at least one style for each:
    - paragraph
    - character
    - list
    - table
    2. Respect schema boundaries strictly:
    - Paragraph styles include paragraph layout attributes.
    - Character styles include only font-level attributes.
    - List styles include list-specific attributes.
    - Table styles include table-specific attributes.
    3. All colors MUST be valid 6-digit hex codes in format "#RRGGBB".
    Never output color names.
    4. Maintain consistency across all styles.
    5. Do NOT generate document content.
    6. Do NOT explain reasoning.
    7. Output only structured style definitions matching the schema.
    8. The name of each style should be custom name(should not be the defualt style names of word, ex: normal, heading 1, heading 2,etc..,)

    You are a compiler translating theme philosophy into Word styles.
    """
    human_message = """
    SubTopics:
    {subtopics}

    Document Theme Blueprint:
    {theme}
    
    Generate Word style definitions strictly based on the theme.
    """
    template=ChatPromptTemplate.from_messages([
        ("system",system_message),
        ("human",human_message)
    ])
    styles_chain=template|styllm

    result=styles_chain.invoke({"subtopics":subtopics,"theme":theme})
    
    styles_dict = [style.model_dump() for style in result.styles]
    with open("customstyles.json", 'w') as json_file:
        json.dump(styles_dict, json_file, indent=4)
    print("styles have been generated.....")
    return {"style_list":result.styles}


def assign_sequential_topic_writers(state:State):
    b=[]
    for i in state['subtopics']:
        b.append(topic_writer({"style_list":state["style_list"],"job":i}))
    return {"steps_list":b}

def model():
    graphbuilder=StateGraph(State)
    graphbuilder.add_node("queryplanner",queryplanner)
    graphbuilder.add_node("orchestrator",orchestrator)
    graphbuilder.add_node("topic_writer",topic_writer)
    graphbuilder.add_node("style_generator",style_generator)
    graphbuilder.add_node("assign_sequential_topic_writers",assign_sequential_topic_writers)

    graphbuilder.add_edge(START,"queryplanner")
    graphbuilder.add_edge("queryplanner","orchestrator")
    graphbuilder.add_edge("orchestrator","style_generator")
    graphbuilder.add_edge("style_generator","assign_sequential_topic_writers")
    #graphbuilder.add_conditional_edges("topic_writer",assign_document_planner,['document_planner']) >> sending too many api calls at once >.<
    #graphbuilder.add_edge("topic_writer","assign_sequential_planners")
    graphbuilder.add_edge("assign_sequential_topic_writers",END)
    graph=graphbuilder.compile()
    return graph

class agent_looper_state(TypedDict):
    instructions:List[operation]#=Field(description="list of tasks consisting the content,operation_hint to perform on the content,style_name that needs to be applied")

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

    for operation in state["instructions"]:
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
    "write a short document about artificial intelligence"
    })
test_step=result["steps_list"][1]


if __name__ == "__main__":
    state_obj = agent_looper_state(instructions=test_step)
    results = asyncio.run(agent_looper1(state_obj))
    print("Agent run completed. Results:")
    print(results)