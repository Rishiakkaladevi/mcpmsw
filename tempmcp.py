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
from typing import Annotated,Literal,List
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
from typing import Annotated,Literal,Sequence,List
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage,HumanMessage
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser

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
    operation: str=Field(description="a single atomic mcp tool call that has to be performed on content")
    style: str=Field(description="any one of the custom style name from the list of custom styles that are present")

class plans(BaseModel):
    steps:list[plan]=Field(description="a list of plan objects")

class customstyle(BaseModel):
    style_name: str = Field(description="Name of the custom style. Must NOT match default Word styles like 'Normal', 'Heading 1', etc.and keep them unique")
    font_name: str = Field(description="Font name to apply. Must be a valid default Microsoft Word font (e.g., 'Calibri', 'Times New Roman').")
    font_size: int = Field(gt=0, description="Font size in points (must be a positive integer).")
    base_style_name: str = Field(description="Exact name of an existing Word base style (e.g., 'Normal', 'Heading 1', 'Body Text').")
    style_type: Literal["paragraph", "character", "table", "list"] = Field(description="Type of style. NOTE: 'list' is implemented internally as a paragraph style in Word.")
    bold: bool = Field(description="Whether the style text should be bold.")

class customstyles(BaseModel):
    styles:List[customstyle]

class State(TypedDict):
    query: str
    subtopics: list[subtask]
    completed_documents: Annotated[list[str],list.__add__]
    steps_list:Annotated[list[plans],list.__add__]
    final_document:list
    styles:list[customstyle]

class writerstate(TypedDict):
    job:subtask
    mainrequest: str

class plannerstate(TypedDict):
    content: str
    style_list: list[customstyle]

a=[]
llm=ChatGroq(model="qwen/qwen3-32b")

def orchestrator(state:State):
    main_llm=llm.with_structured_output(maintask)
    question=state['query']
    system='''You are a professional document writer, from the user's request, convert the topic into
    adequate number of subtopics and each subtopic should have a topic title and a long,structured,detailed
    prompt describing an llm what the topic should contain'''
    template = ChatPromptTemplate.from_messages([
        ('system',system),
        ('human',question)
    ])
    chain= template | main_llm
    result=chain.invoke({'query':question})
    return {'subtopics':result.subtopics}

def topic_writer(state:writerstate):
  content_system_message="""You are a professional content writer that writes according to the prompt that
  is given,make sure to write it in a way such that the content is fulfilling its job while also 
  maintaing to not disturb user's final goal. The prompt and user's final goal will be given below,
  RULES : do not apply any content formatting by asterisks or slash Ns, the tools will handle"""
  prompt=state['job'].description
  job_title=state['job'].job
  print(prompt)
  final_goal=state['mainrequest']
  content_template=ChatPromptTemplate.from_messages([
    ("system",content_system_message),
    ("human","job title:{job_title}, prompt:{prompt}, final_goal:{final_goal}")
  ])
  chain = content_template | llm
  result = chain.invoke({"job_title":{job_title},"prompt":{prompt},"final_goal":{final_goal}})
  return {"completed_documents": [result.content]}

def document_planner(state:plannerstate):
    input_content=state["content"]
    style_list=state["style_list"]
    planner_llm=llm.with_structured_output(plans)
    planner_system_message="""You are a document execution planner.

    Your job is to take arbitrary document content provided by the user and 
    break it into an ordered list of atomic steps.

    Input: 
    - the list of custom styles that the document consists
    - the block of content 

    Each step MUST correspond to exactly ONE MCP tool operation.

    Rules:
    - One step = one tool call
    - Never combine multiple actions in a single step
    - Content must be added before it is formatted
    - Formatting actions (bold, font, size, alignment, etc.) must be separate steps
    - Do NOT assume anything about the content domain
    - Do NOT invent content
    - Do NOT add explanations
    - Do NOT add asterisks to make bold
    - Do Not add use any slash n or slash t to go to new line, if needed use tools that are present to create tables

    Output requirements:
    - Output ONLY valid JSON
    - Follow the exact schema below
    - No markdown, no comments, no extra text
    Schema: follow the schema the structured llm has"""
    document_planner_prompt = ChatPromptTemplate.from_messages([
     ("system",planner_system_message),
     ("human","font types: {style_list} \n\n input content: <<<CONTENT>>> {input_content} <<<END>>>")
    ])
    chain= document_planner_prompt | planner_llm
    result=chain.invoke({"style_list":style_list,"input_content":input_content})
    return {"steps":result.steps}


def assign_document_planner(state:State):
    return [Send("document_planner",{"content":s,"style_list":f"{state["styles"]}"})for s in state["completed_documents"]]

def style_generator(state:State):
    context=f"{[f"{s.job}:{s.description}" for s in state["subtopics"] ]}"
    query=state["query"]
    styllm=llm.with_structured_output(customstyles)
    result=styllm.invoke(
        f"""generate a list of unique and required style types for writing a professional word document for the given content and user query
        CONTENT:{context} \n\n
        USER QUERY :{query}"""
        )
    return {"styles":result.styles}

def assign_sequential_planners(state:State):
    for i in state['completed_documents']:
        a.append(document_planner({'content':i}))
    return {"steps_list":a}

def assign_topic_writers(state:State):
    mid=len(state["subtopics"])//2
    chunk1= [Send("topic_writer",
                 {"job":s,"mainrequest":state["query"]})for s in state["subtopics"][:mid]]
    chunk2= [Send("topic_writer",
                 {"job":s,"mainrequest":state["query"]})for s in state["subtopics"][mid:]]
    return chunk1+chunk2



def model():
    graphbuilder=StateGraph(State)
    graphbuilder.add_node("orchestrator",orchestrator)
    graphbuilder.add_node("topic_writer",topic_writer)
    graphbuilder.add_node("document_planner",document_planner)
    graphbuilder.add_node("style_generator",style_generator)
    graphbuilder.add_node("assign_sequential_planners",assign_sequential_planners)

    graphbuilder.add_edge(START,"orchestrator")
    graphbuilder.add_edge("orchestrator","style_generator")
    graphbuilder.add_conditional_edges("style_generator",assign_topic_writers,['topic_writer'])
    #graphbuilder.add_conditional_edges("topic_writer",assign_document_planner,['document_planner']) >> sending too many api calls at once >.<
    graphbuilder.add_edge("topic_writer","assign_sequential_planners")
    graphbuilder.add_edge("assign_sequential_planners",END)
    

class agent_looper_state(TypedDict):
    instructions:list[plan]=Field(description="list of tasks consisting the content,operation to perform on the content,style that needs to be applied")

async def agent_looper2(state: agent_looper_state):
    client = MultiServerMCPClient(
        {
            "msword": {
                "command": "python",
                "args": ["temptools.py"],
                "transport": "stdio",
            }
        }
    )

    try:
        tools = await client.get_tools()

        model = ChatGroq(
            model="qwen/qwen3-32b",
            reasoning_format="hidden",
            api_key=api_key
        )

        agent = create_agent(model, tools)

        results = []

        for step in state["instructions"]:
            res = await agent.ainvoke({
                "messages": [
                    HumanMessage(
                        content=step.model_dump_json()
                    )
                ]
            })
            results.append(res)

        return results

    finally:
        await client.aclose()

if __name__ == "__main__":
    asyncio.run(agent_looper2)

