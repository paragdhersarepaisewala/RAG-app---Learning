import json
import os
from langchain.agents import tool, AgentExecutor, create_tool_calling_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from config import settings
from data_loader import load_document
from history_manager import session_manager

def index_document_to_json(file_path: str, doc_id: str):
    """
    Reads the document, iterates page by page (or chunk by chunk), 
    uses the LLM to summarize each page, and saves the full structure 
    (content + summary + metadata) to a JSON file for massive-context querying.
    """
    docs = load_document(file_path)
    llm = ChatGoogleGenerativeAI(model=settings.GEMINI_MODEL)
    
    prompt = ChatPromptTemplate.from_template(
        "Summarize the following document page concisely. Extract key entities, main points, and structure. Keep it brief.\n\nContent:\n{content}"
    )
    
    indexed_data = []
    # Process each page/document chunk sequentially
    # In a production app, you might want to use asyncio to process these in parallel to save time.
    for i, doc in enumerate(docs):
        page_content = doc.page_content
        page_num = doc.metadata.get('page', i + 1)
        source = doc.metadata.get('source', 'unknown')
        
        # Ask LLM for a summary of this specific page
        summary_response = llm.invoke(prompt.format(content=page_content))
        summary = summary_response.content if hasattr(summary_response, 'content') else str(summary_response)
        
        indexed_data.append({
            "page_id": page_num,
            "source": source,
            "summary": summary,
            "content": page_content
        })
        
    os.makedirs(settings.JSON_STORAGE_DIR, exist_ok=True)
    output_path = os.path.join(settings.JSON_STORAGE_DIR, f"{doc_id}.json")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(indexed_data, f, indent=4)
        
    return output_path

def query_vectorless(doc_id: str, query: str, session_id: str):
    """
    Agentic approach: LLM receives only summaries initially to save tokens.
    If it needs full text, it calls a tool to fetch the requested page + 2 surrounding pages.
    """
    output_path = os.path.join(settings.JSON_STORAGE_DIR, f"{doc_id}.json")
    if not os.path.exists(output_path):
        raise ValueError(f"Document {doc_id} not indexed. Please upload it first.")
        
    with open(output_path, 'r', encoding='utf-8') as f:
        document_data = json.load(f)
        
    # Provide only the summaries to the initial prompt to save token costs
    summaries_only = [
        {"page_id": page["page_id"], "summary": page["summary"]}
        for page in document_data
    ]
    context_str = json.dumps(summaries_only, indent=2)
    
    @tool
    def get_detailed_pages(page_id: int) -> str:
        """
        Fetches the full text content of the requested page along with 2 pages before and after it for context.
        Use this tool when the summary is not enough to answer the user's specific question.
        """
        # Find the index of the requested page_id
        target_idx = -1
        for i, page in enumerate(document_data):
            if page["page_id"] == page_id:
                target_idx = i
                break
                
        if target_idx == -1:
            return f"Error: page_id {page_id} not found in the document."
            
        start_idx = max(0, target_idx - 2)
        end_idx = min(len(document_data) - 1, target_idx + 2)
        
        result = []
        for i in range(start_idx, end_idx + 1):
            page = document_data[i]
            result.append(f"--- Page {page['page_id']} ---\n{page['content']}")
            
        return "\n\n".join(result)

    llm = ChatGoogleGenerativeAI(model=settings.GEMINI_MODEL, temperature=0)
    tools = [get_detailed_pages]
    
    system_prompt = '''You are an advanced AI analyzing a document. 
    You have been provided with the SUMMARIES of all pages in the document.
    If the summaries contain enough information to answer the user's query, answer it directly.
    If you need more specific details, exact quotes, or deeper context to answer the question, 
    use the `get_detailed_pages` tool to load the full text of the relevant page(s).
    Whenever you make a claim, reference the specific page_id.
    
    Document Summaries:
    {context}
    '''
    
    prompt = ChatPromptTemplate.from_messages([
        ('system', system_prompt),
        MessagesPlaceholder('chat_history'),
        ('user', '{query}'),
        MessagesPlaceholder('agent_scratchpad')
    ])
    
    agent = create_tool_calling_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    
    history = session_manager.get_history(session_id)
    
    response = agent_executor.invoke({
        "context": context_str,
        "chat_history": history,
        "query": query
    })
    
    response_text = response["output"]
    
    # Update history for continuity
    session_manager.add_interaction(session_id, query, response_text)
    
    return response_text
