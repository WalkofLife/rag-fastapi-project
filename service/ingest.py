import json
from typing import List

from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage

from dotenv import load_dotenv
load_dotenv()

from config.config import load_config
config = load_config()

# Parsing
def partition_document(file_path: str):
    """Extract elements from PDF using unstructured"""
    print(f"Partitioning Document {file_path}")
    
    elements = partition_pdf(
        filename = file_path, # Path to your PDF file
        strategy="hi_res", # Mandatory to infer tables fast or hi_res
        infer_table_structure=True, # Keep tables as structured HTML, not jumbled text
        extract_image_block_types=['Image'], # Grab images found in PDF
        extract_image_block_to_payload=True # Store images as base64
        
    )
    print(f"Extracted {len(elements)} elements")
    return elements

# output_path = "./content/"
# file_path = output_path + 'attention.pdf'
# elements = partition_document(file_path)
file_path = config['data']['input_path']
# print(file_path)
# elements = partition_document(file_path)
# print("Parsed Elements of the document\n", set([str(type(el)) for el in elements]))

# Chunking (by title)
def create_chunks_by_title(elements):
    """Create intelligent chunks using title-based strategy"""
    chunks = chunk_by_title(
        elements=elements, # Parsed PDF Elements
        max_characters=3000, # Hard limit of characters per chunk
        new_after_n_chars=2400, # Try to start a new chunk after n characters
        combine_text_under_n_chars= 500 # Merge tiny chunks under n chars with neighbour chunks    
    )
    print(f"Created {len(chunks)} chunks")
    return chunks

## Create Chunks
# chunks = create_chunks_by_title(elements=elements)

# Content Seperation
## Loop through each element of a chunk and update information related to the chunk
def separate_content_types(chunk):
    """Analyze what type of content are in a chunk"""
    content_data = {
        'text' : chunk.text,
        'tables': [],
        'images' : [],
        'types' : ['text']
    }
    
    # Check for tables and images in original elements
    if hasattr(chunk, 'metadata') and hasattr(chunk.metadata, "orig_elements"):
        for element in chunk.metadata.orig_elements:
            element_type = type(element).__name__
            
            # Handle Tables
            if element_type == "Table":
                content_data['types'].append("table")
                table_html = getattr(element.metadata, 'text_as_html', element.text)
                content_data['tables'].append(table_html)
                
            # Handles Images
            elif element_type == "Image":
                if hasattr(element, 'metadata') and hasattr(element.metadata, "image_base64"):
                    content_data['types'].append('image')
                    content_data['images'].append(element.metadata.image_base64)
    content_data['types'] = list(set(content_data['types']))
    return content_data
    
    
# Summarization
def create_ai_enhanced_summary(text: str, tables: List[str], images: List[str]) -> str:
    """Create AI-enhanced summary for mixed content for a single chunk"""
    
    try:
        ## Initalize LLM (needs vision model for images)
        llm = ChatOpenAI(model = 'gpt-4o', temperature = 0)
        
        ## 1. Build the text prompt
        prompt_text = f"""You are creating a searchable description for document content retrieval.
        Content to Analyze:
        === Text Content ===
        {text}
        """
        
        ## 2. Add tables if present
        if tables:
            prompt_text += "\n=== Table Data ===:\n"
            for i, table in enumerate(tables):
                prompt_text +=f"Table {i+1}:\n{table}\n"
        
        ## 3. Image Hint
        if images:
            prompt_text += "\n === Images Provided ==="
            
        ## 4. Instructions
        prompt_text += """
        === TASK ===
        Generate a comprehensive, searchable description including:
        - Key facts & numbers
        - Main topics
        - Questions this can answer
        - Image insights (if any)
        - Related search terms
        """
        
        ## 5. Context for LLM 
        message_content = []
        
        ## Text Block
        message_content.append({
            'type' : 'text',
            'text' : prompt_text
        })
        
        ## Image Block
        for img in images:
            message_content.append({
                'type' : 'image_url',
                'image_url' : {"url": f"data:image/jpeg;base64,{img}"}
            })
        
        ## 6. Call LLM
        response = llm.invoke([
            HumanMessage(content = message_content)
        ])
            
        ##
        return response.content
    except Exception as e:
        print(f"     ❌ AI summary failed: {e}")
        # Fallback to simple summary
        summary = f"{text[:300]}..."
        if tables:
            summary += f" [Contains {len(tables)} table(s)]"
        if images:
            summary += f" [Contains {len(images)} image(s)]"
        return summary        

# Process AI Summaries
def process_summarise_chunks(chunks):
    """Process all chunks with AI summaries"""
    print("Processing chunks with AI summaries")
    langchain_documents = []
    total_chunks = len(chunks)
    
    for i, chunk in enumerate(chunks):
        current_chunk = i+1
        print(f"   Processing chunk {current_chunk}/{total_chunks}")
        
        # Analyze chunk content
        content_data = separate_content_types(chunk)
        
        # Debug Prints
        print(f"     Types found: {content_data['types']}")
        print(f"     Tables: {len(content_data['tables'])}, Images: {len(content_data['images'])}")
        
        # Create AI-enhanced summary if chunk has tables/images
        if content_data['tables'] or content_data['images']:
            print("Creating AI summary for mixed content...")
            try:
                enhanced_content = create_ai_enhanced_summary(
                    content_data['text'],
                    content_data['tables'],
                    content_data['images']
                )
                print("AI Summary Created Successfully")
                print("Enhanced content preview: {enhanced_content[:100]}")
            except Exception as e:
                print(f"AI Summary failed: {e}")
                enhanced_content = content_data['text']
        else:
            print("Using raw text (no tables/images)")
            enhanced_content = content_data['text']
            
        # Create LangChain
        doc = Document(
            page_content = enhanced_content,
            metadata = {
                'original_content' : json.dumps({
                    "raw_text": content_data['text'],
                    'tables_html' : content_data['tables'],
                    'images_base64': content_data['images']
                })
            }
        )
        langchain_documents.append(doc)
    print(f"Processed {len(langchain_documents)} chunks")
    return langchain_documents
                

# processed_chunks = process_summarise_chunks(chunks)
# Vector Store

def create_vector_store(documents, persist_directory = "dbv1/chroma_db"):
    """Create and persist ChromaDB Vector Store"""
    print("Creating embeddings and storing in ChromaDB")
    
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # Create ChromaDB Vector Store
    print("== Creating Vector Store ==")
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={'hnsw:space' : 'cosine'}
    )
    print("Finished Creating Vector Store")
    return vectorstore

# db = create_vector_store(processed_chunks)

def process_document(file_path: str = file_path):
    elements = partition_document(file_path)
    chunks = create_chunks_by_title(elements=elements)
    processed_chunks = process_summarise_chunks(chunks)
    db = create_vector_store(processed_chunks)
    return db