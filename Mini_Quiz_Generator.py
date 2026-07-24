# Display installation header with visual separator
print("="*70)
print(" INSTALLING PACKAGES")
print("="*70)
print("This will take 2-3 minutes. Please wait...")
print("(Dependency warnings are normal in Colab and can be ignored)\n")

# Install all required packages quietly with filtered output
# Packages installed:
# - langchain: Core LangChain framework
# - langchain-community: Community integrations for LangChain
# - langchain-google-genai: Google Gemini integration
# - sentence-transformers: For text embeddings
# - chromadb: Vector database for document storage
# - google-generativeai: Native Google Gemini SDK
# - google-search-results: For web search capabilities (optional)
# - pandas: Data manipulation and analysis
#
# The grep command filters out common dependency warnings to keep output clean
!pip install -q langchain langchain-community langchain-google-genai sentence-transformers chromadb google-generativeai google-search-results pandas 2>&1 | grep -v "dependency conflicts\|incompatible\|ERROR: pip's dependency" || true

# Display completion message
print("\n Installation complete!")
print("="*70)

# Importing Libraries
# LangChain - Google Gemini Integration
from langchain_google_genai import ChatGoogleGenerativeAI

# LangChain - Core Components
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SequentialChain

# Utility Libraries
import os
from google.colab import userdata

# API Key Congig.

os.environ["GOOGLE_API_KEY"] = userdata.get("GEMINI_API_KEY")

print("✓ API Key configured successfully")
print("   (Key is stored securely and not displayed)")

# Initialize Gemini LLM with optimized parameters

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.7,
    convert_system_message_to_human=True
)

print("✓ Gemini LLM initialized successfully")
print(f"   Model: gemini-2.0-flash")
print(f"   Temperature: 0.7 (balanced creativity)")

# Chain 1: Generater a question
# Define the prompt template for question generation
# This template takes a topic and generates an appropriate beginner question
question_prompt = PromptTemplate(
    input_variables=["topic"],
    template="Generate a beginner-level question related to the topic: {topic}"
)

# Chain 2: Answer the question
# Define the prompt template for answer generation
# This template takes the generated question and produces an answer with explanation

answer_prompt = PromptTemplate(
    input_variables=["question"],
    template="Provide a clear answer with a short explanation for the question: {question}"
)

print("✓ Chain 2 (Answer Generation) prompt template created")
print("   Purpose: Generate clear answers with explanations")

# Create individual chains
# Chain 1: Question Generation Chain
# Takes 'topic' as input, outputs 'question'

question_chain = LLMChain(llm=llm, prompt=question_prompt, output_key="question")
answer_chain = LLMChain(llm=llm, prompt=answer_prompt, output_key="answer")

print("✓ Individual chains created successfully")
print("   Chain 1: topic → question")
print("   Chain 2: question → answer")

# Compose sequential chain

# Create the sequential chain that orchestrates the entire workflow


chain = SequentialChain(
    chains=[question_chain, answer_chain],
    input_variables=["topic"],
    output_variables=["question", "answer"],
    verbose=True
)

print("✓ Sequential chain created successfully")
print("   Pipeline: topic → [Chain 1] → question → [Chain 2] → answer")
print("   Verbose mode: ENABLED (will show execution details)")

# Run quiz generator

# Get user input for the quiz topic

topic = input("Enter a topic: ")

# Execute the sequential chain
# The chain will:
# 1. Generate a question from the topic (Chain 1)
# 2. Generate an answer for that question (Chain 2)
# 3. Return both outputs in a dictionary

response = chain.invoke({"topic": topic})
