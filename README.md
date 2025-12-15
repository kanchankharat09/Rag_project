RAG-Based Emotion-Sensitive Chatbot
Project Overview

This project is a Retrieval-Augmented Generation (RAG) based chatbot that understands user emotions and generates empathetic, 
context-aware responses. It uses semantic search to retrieve relevant context and a Groq-powered LLM to produce emotionally sensitive replies.





Features

Emotion-sensitive responses:Detects the tone and emotion in user input.
RAG pipeline:Combines semantic retrieval with LLM generation.
Vector search:Uses FAISS with Sentence Transformer embeddings for fast context retrieval.
Prompt engineering:Ensures responses are warm, empathetic, and human-like.
LangChain integration:Implements Runnable Parallel, Prompt Templates, and Output Parsers to structure the pipeline.





Tech Stack

Python
LangChain
Hugging Face Sentence Transformers
FAISS Vector Database
Groq LLM
Prompt Engineering




Project Architecture

Load dataset → Convert to documents → Split text using Recursive Text Splitter
Generate semantic embeddings using Sentence Transformers
Store embeddings in FAISS vector database
Retrieve relevant context using similarity search
Process context through LangChain chain:
Runnable Parallel → Prompt Template → LLM → Output Parser
Generate empathetic, context-aware response



1.install all requirements
pip install -r requirements.txt

2.Run the database script once to prepare your FAISS vector database:
python DataBase.py

3.run the chatbot
python ragbt.py

4.Example Interaction
user:i am felling happy today

chatbot:That's wonderful to hear that you're feeling happy today! It's great that you're acknowledging and embracing this positive emotion. 
Remember, happiness is a natural flow that can arise from joyful experiences, playful activities, and fully feeling and expressing your emotions.
Allow yourself to fully immerse in this feeling and see where it takes you. What are some things that are bringing you joy today?




