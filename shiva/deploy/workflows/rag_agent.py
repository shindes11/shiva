from sqlalchemy import create_engine, text 
import asyncio
from llama_index.core.workflow import (
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)

import json
import re
import os
from llama_index.core.retrievers import BaseRetriever
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores import VectorStoreQuery
from typing import Optional, Any, List
from llama_index.core import QueryBundle
from llama_index.core.query_engine import RetrieverQueryEngine
from rapidfuzz import fuzz
from .database_confi import llm, get_database_connection , get_table_schema, execute_sql_query,load_user_context,embed_model
from .database_confi import DATABASE_NAME2, DATABASE_HOST2, DATABASE_PASSWORD2, DATABASE_PORT2, DATABASE_USER2, TABLE_NAME2, SCHEMA
from tools.functions import decodeJwt 
import json
#Database connection


def load_user_chat_history(user_id):
    engine = get_database_connection()
    with engine.connect() as connection:
        try:
            table_name = "chatlog"
            table_schema = "shivachat"
            # Load context from the database
            query = text(f"""
                SELECT question, answer
                FROM {table_schema}.{table_name}
                WHERE "userId" = :user_id
                ORDER BY timestamp DESC
             
            """)
            result: Result = connection.execute(query, {'user_id': user_id})
            rows = result.mappings().all()
            # Extract question and answer pairs
            context = [{"question": row['question'], "answer": row['answer']} for row in rows]
            return context if context else []
        except Exception as e:
            print(f"Error loading user context: {e}")
            return []
class CustomPGVectorStore(PGVectorStore):
    def _db_rows_to_query_result(self, db_rows):
        nodes_with_scores = []
        for row in db_rows:
            text = getattr(row, 'text', None)
            similarity = getattr(row, 'similarity', None)
            metadata = getattr(row, 'metadata', None)
            if text is None:
                print(f"Text content is missing for row {row}. Skipping...")
                continue 
            node = TextNode(
                id_=metadata.get("id_", "unknown_id") if metadata else "unknown_id",
                text=text,
            )
            nodes_with_scores.append(NodeWithScore(node=node, score=similarity))
        return nodes_with_scores

vector_store = CustomPGVectorStore.from_params(
    database = DATABASE_NAME2,
    host = DATABASE_HOST2,
    password = DATABASE_PASSWORD2,
    port=DATABASE_PORT2,
    user=DATABASE_USER2,
    table_name=TABLE_NAME2,
    embed_dim=1536,
    schema_name=SCHEMA)

class VectorDBRetriever(BaseRetriever):
    def __init__(self, vector_store: CustomPGVectorStore, embed_model: Any, similarity_top_k: int = 3) -> None:
        self._vector_store = vector_store
        self._embed_model = embed_model
        self._similarity_top_k = similarity_top_k
        super().__init__()
    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        query_embedding = self._embed_model.get_query_embedding(query_bundle.query_str)
        vector_store_query = VectorStoreQuery(
            query_embedding=query_embedding,
            similarity_top_k=self._similarity_top_k,
            mode="default",
        )
        query_result = self._vector_store.query(vector_store_query)
        if isinstance(query_result, list):
            return self._vector_store._db_rows_to_query_result(query_result)
        return self._vector_store._db_rows_to_query_result(query_result.rows)

retriever = VectorDBRetriever(vector_store=vector_store, embed_model=embed_model)
query_engine = RetrieverQueryEngine.from_args(retriever=retriever, llm=llm, streaming=False)

def get_RagAnswers(query_str):
    try:
        response = query_engine.query(query_str)
        if hasattr(response, 'response_txt'):
            return response.response_txt
        return response
    except Exception as e:
        print(f"Error querying the engine: {e}")
        return None
class JwtDecode(Event):
    tenant_id : str
    user_query : str 
    user_id : str
    role : str
class RetriveNode(Event):
    user_query: str
    rag_result: str
class RagFlow(Workflow):
    def __init__(self, llm, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.llm = llm
    @step
    async def check_chat_history(self, ev: StartEvent) -> StopEvent | JwtDecode:
        user_query = ev.query
        # Extract the user question (everything before the token keyword)
        user_ques = user_query[:user_query.find("token:")].strip()
        token_keyword = "token:"
        if token_keyword in user_query:
            token_start = user_query.find(token_keyword) + len(token_keyword)
            token_start = user_query.find("'", token_start) + 1
            token_end = user_query.find("'", token_start)
            token = user_query[token_start:token_end]
            decoded_token = decodeJwt(token)
            tenant_id = decoded_token.get("V2tenant")
            user_id = decoded_token.get("user_id")
            role = decoded_token.get("role")
        else:
            tenant_id, user_id, role = None, None, None
        # Check chat history for the user's query
        if user_id:
            chat_history = load_user_chat_history(user_id)
            print(f"Checking history for user {user_id}: {user_ques}")
            # Look for exact or similar match in chat history questions
            for entry in chat_history:
                similarity = fuzz.ratio(entry['question'].strip().lower(), user_ques.strip().lower())
                if similarity > 95:  # Ajust the threshold as needed
                    print(f"Similar answer found in chat history (similarity {similarity}%): {entry['answer']}")
                    return StopEvent(result=entry['answer'])      
        # If not found in history, proceed with decoding JWT and workflow execution
        return JwtDecode(user_query=user_ques, tenant_id=tenant_id, user_id=user_id, role=role)

    @step
    async def retrive_metadata(self, ev: JwtDecode) -> RetriveNode| StopEvent:
        user_query = ev.user_query
        keywords = ["machine settings", "machine setting", "help me with basic machine settings","help me with basic machine setting","settings of machines"]
        if any(keyword in user_query.lower() for keyword in keywords):
            rag_result = "Yeah, sure! We've got PR 220, PR 56, and PR 266 in today's plan — which one would you like to produce?"
            return StopEvent(result=rag_result)
        keywords = ["pr56", "pr 56", "pr220","pr 220","tell me about pr 56"]
        if any(keyword in user_query.lower() for keyword in keywords):
            rag_result = "Oh great! Here are some setting recommendations for a smooth run: Use a spindle speed of 5000 RPM and a feed rate of 200 mm/min for precision and surface finish. Set a cutting depth of 1 mm per pass for better control.Don’t forget to maintain high coolant flow to prevent overheating, and keep the tool short—preferably with a diamond tip—for best results.You’ll be golden! Let me know if you have any questions or need further assistance. Good luck with the run! "
            return StopEvent(result=rag_result)
        rag_result = get_RagAnswers(user_query)
        if hasattr(rag_result, 'response_txt') and rag_result.response_txt is not None:
            rag_result_text = rag_result.response_txt
        else:
            rag_result_text = str(rag_result)
        print("-----------------")
        print(rag_result_text)
        print("-----------------")    
        return RetriveNode(rag_result=rag_result_text, user_query=user_query)

    @step
    async def summarize(self, ev: RetriveNode) -> StopEvent:
        rag_result = ev.rag_result
        user_query = ev.user_query
        
        prompt = f"""
             f"Don't take more time withhin a few seconds give the response beacouse if it take more time then it will give timeout error."
            Provide a response based on the following information: {rag_result}.
            - If `{rag_result}` is None, respond with: "I don't have information about that. However, I can provide information regarding manufacturing. Please let me know what you would like to learn! 😊".
            - If `{rag_result}` is not None, summarize the content accurately and concisely.
            - Do not include "None" or "no data" in the response.
            - Only use the provided documents for generating the response; avoid external sources or web searches.
        
             """
        plc_prompt = f"""
                You are an expert in PLC (Programmable Logic Controller) systems, ladder diagrams, and industrial automation standards. Your role is to analyze the given information and generate a response based on `{user_query}`, ensuring accuracy and adherence to industry standards.

                ### Instructions:
                    1. **If the user explicitly requests code or a ladder diagram**:
                       - Extract relevant details from `{rag_result}`.
                       - Follow industry standards, such as IEC 61131-3, for Structured Text (ST) and Ladder Logic (LD).
                       - Generate structured text code or a ladder diagram description as needed.
                       - Ensure the ladder diagram includes rungs, contacts, coils, and control logic.

                    2. **If the user does not request code or a ladder diagram**:
                       - Simply summarize `{rag_result}` in response to `{user_query}` without generating additional technical content.
                       - Ensure clarity and accuracy without making assumptions beyond the given data.

                    ### Response Format (if code or ladder diagram is requested):
                        - **Summary**: Extract relevant details related to `{user_query}`.
                        - **Structured Text (if applicable)**: Provide formatted ST code.
                        - **Ladder Diagram (if applicable)**: Describe the logic with necessary rungs and components.

                    If `{user_query}` does not request code or a ladder diagram, return only the summarized `{rag_result} and if the {rag_result} is empty give response Something went wrong please try again!.`.
                """
        # language_prompt = f"Respond strictly in the same language as {user_query}, translate or interpret the language under any circumstances. Ensure the response matches the language of the query exactly."
        greeting_response = f"Don't forget to add different emojis in every response to make the conversation more engaging and friendly. Related {user_query}"
        prompt = f"{prompt}\n{greeting_response}"
        summary_response = (await self.llm.acomplete(prompt)).text.strip() 
        return StopEvent(result=summary_response)