
from sqlalchemy import create_engine, text 
import asyncio
from llama_index.core.workflow import (
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)
from typing import Optional
from.database_confi import llm, get_database_connection , get_table_schema, execute_sql_query,load_user_context
from tools.functions import decodeJwt 
import json
class JwtDecode(Event):
    tenant_id: Optional[str]
    user_query: str 
    user_id: Optional[str]
    role: Optional[str]
class InfoEvent(Event):
    user_query: str

class InfoFlow(Workflow):
    def __init__(self, llm, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.llm = llm
    @step
    async def getTenant(self, ev :StartEvent) -> JwtDecode:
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
            return JwtDecode(user_query=user_ques, tenant_id=tenant_id,user_id=user_id,role=role)
        else:
            # Handle the case where "token:" is not present in the user query
            return JwtDecode(user_query=user_ques, tenant_id=None,user_id=None,role=None)
    @step
    async def general_info(self, ev:JwtDecode) -> StopEvent:
        user_query = ev.user_query
        v2tenant = ev.tenant_id
        user_id = ev.user_id
        chat_history = load_user_context(user_id)
        if chat_history:
            # Extract the last question and answer for context
            previous_entry = chat_history[0]  # The most recent entry
            previous_user_query = previous_entry.get('question', 'No previous question available.')
            previous_system_response = previous_entry.get('answer', 'No previous answer available.')
            chat_history_prompt = f"""
            Here is the recent conversation history:
            User's previous query: "{previous_user_query}"
            System's response: "{previous_system_response}"
            Based on this history:
            Always begin by decoding the JWT to extract {v2tenant} and use it to filter the data appropriately with v2tenat.
            - Assume the current query is a follow-up to the previous question and response. 
            - Infer any implied context or missing details from the previous interaction if needed.
            - Maintain logical consistency by incorporating relevant details from prior interactions.
            You Have chat History context .Using that tcontext Give the Anwser for the following user query : {user_query}
            """
        else:
            # No chat history available, create a new query
            chat_history_prompt = f"""
            Always begin by decoding the JWT to extract tenant details {v2tenant} and use them to filter the data accordingly v2tenant.
            Give the following answer for the user query: "{user_query}".
        
            
           """
        print("-----------------")
        print(f"User Query: {user_query}")
        print("-----------------")

        prompt = f"""
        Respond to the following user query appropriately:
        
        - If the user says "hello" or greets you, respond with "Hi, How can I assist you today?"
        - If the user asks for your name, respond with "My name is Shiva."
        - If the user asks about who created you, respond with "I was created by the team at Parentheses Systems."
        - If the user asks about your purpose or capability, respond with "I am here to assist you with your queries. providing insights and support in optimizing manufacturing processes, tracking machine status, analyzing production metrics, and identifying maintenance needs. I can also alert you to any anomalies or potential downtimes to help ensure smooth and efficient operations."
        
        
        User query: {user_query}
        """
        language_prompt = f"Respond strictly in the same language as the{user_query}, translate, or interpret the language under any circumstances. Ensure the response matches the language of the query exactly."
        greeting_response =f"Always add smily emojis to make the conversation more engaging and friendly. {user_query}"
        prompt = f"chat History :{chat_history_prompt}\n {prompt} \n {greeting_response}\n {language_prompt}"
        response = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=response)