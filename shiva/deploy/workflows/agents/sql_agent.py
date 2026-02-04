import asyncio
from llama_index.core.workflow import (
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)
from typing import Optional
from llama_index.llms.azure_openai import AzureOpenAI
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding
from sqlalchemy import create_engine, text 
from sqlalchemy.engine import Result
from dotenv import load_dotenv
load_dotenv()
import os
from .database_confi import llm, get_database_connection , get_table_schema, execute_sql_query,load_user_context
from tools.functions import decodeJwt
class JwtDecode(Event):
    tenant_id: Optional[str]
    user_query: str 
    user_id: Optional[str]
    role: Optional[str]
    

class SQLEvent(Event):
    sql: str
    user_query: str

class SQLQueryFlow(Workflow):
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
    async def generate_sql(self, ev: JwtDecode) -> SQLEvent:
        user_query = ev.user_query
        v2tenant = ev.tenant_id
        user_id = ev.user_id
        role = ev.role
        table_name = "org_hierarchy"
        table_schema = "universal"
        schema = get_table_schema(table_name, table_schema)
        # Retrieve chat history for context
        chat_history = load_user_context(user_id)

        if chat_history:
            # Extract the last question and answer for context
            previous_entry = chat_history[0]  # The most recent entry
            previous_user_query = previous_entry.get('question', 'No previous question available.')
            previous_system_response = previous_entry.get('answer', 'No previous answer available.')
            chat_history_prompt = f"""
            You are given the following table schema: {schema} & table name {table_schema}.{table_name}.
            Based on this schema, create an aggregate SQL query for specific collumns only base on  the following user request: "{user_query}".
            Always begin by decoding the JWT to extract {v2tenant} and use it to filter the data appropriately with v2tenant.
            - The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers.
            Here is the recent conversation history:
            User's previous query: "{previous_user_query}"
            System's response: "{previous_system_response}"
            Based on this history:
            Always begin by decoding the JWT to extract {v2tenant} and use it to filter the data appropriately with v2tenat.
            - Assume the current query is a follow-up to the previous question and response. Generate the SQL query accordingly.
            - Infer any implied context or missing details from the previous interaction if needed.
            - Maintain logical consistency by incorporating relevant details from prior interactions.

            For example:
            - If the previous query was about 'average cycletime' and the current query asks for 'a specific machine,' assume the context refers to the 'cycletime' metric.
            """
        else:
            # No chat history available, create a new query
            chat_history_prompt = f"""
            Always begin by decoding the JWT to extract tenant details {v2tenant} and use them to filter the data accordingly v2tenant.
            Based on this schema, create an aggregate SQL query for  specific columns for the following user request: "{user_query}".
            You are given the following table schema: {schema} & table name {table_schema}.{table_name}.
            The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers. Generate a new SQL query based on the latest user query, as there is no prior conversation history.
        
           """
        prompt = f"""
         f"Don't take more time withhin a few seconds give the response beacouse if it take more time then it will give timeout error."
        You are given the following table schema: {schema} & table name {table_schema}.{table_name}.
        Based on this schema, create an SQL query for the following user request: {user_query}.
        Always begin by decoding the JWT  to extract {v2tenant} details.
        Use the extracted `v2tenant` to filter the data accordingly.

       If the user query specifically asks for production status or report, generate an SQL query with the following predefined columns:
        - sum(total_parts_produced) 
        - sum(actual_production_time) convert this miliseconds to hours
        - avg(oee)
        - sum(downtime) convert this miliseconds to hours.
        - avg(capacity_utilization)
        - sum(total_machine_runtime) convert this miliseconds to hours
        - avg(part_per_hour) covert this into integer.
        - sum(total_part_produced) yesterdays
        Also include no of active machines for the specifies time period for which the production status is for.
        If the user ask about cycletime then provide the avg of the cycletime and covert that value  from milisecods to  minutes.
        If the query is machine-specific, provide results for each available machine.
        
        For all other types of queries, create the SQL query based on the schema without including the predefined production columns.

        Please respond with only the SQL query and nothing else.
        """
        
        prompt = f"chat History : {chat_history_prompt}\n {prompt}"
        sql_query = (await self.llm.acomplete(prompt)).text
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
        print("sql_query",sql_query)
        return SQLEvent(sql=sql_query, user_query=user_query)

    @step
    async def execute_sql(self, ev: SQLEvent) -> StopEvent:
        sql_query = ev.sql
        user_que = ev.user_query
        result = execute_sql_query(sql_query)

        production_template = f"""
            Here is the production recap detailing overall production at the organization level:

            In total, we produced total_parts_produced parts within actual_production_time, utilizing count_of_machines machines. 
            This marks a up or down compared to the previous day's production of total_production parts.

            Our overall OEE (Operational Equipment Efficiency) achieved an average of oee%. 
            Cumulative downtime across machines amounted to downtime, with an average capacity utilization of capacity_utilization% across all available capacity.

            On average, each machine ran for total_machine_runtime, producing an average of part_per_hour parts per hour.

            If you need detailed information regarding any specific machine, feel free to ask. 
            Wishing you a productive day ahead.

            instruction:
            - please add the production recap in the same format as above.
            - Here comapire the total_parts_produced with the previous day production and give the up or down in the production recap.
            - If the production is increased then give the up in the production recap and if it is decreased then give the down in the production recap.
            - If the production is same then give the same in the production recap.
            - aslo mansion the previous day total_parts_produced in the production recap in that placeholder only .
            """
        
        prompt = (
             f"Don't take more time withhin a few seconds give the response beacouse if it take more time then it will give timeout error."
            f"Please summarize the results for the user query: '{user_que}'. "
            f"Here are the results: {result}. "
            "All time data in the table is stored in milliseconds. When handling time values, convert them as follows:\n"
            "- If the value is 1,000 milliseconds or more, convert it into seconds.\n"
            "- If it is 60 seconds or more, convert it into minutes.\n"
            "- If it is 60 minutes or more, convert it into hours."   
            
        )
        language_prompt = f"Respond strictly in the same language as the{user_que}, translate, or interpret the language under any circumstances. Ensure the response matches the language of the query exactly."
        greeting_response =f"Don't forgot to  add different different  emojis in every response to make the conversation more engaging and friendly.Related {user_que}"
        prompt = f"{greeting_response}\n{prompt} \n {language_prompt} "
        summary = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=summary)