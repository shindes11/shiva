
from sqlalchemy import create_engine, text 
import asyncio
from llama_index.core.workflow import (
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)
from .database_confi import llm, get_database_connection , get_table_schema, execute_sql_query,load_user_context
from tools.functions import decodeJwt , getDowntimeCategorizationPareto
from typing import Optional
import json
def get_data_downtime_pareto(query):
    """
    Execute the SQL query and immediately analyze breakdowntime pareto.
    Args:
       query (str): The SQL query to be execute always take breakdown_time and downtime_subtype columns and take same column names.
    Returns:
        dict: The result of the pareto analysis.
    """
    restricted_keywords = ["information_schema", "pg_catalog", "table_schema", "table_name"]
    if any(keyword in query.lower() for keyword in restricted_keywords):
        return []

    try:
        engine = get_database_connection()
        with engine.connect() as connection:
            result = connection.execute(text(query)).mappings().all()
            data = [dict(row) for row in result]
            if not data:
                return "You have not provided any data to analyze. Please provide some data to analyze."
            analysis_result = getDowntimeCategorizationPareto(data)
            return analysis_result
    except Exception as e:
        return {"error": str(e)}



class JwtDecode(Event):
    tenant_id: Optional[str]
    user_query: str 
    user_id: Optional[str]
    role: Optional[str]
class ParetoSQLEvent(Event):
    sql: str
    user_query: str

class ParetoFlow(Workflow):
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
    async def generate_sql(self, ev: JwtDecode) -> ParetoSQLEvent:
        user_query = ev.user_query
        v2tenant = ev.tenant_id
        user_id = ev.user_id
        role = ev.role
        table_name = "ft_downtime_log"
        table_schema = "cnc"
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
        You are given the following table schema: {schema} and table name {table_schema}.{table_name}.
        Always begin by decoding the JWT  to extract {v2tenant} details.
        Use the extracted `v2tenant` to filter the data accordingly.  
        Based on this schema, create a SQL SELECT query that fulfills the following user request: '{user_query}'.
        Guidelines for generating the query:
        1. Include only the columns that are directly related to the user request. Ensure the column names match exactly with those in the schema & these are mandatory columns for any given query downtime_subtype, breakdown_time.
        2. The query should only select relevant columns, without using any aggregation or functions.
        3. If the user request involves a specific timeframe or date range, include a WHERE clause to filter by the 'timestamp' or other relevant time column in the schema.
        4. The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers.
        5. Include the schema name '{table_schema}' when referring to the table, like this: '{table_schema}.{table_name}'.
        Example format:
        SELECT downtime_subtype, breakdown_time, ...
        FROM schema_name.table_name
        WHERE condition (if applicable);
        """
        prompt = f"prompt:{prompt}"
        sql_query = (await self.llm.acomplete(prompt)).text
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
        return ParetoSQLEvent(sql=sql_query, user_query=user_query)

    @step
    async def execute_pareto(self, ev: ParetoSQLEvent) -> StopEvent:
        sql_query = ev.sql
        user_que = ev.user_query
        print("sql_query",sql_query)
    
        result = get_data_downtime_pareto(sql_query)
        prompt = (
            f"Please summarize the results for the user query: '{user_que}'. "
            f"Here are the results: {result}. "
            f"If you don't have any data to analyze then say 'You have not provided any data to analyze. Please provide some data to analyze.'"
            f"Dont give the any syntex and other error in the response."
            "Please provide a concise summary of the downtime pareto insights from the results."
        )
        summary = (await self.llm.acomplete(prompt)).text.strip()
       
        return StopEvent(result=summary)