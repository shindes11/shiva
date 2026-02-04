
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
from .database_confi import llm, get_database_connection , get_table_schema, execute_sql_query,load_user_context
from tools.functions import decodeJwt , analyzeGraph
import json

def get_data_analyze_graph(query):
    """
    Execute the SQL query and immediately analyze the seasonality of the results.
    Args:
        query (str): The SQL query to execute.
    Returns:
        dict: The result of the Graph analysis.
    """
    restricted_keywords = ["information_schema", "pg_catalog", "table_schema", "table_name"]
    if any(keyword in query.lower() for keyword in restricted_keywords):
        return []

    try:
        engine = get_database_connection()
        with engine.connect() as connection:
            result = connection.execute(text(query)).mappings().all()
            data = [dict(row) for row in result]
            
            analysis_result = analyzeGraph(data)
            return analysis_result
            
    except Exception as e:
        return {"error": str(e)}

class JwtDecode(Event):
    tenant_id: Optional[str]
    user_query: str 
    user_id: Optional[str]
    role: Optional[str]
class Graph(Event):
    sql: str
    user_query: str
    schema: dict


class GraphFlow(Workflow):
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
        
    @step()
    async def generate_sql(self, ev:JwtDecode) -> Graph:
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
            You are given the following table schema: {schema} and table name {table_schema}.{table_name}.
            Always begin by decoding the JWT to extract {v2tenant} details.
            Use the extracted `v2tenant` to filter the data accordingly.  

            Based on this schema, create a SQL SELECT query that fulfills the following user request: '{user_query}'.

            Guidelines for generating the query:
            1. Include only the columns that are directly related to the user request and ensure the column names match exactly with those in the schema. Always include the `timestamp` column in epoch milliseconds for any query.
            2. The query should only select relevant columns that the user asks for in {user_query}, without using any aggregation or correlation functions unless explicitly required.
            3. If the user request involves a specific timeframe or date range, include a WHERE clause to filter by the `timestamp` column.
            4. The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers.
            5. Include the schema name '{table_schema}' when referring to the table, like this: '{table_schema}.{table_name}'.
            6. Exclude rows with NULL values in the relevant columns.
            7. Select only two columns: one is the `timestamp` column (in epoch milliseconds), and the other is the column the user wants to analyze trends, seasonality, or patterns around. For example, if the user mentions "production," use the `total_parts_produced` column.
            8. If the user query includes terms like "daily," aggregate the data on an hourly basis. If it includes "weekly" or "monthly," aggregate the data on a daily basis. For "yearly," aggregate the data on a monthly basis.
            9. If the user query specifies "day," retrieve only today's data. For "week," retrieve data for the last 7 days. For "month," retrieve data for the last 1 month. Ensure the `timestamp` is filtered accordingly.
        
            Example format:
            SELECT column1
            FROM schema_name.table_name
            WHERE condition (if applicable);
            """
        prompt = f"chat History :{chat_history_prompt}\n {prompt}"
        sql_query = (await self.llm.acomplete(prompt)).text.strip()
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
        print("-----------------")
        print(sql_query)
        print("-----------------")
        return Graph(sql=sql_query, user_query=user_query, schema = schema)

    @step
    async def extract_columns_parameter(self, ev: Graph) -> StopEvent:
        sql_query = ev.sql
        user_query = ev.user_query
        schema = ev.schema
        Graph_result = get_data_analyze_graph(sql_query)     
        print("-----------------")
        print(Graph_result)
        print("-----------------")
        prompt = f"""
        You are given:
        - User Query: '{user_query}'
        - Graph Results: {Graph_result}

        Your task is to explain these results in simple terms, making it easy for someone without technical knowledge to understand.
        Guidelines:
        1. Use everyday language, like "linked", "related", or "connected", instead of technical terms like "correlation coefficient".
        2. Avoid using technical terms like the statistical methods used for analysis.
        3. dont include this type of info in the summary (Sure! Let's break down the results in simple terms:).
        Provide a clear, friendly, and concise summary in plain English.
        """
        greeting_response =f"Don't forgot to  add different different  emojis in every response to make the conversation more engaging and friendly.Related {user_query}"
        prompt = f"{greeting_response}\n{prompt}"
        summary_response = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=summary_response)
 
