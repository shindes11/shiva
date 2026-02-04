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
from tools.functions import decodeJwt 
from tools.stats_summary import stats_summary_tool
import json
import re
def get_data_stats_summary(query, param):
    """
    Execute the SQL query and  find the correlation .

    Args:
        query (str): The SQL query to execute.
        columns (list of str): List of columns to consider for correlation.
        param (str): The parameter (column name) for which correlations are calculated.
    Returns:
        dict: A dictionary where keys are column names and values are 
        
    """
    restricted_keywords = ["information_schema", "pg_catalog", "table_schema", "table_name"]
    if any(keyword in query.lower() for keyword in restricted_keywords):
        return []

    try:
        engine = get_database_connection()
        with engine.connect() as connection:
            result = connection.execute(text(query)).mappings().all()
            data = [dict(row) for row in result]
            analysis_result = stats_summary_tool(data, param)
            return analysis_result 
    except Exception as e:
        return {"error": str(e)}
class JwtDecode(Event):
    tenant_id: Optional[str]
    user_query: str 
    user_id: Optional[str]
    role: Optional[str]

class statsSummaryEvent(Event):
    sql: str
    user_query: str
    schema : dict

class ColumnExtractor(Event):
    sql: str
    user_query: str
    columns: list
    param: str

class StatsSummaryFlow(Workflow):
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
    async def generate_sql(self, ev: JwtDecode) -> statsSummaryEvent:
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
        Always begin by decoding the JWT  to extract {v2tenant} details.
        Use the extracted `v2tenant` to filter the data accordingly.        
        Based on this schema, create a SQL SELECT query that fulfills the following user request: '{user_query}'.
        Guidelines for generating the query:
        1. Include only the columns that are directly related to the user request and timestamp column is must for any query. Ensure the column names match exactly with those in the schema.
        2. The query should only select relevant columns, without using any aggregation or correlation functions.
        3. Include the schema name '{table_schema}' when referring to the table, like this: '{table_schema}.{table_name}'.
        4. Always include the 'timestamp' column . take machineid column every time.
        5. If user ask about production then take total_parts_produced column only and timestamp 
        Example format:
        SELECT column1, column2, ...
        FROM schema_name.table_name
        WHERE condition (if applicable);
        """
        prompt = f"chat History :{chat_history_prompt}\n {prompt}"
        sql_query = (await self.llm.acomplete(prompt)).text.strip()
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
        print("-----------------")
        print(sql_query)
        print("-----------------")
        return statsSummaryEvent(sql=sql_query, user_query=user_query, table_schema=schema)

    @step
    async def extract_columns_params(self, ev: statsSummaryEvent) -> ColumnExtractor:
        sql_query = ev.sql
        user_query = ev.user_query
        schema = ev.schema

        prompt = f"""
        You are given:
        - SQL Query: '{sql_query}'
        - User Query: '{user_query}'
        - Table Schema: {schema}

        Instructions:
        1. Extract the column names explicitly used in the SQL SELECT statement and list them as 'columns'.
        2. Identify a primary parameter ('param') that is a measurable column from the user query and is present in the SQL query's selected columns.
        3. Ensure that the 'param' is not part of the 'columns' list but must be present in the selected columns of the SQL query.
        4. Return the result in the following JSON format (without any additional text or explanations):
        {{
            "columns": ["col1", "col2"],
            "param": "param_name"
        }}
        """

        response = (await self.llm.acomplete(prompt)).text.strip()
        response = re.sub(r"```(?:json)?", "", response).strip()

        try:
            response_data = json.loads(response)
            columns = response_data.get("columns", [])
            param = response_data.get("param", "")
            sql_columns = re.findall(r"SELECT (.+?) FROM", sql_query, re.IGNORECASE)
            if sql_columns:
                sql_columns = [col.strip() for col in sql_columns[0].split(',')]

            if param in columns:
                columns.remove(param)

            if not columns or not param:
                raise ValueError("Invalid response format or missing values.")

        except json.JSONDecodeError:
            raise ValueError(f"Failed to parse response: {response}")
        return ColumnExtractor(sql=sql_query, columns=columns, param=param, user_query=user_query)

    @step
    async def get_correlation(self, ev: ColumnExtractor) -> StopEvent:
        sql_query = ev.sql
        columns = ev.columns
        param = ev.param
        user_query = ev.user_query
        results = get_data_stats_summary(sql_query, param)
        
        prompt = f"""
        You are given:
        - User Query: '{user_query}'
        -  Results: {results}

        Your task is to explain these results in simple terms, making it easy for someone without technical knowledge to understand.
        Guidelines:
            "All time data in the table is stored in milliseconds. When handling time values, convert them as follows:\n"
            "- If the value is 1,000 milliseconds or more, convert it into seconds.\n"
            "- If it is 60 seconds or more, convert it into minutes.\n"
            "- If it is 60 minutes or more, convert it into hours."
        Provide a clear, friendly, and concise summary in plain English.
        """
        greeting_response =f"Don't forgot to  add different different  emojis in every response to make the conversation more engaging and friendly.Related {user_query}"
        prompt = f"{greeting_response}\n{prompt}"
        summary_response = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=summary_response)
