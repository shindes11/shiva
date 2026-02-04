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
from tools.functions import decodeJwt 
from tools.seasonality import analyze_seasonality
from typing import Optional
import json
import re

def get_data_analyze_seasonality(query, parameter, freq):
    """
    Execute the SQL query and immediately analyze the seasonality of the results.
    Args:
        query (str): The SQL query to execute.
        parameter (str): The parameter in the result to analyze.
        freq (str): The frequency of the time series data ('H' for hourly, 'D' for daily, etc.).
    Returns:
        dict: The result of the seasonality analysis.
    """
    restricted_keywords = ["information_schema", "pg_catalog", "table_schema", "table_name"]
    if any(keyword in query.lower() for keyword in restricted_keywords):
        return []

    try:
        engine = get_database_connection()
        with engine.connect() as connection:
            result = connection.execute(text(query)).mappings().all()
            data = [dict(row) for row in result]
            analysis_result = analyze_seasonality(data, parameter, freq)
            return analysis_result
            
    except Exception as e:
        return {"error": str(e)}

class JwtDecode(Event):
    tenant_id: Optional[str]
    user_query: str 
    user_id: Optional[str]
    role: Optional[str]
class Seasonality(Event):
    sql: str
    user_query: str
    schema: dict

class SeasonalityExtractor(Event):
    sql: str
    user_query: str
    parameter: str
    freq: str
    

class SeasonalityFlow(Workflow):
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
    async def generate_sql(self, ev:JwtDecode) -> Seasonality:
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
        You are given the following table schema: {schema} and table name {table_schema}.{table_name}.
        Always begin by decoding the JWT  to extract {v2tenant} details.
        Use the extracted `v2tenant` to filter the data accordingly.  
        Based on this schema, create a SQL SELECT query that fulfills the following user request: '{user_query}'.
        Guidelines for generating the query:
        1. Include only the columns that are directly related to the user request and timestamp column is must for any query. Ensure the column names match exactly with those in the schema.
        2. The query should only select relevant columns that user ask for {user_query}, without using any aggregation or correlation functions production means total_part_produced.
        3. If the user request involves a specific timeframe or date range, include a WHERE clause to filter by the 'timestamp'.
        4. The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers.
        5. Include the schema name '{table_schema}' when referring to the table, like this: '{table_schema}.{table_name}'.
        6 .take continous data dont take null values .
        7 .select only two columns one is timestamp column is in epoch miliseconds and onther is that user want to find treads,seasonality,pattern around that .production means take total_parts_produced column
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
        return Seasonality(sql=sql_query, user_query=user_query, schema = schema)

    @step
    async def extract_columns_parameter(self, ev: Seasonality) -> SeasonalityExtractor:
        sql_query = ev.sql
        user_query = ev.user_query
        schema = ev.schema

        prompt = f"""
        You are given:
        - SQL Query: '{sql_query}'
        - User Query: '{user_query}'
        - Table Schema: {schema}

        Instructions:
        1. Extract the column name explicitly used in the SQL SELECT statement and store them as 'parameter' it will be a single column only other than date,timestamp.
        2. Identify a frequency ('freq') that is a measurable from the user query (e.g., 'H' for hourly, 'D' for daily).
        3. Return the result in the following JSON format (without any additional text or explanations):
        4. If user ask about yearly or weekly then return the frequecy as 'D' .
        5 . If user ask today or yesterdays or any specific date then return the frequecy as 'H' .
        6 . If user ask not specified the freq then return the freq as 'D' .
       
        {{
            "parameter": "col1",
            "freq": "param_name,
            
        }}
        """

        response = (await self.llm.acomplete(prompt)).text.strip()
        response = re.sub(r"```(?:json)?", "", response).strip()

        response_data = json.loads(response)
        parameter = response_data.get("parameter", "")
        freq = response_data.get("freq", "")
       # analysis_type = response_data.get("analysis_type","")
        return SeasonalityExtractor(sql=sql_query, parameter=parameter, freq=freq, user_query=user_query)

    @step
    async def get_seasonality(self, ev: SeasonalityExtractor) -> StopEvent:
        sql_query = ev.sql
        parameter = ev.parameter
        freq = ev.freq
        user_query = ev.user_query
        print("sql_query",sql_query)
        print("freq",freq)
        print("parameter",parameter)

        # --- Step 1: Try first execution ---
        seasonality_result = get_data_analyze_seasonality(sql_query, parameter, freq)

        # --- Step 2: If result contains error, fix SQL ---
        if isinstance(seasonality_result, dict) and "error" in seasonality_result:
            error_message = seasonality_result["error"]
            fix_sql_prompt = f"""
            You are an expert SQL assistant. 
            The following SQL query failed:

            SQL Query:
            {sql_query}

            Error Message:
            {error_message}

            Context:
            - User Query: "{user_query}"
            - Parameters: {parameter}
            - Frequency: {freq}

            Task:
            1. Correct the SQL query so that it runs successfully.
            2. Pay special attention to time-related columns. 
            If 'timestamp' exists instead of 'date', use 'timestamp'.
            3. Ensure it retrieves meaningful data for analyzing seasonality.
            4. Return ONLY the corrected SQL query (no explanation, no formatting).
            5 .select only two columns one is timestamp column is in epoch miliseconds and onther is that user want to find treads,seasonality,pattern around that 
            
            """
            fixed_sql = (await self.llm.acomplete(fix_sql_prompt)).text.strip()
            fixed_sql = fixed_sql.replace("```sql", "").replace("```", "").strip()
            # Retry execution with fixed SQL
            seasonality_result = get_data_analyze_seasonality(fixed_sql, parameter, freq)
        # Now generate user-friendly explanation
        explanation_prompt = f"""
        You are given:
        - User Query: '{user_query}'
        - Seasonality Results: {seasonality_result}

        Your task is to explain these results in simple terms, making it easy for someone without technical knowledge to understand.
        Guidelines:
        1. Use everyday language, like "linked", "related", or "connected", instead of technical terms like "correlation coefficient".
        2. Avoid using technical terms like the statistical methods used for analysis.
        3. Do NOT include phrases like "Let's break it down".
        4. Keep the explanation clear, friendly, and concise.
        5. Add different emojis throughout to make the explanation engaging.
        """

        greeting_response = f"Related to your query '{user_query}' 🌟✨👉"
        final_prompt = f"{greeting_response}\n{explanation_prompt}"

        summary_response = (await self.llm.acomplete(final_prompt)).text.strip()
        return StopEvent(result=summary_response)