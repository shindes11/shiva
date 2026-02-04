import asyncio
from llama_index.core.workflow import (
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
)
from llama_index.llms.azure_openai import AzureOpenAI
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding
from sqlalchemy import create_engine, text 
from sqlalchemy.engine import Result

#seasonality
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller
from scipy.stats import shapiro
from scipy.signal import find_peaks
from datetime import datetime as dt

#rag
from llama_index.core.retrievers import BaseRetriever
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.vector_stores import VectorStoreQuery
from typing import Optional, Any, List
from llama_index.core import QueryBundle
from llama_index.core.query_engine import RetrieverQueryEngine

import json
import re
import pandas as pd
import numpy as np

#import  functions 
from functions   import  correlation ,analyze_seasonality,getDowntimeCategorizationPareto,decodeJwt,colorClassification,detectAnomalies
from prompt import WORKFLOW_PROMPT_TEMPLATE2
# load env variables
from dotenv import load_dotenv
load_dotenv()
import os 

#Database connection
DATABASE_NAME2 = os.getenv("DATABASE_NAME2")
DATABASE_USER2 = os.getenv("DATABASE_USER2")
DATABASE_PASSWORD2 =os.getenv("DATABASE_PASSWORD2")
DATABASE_HOST2= os.getenv("DATABASE_HOST2")
DATABASE_PORT2 = os.getenv("DATABASE_PORT2")
TABLE_NAME2 = os.getenv("TABLE_NAME2")
SCHEMA= os.getenv("SCHEMA")

database_connection=os.getenv("PROD_DATABASE_URL")

# AzureOpenAI initialization
llm = AzureOpenAI(
    model='gpt-4o',
    temperature=0.0,
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME")
)

embed_model = AzureOpenAIEmbedding(
    model="text-embedding-ada-002",
    deployment_name="embedding",
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
)



def get_database_connection():
    try:
        engine = create_engine(database_connection)
        if engine:
            return engine
        else:
            raise ValueError("Failed to create engine. Please check the connection string.")
    except Exception as e:
        print(f"Error creating database connection: {e}")
        return None  # To prevent further execution if connection fails

def get_table_schema(table_name, table_schema):
    """
    Get the schema of a table from the database for each tables_schemas.
    Args:
        table_names (str): There is  table named 'org_hierarchy' in the schemas 'universal' that store information related to various times, such as cycle time, run time, idle time, and uptime
                           aslo production total production means total_parts_produced ,losses,oee  of the press and cnc machines.
    Returns:
        dict: A dictionary representing the schema and datatypes  of the table.
    """
    engine = get_database_connection()
    with engine.connect() as connection:
        try:
            query = text("""
                SELECT a.attname AS column_name,
                       format_type(a.atttypid, a.atttypmod) AS data_type
                FROM pg_attribute a
                JOIN pg_class c ON a.attrelid = c.oid
                JOIN pg_namespace n ON c.relnamespace = n.oid
                WHERE c.relname = :table_name
                  AND n.nspname = :table_schema
                  AND a.attnum > 0
                  AND NOT a.attisdropped;
            """)
            
            result: Result = connection.execute(query, {'table_name': table_name, 'table_schema': table_schema})
            result = result.mappings().all()
            schema_dict = {row['column_name']: row['data_type'] for row in result}
            return schema_dict
        
        except Exception as e:
            print(f"Error getting table schema: {e}")
            return {}

# def execute_sql_query1(query):
#     try:
#         engine = get_database_connection()
#         with engine.connect() as connection:
#             result = connection.execute(text(query)).mappings().all()
#             return [dict(row) for row in result]
#     except Exception as e:
#         print(f"Error executing SQL query: {e}")
#         return []
def execute_sql_query(query):
    """
    Executes a SQL query only if it meets the criteria for data fetching and doesn't expose sensitive information or modify data.

    Args:
        query (str): The SQL query to be executed.

    Returns:
        list: A list of dictionaries containing the result set or an empty list with a user-friendly message in case of restrictions or errors.
    """
    # Convert the query to lowercase for case-insensitive keyword matching
    query_lower = query.lower()
    # List of restricted keywords related to sensitive information or data modification
    restricted_keywords = [
        "information_schema", "pg_catalog", "table_name", "column_name", "schema_name",
        "delete", "drop", "truncate", "update", "alter"
    ]

    # Allow only SELECT queries and prevent others (like UPDATE, DELETE, DROP, etc.)
    if not query_lower.strip().startswith("select"):
        return  "This action is not allowed. Please ask for information without making changes."
    # Check if the query contains any restricted keywords related to sensitive information or modifying data
    if any(keyword in query_lower for keyword in restricted_keywords):
        return "The request cannot be processed. Please avoid asking for sensitive information."
    try:
        engine = get_database_connection()  # Ensure this function is defined elsewhere
        with engine.connect() as connection:
            # Execute the query and fetch the results
            result = connection.execute(text(query)).mappings().all()
            return [dict(row) for row in result]
    except Exception as e:
        return  "Sorry, something went wrong. Please try again."

def load_user_context(user_id):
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
                LIMIT 5
            """)
            result: Result = connection.execute(query, {'user_id': user_id})
            rows = result.mappings().all()
            # Extract question and answer pairs
            context = [{"question": row['question'], "answer": row['answer']} for row in rows]
            return context if context else []
        except Exception as e:
            print(f"Error loading user context: {e}")
            return []
class JwtDecode(Event):
    tenant_id : str
    user_query : str 
    user_id : str
    role : str
    
#-----------------------------SQL Agent-----------------------------------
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
        You are given the following table schema: {schema} & table name {table_schema}.{table_name}.
        Based on this schema, create an SQL query for the following user request: {user_query}.
        Always begin by decoding the JWT  to extract {v2tenant} details.
        Use the extracted `v2tenant` to filter the data accordingly.
       If the user query specifically asks for production status or report, generate an SQL query with the following predefined columns:
        - sum(total_parts_produced)
        - sum(actual_production_time)
        - avg(oee)
        - sum(downtime)
        - avg(capacity_utilization)
        - sum(total_machine_runtime)
        - avg(part_per_hour)
        Also include no of active machines for the specifies time period forwhich the production status is for.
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
            This marks a up_or_down compared to the previous day's production of total_production parts.

            Our overall OEE (Operational Equipment Efficiency) achieved an average of oee%. 
            Cumulative downtime across machines amounted to downtime, with an average capacity utilization of capacity_utilization% across all available capacity.

            On average, each machine ran for total_machine_runtime, producing an average of part_per_hour parts per hour.

            If you need detailed information regarding any specific machine, feel free to ask. 
            Wishing you a productive day ahead.
            """
        
        prompt = (
            
            f"Please summarize the results for the user query: '{user_que}'. "
            f"Here are the results: {result}. "
            "All time data in the table is stored in milliseconds. When handling time values, convert them as follows:\n"
            "- If the value is 1,000 milliseconds or more, convert it into seconds.\n"
            "- If it is 60 seconds or more, convert it into minutes.\n"
            "- If it is 60 minutes or more, convert it into hours."
            
            
        )
        greeting_response =f"Don't forgot to  add different different  emojis in every response to make the conversation more engaging and friendly.Related {user_que}"
        prompt = f"{greeting_response}\n{prompt}"
        summary = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=summary)
#----------------------------------------------------------------
class JindalReport(Event):
    sql: str
    user_query: str

class JindalReportFlow(Workflow):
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
        table_schema = "jindal_temp"
        table_name = "bopp_power_consumption"
        schema = get_table_schema(table_name, table_schema)
        print("schema:",schema)

        prompt =(f"""
       If user ask question about power consumption then use following :
        power_consumption_prompt =
            If user ask question about power consumption:
            Your task is generate the sql query based on provided table {schema}.
            Always begin by decoding the JWT to extract tenant details {v2tenant} and use them to filter the data accordingly v2tenant.
                Based on this schema, create an aggregate SQL query for  specific columns for the following user request: "{user_query}".
                You are given the following table schema: {schema} & table name {table_schema}.{table_name}.
                The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers. Generate a new SQL query based on the latest user query, as there is no prior conversation history.
        """)
        sql_query = (await self.llm.acomplete(prompt)).text
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
        return SQLEvent(sql=sql_query, user_query=user_query)
    @step
    async def execute_sql(self, ev: SQLEvent) -> StopEvent:
        sql_query = ev.sql
        print(sql_query)
        user_que = ev.user_query
        result = execute_sql_query(sql_query)
        print("result",result)
        prompt = (
            f"Please summarize the results for the user query: '{user_que}'. "
            f"Here are the results: {result}. "
            
        )
        prompt1 = f"if there is packed production output then the unit is MT "
        greeting_response =f"Don't forgot to  add different different  emojis in every response to make the conversation more engaging and friendly.Related {user_que}"
        prompt = f"{greeting_response}\n{prompt} \n if packed production then {prompt1}"
        summary = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=summary)
#----------------------------------------------------------------------------
class RecommendationSQLEvent(Event):
    sql: str
    user_query: str
    downtime_sql:str
class RecommendationFlow(Workflow):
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
    async def generate_sql(self, ev: JwtDecode) -> RecommendationSQLEvent :
        user_query = ev.user_query
        v2tenant = ev.tenant_id
        user_id = ev.user_id
        role = ev.role
        Downtime_query = "Which are the top reasons for downtime?"
        table_name = "org_hierarchy"
        table_schema = "universal"
        downtime_resons_table ="dm_breakdown_by_reason_daily"
        downtime_schema ="cnc"
        schema = get_table_schema(table_name, table_schema)
        schema_downtime = get_table_schema(downtime_resons_table, downtime_schema)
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
            1. As an expert in Lean Six Sigma, please analyze the user query: '{user_query}' for the following parameters which are directly affected:
                - total_machine_up_time
                - total_machine_runtime
                - actual_production_time
                - planned_production_time
                - machine_idle_time
                - time_between_job_parts
                - actual_cycletime
                - total_planned_downtime
                - total_machine_downtime
                - total_parts_produced
                - quality_percent
                - machine_availability_percent
                - machine_performance_percen
                - oee
                - total_good_parts
                - capacity_utilized_percent
                - asset_utilization_percent

            2. You are given the following table schema: {schema} and table name {table_schema}.{table_name}.

            3. Based on these parameters and schema, create an aggregate SQL query. Do not take all parameters; take only important parameters using Lean Six Sigma knowledge.
                - If the user query is related to the improvement of OEE, generate the query using only the following parameters: machine_availability_percent, machine_performance_percent, quality_percent ,total_machine_downtime .

            4. Based on this schema, create an SQL query for the following user request: '{user_query}'.
                - Always begin by decoding the JWT to extract {v2tenant} details.
                - Use the extracted `v2tenant` to filter the data accordingly.
                - Always create an aggregate SQL query, including appropriate aggregate functions such as SUM, AVG, COUNT, etc.
                - Aggregate the data based on the available columns in the schema and provide the results.

            Please respond with only the SQL query and nothing else.

            """
        
        downtimeprompt = f"""
        You are given the following table schema: {schema_downtime} and table name {downtime_schema}.{downtime_resons_table}.
        Always begin by decoding the JWT  to extract {v2tenant} details.
        Use the extracted `v2tenant` to filter the data accordingly.  
        Based on this schema, create a SQL SELECT query that fulfills the following user request: '{Downtime_query}'.
        Guidelines for generating the query:
        1. Include only the columns that are directly related to the user request. Ensure the column names match exactly with those in the schema & these are mandatory columns for any given query downtime_subtype, breakdown_time.
        2. The query should only select relevant columns, without using any aggregation or functions.
        3. If the user request involves a specific timeframe or date range, include a WHERE clause to filter by the 'timestamp' or other relevant time column in the schema.
        4. The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers.
        5. Include the schema name '{schema_downtime}' when referring to the table, like this: '{downtime_schema}.{downtime_resons_table}'.
        Example format:
        SELECT downtime_subtype, breakdown_time, ...
        FROM schema_name.table_name
        WHERE condition (if applicable);
        """
        prompt = f"chat History : {chat_history_prompt}\n {prompt}"
        sql_query = (await self.llm.acomplete(prompt)).text
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()

        downtime_sql = (await self.llm.acomplete(downtimeprompt)).text
        downtime_sql = downtime_sql.replace("```sql", "").replace("```", "").strip()
        print("-----------------")
        print("sql_query",sql_query)
        print("-----------------")
        print("downtime_query",downtime_sql)
        return RecommendationSQLEvent(sql=sql_query,downtime_sql=downtime_sql, user_query=user_query)
    
    @step
    async def execute_sql(self, ev:RecommendationSQLEvent) ->StopEvent :
        sql_query = ev.sql
        downtime_query = ev.downtime_sql
        user_que = ev.user_query
        # rag_result = get_RagAnswers(user_query)
        # if hasattr(rag_result, 'response_txt') and rag_result.response_txt is not None:
        #     rag_result_text = rag_result.response_txt
        # else:
        #     rag_result_text = str(rag_result)
        # print("-----------------")
        # print(rag_result_text)
        # print("-----------------")
        downtime_result = get_data_downtime_pareto(downtime_query)
        result = execute_sql_query(sql_query)     
        prompt = (
            f"As an expert in Lean Six Sigma, please analyze the user query: '{user_que}' and the results: {result}.and {downtime_result} this is downtime resons in your data. "
            f"Based on Lean Six Sigma principles, compare the provided values and '{downtime_result}'with ideal Lean Six Sigma standards and provide the best practices and improvement steps for the user. If the {downtime_result} is not provided, state: 'You did not provide breakdown categories, so I can't give recommendations on how to reduce downtime.and also Not provided any value then tell that you are not filling this value that why i will not give proper recommdations."
            "Consider aspects such as reducing cycle time, increasing OEE, and other relevant metrics. "
            "Here are the results: {result}. "
            "All time data in the table is stored in milliseconds. When handling time values, convert them as follows:\n"
            "- If the value is 1,000 milliseconds or more, convert it into seconds.\n"
            "- If it is 60 seconds or more, convert it into minutes.\n"
            "- If it is 60 minutes or more, convert it into hours."
        )
        greeting_response =f"Don't forgot to  add different different  emojis in every response to make the conversation more engaging and friendly.Related {user_que}"
        power_consption_prompt =f""" 

        You are an expert in manufacturing operations, specializing in energy management for production lines. The user will provide you with monthly power consumption data for different production lines in a manufacturing plant, including processes like jumbo, extrusion, and slitters (primary and secondary).

        Your task is to analyze the data and provide actionable recommendations to reduce power consumption. Consider factors such as machine utilization, energy efficiency, process optimization, preventive maintenance, and operational best practices. Suggest improvements specific to each process, keeping in mind the unique challenges of jumbo, extrusion, and slitter operations.

        Structure your recommendations clearly, addressing each process individually. If the data suggests any anomalies or significant variations, highlight them and propose solutions. Additionally, suggest any technologies or systems that could improve energy monitoring and management.

        Provide concise, practical, and measurable recommendations that can lead to immediate energy savings and long-term operational efficiency.
        For this dont use any data of oee 
        """

        prompt = f"{greeting_response}\n{power_consption_prompt} "
        summary = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=summary)
#------------------------------------------------------------------------------#

#-----------------------------Correlation Agent-----------------------------------
def get_data_correlation(query,columns, param):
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
            analysis_result = correlation(data, columns, param)
            return analysis_result 
    except Exception as e:
        return {"error": str(e)}


class CorrSQLEvent(Event):
    sql: str
    user_query: str
    schema : dict

class ColumnExtractor(Event):
    sql: str
    user_query: str
    columns: list
    param: str

class CorrelationFlow(Workflow):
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
    async def generate_sql(self, ev: JwtDecode) -> CorrSQLEvent:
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
        1. Include only the columns that are directly related to the user request. Ensure the column names match exactly with those in the schema.
        2. The query should only select relevant columns, without using any aggregation or correlation functions.
        3. If the user request involves a specific timeframe or date range, include a WHERE clause to filter by the 'timestamp' or other relevant time column in the schema.
        4. The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers.
        5. Include the schema name '{table_schema}' when referring to the table, like this: '{table_schema}.{table_name}'.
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
        return CorrSQLEvent(sql=sql_query, user_query=user_query, table_schema=schema)

    @step
    async def extract_columns_params(self, ev: CorrSQLEvent) -> ColumnExtractor:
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

        correlation_results = get_data_correlation(sql_query, columns, param)

        prompt = f"""
        You are given:
        - User Query: '{user_query}'
        - Correlation Results: {correlation_results}

        Your task is to explain these results in simple terms, making it easy for someone without technical knowledge to understand.
        Guidelines:
        1. If a correlation value is 'NaN' or very close to 0, explain that there is "no relationship".
        2. If a correlation is between 0.1 and 0.3, say there is a "weak relationship".
        3. If it is between 0.3 and 0.6, explain that there is a "moderate relationship".
        4. If it is above 0.6, say there is a "strong relationship".
        5. For negative values, use similar language but emphasize "negative relationship", which means that as one factor increases, the other decreases.
        6. If the correlation is close to 1 or -1, mention it as a "very strong relationship".
        7. Use everyday language, like "linked", "related", or "connected", instead of technical terms like "correlation coefficient".
        8. 3. dont include this type of info in the summary (Sure! Let's break down the results in simple terms:).
        Provide a clear, friendly, and concise summary in plain English.
        """
        greeting_response =f"Don't forgot to  add different different  emojis in every response to make the conversation more engaging and friendly.Related {user_query}"
        prompt = f"{greeting_response}\n{prompt}"
        summary_response = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=summary_response)
#----------------------------- Seasonality Agent-----------------------------------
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
        You are given the following table schema: {schema} and table name {table_schema}.{table_name}.
        Always begin by decoding the JWT  to extract {v2tenant} details.
        Use the extracted `v2tenant` to filter the data accordingly.  
        Based on this schema, create a SQL SELECT query that fulfills the following user request: '{user_query}'.
        Guidelines for generating the query:
        1. Include only the columns that are directly related to the user request and timestamp column is must for any query. Ensure the column names match exactly with those in the schema.
        2. The query should only select relevant columns, without using any aggregation or correlation functions.
        3. If the user request involves a specific timeframe or date range, include a WHERE clause to filter by the 'timestamp'.
        4. The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers.
        5. Include the schema name '{table_schema}' when referring to the table, like this: '{table_schema}.{table_name}'.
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
        1. Extract the column name explicitly used in the SQL SELECT statement and store them as 'parameter' it will be a single column only.
        2. Identify a frequency ('freq') that is a measurable from the user query (e.g., 'H' for hourly, 'D' for daily).
        3. Return the result in the following JSON format (without any additional text or explanations):
        {{
            "parameter": "col1",
            "freq": "param_name"
        }}
        """

        response = (await self.llm.acomplete(prompt)).text.strip()
        response = re.sub(r"```(?:json)?", "", response).strip()

        response_data = json.loads(response)
        parameter = response_data.get("parameter", "")
        freq = response_data.get("freq", "")
        return SeasonalityExtractor(sql=sql_query, parameter=parameter, freq=freq, user_query=user_query)

    @step
    async def get_seasonality(self, ev: SeasonalityExtractor) -> StopEvent:
        sql_query = ev.sql
        parameter = ev.parameter
        freq = ev.freq
        user_query = ev.user_query

        seasonality_result = get_data_analyze_seasonality(sql_query, parameter, freq)
        prompt = f"""
        You are given:
        - User Query: '{user_query}'
        - Seasonality Results: {seasonality_result}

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

#-----------------------------RAG Agent-----------------------------------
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

class RetriveNode(Event):
    user_query: str
    rag_result: str

class RagFlow(Workflow):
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
    async def retrive_metadata(self, ev: JwtDecode) -> RetriveNode:        
        user_query = ev.user_query
        user_id = ev.user_id
        tenant_id = ev.tenant_id
        role = ev.role
        chat_history = load_user_context(user_id)
        # user_query = f"Provide the answer for the following user query from the provided document only: {user_query}.if user ask follow-up questions for this use{chat_history}"
        rag_result = get_RagAnswers(user_query)
        if hasattr(rag_result, 'response_txt') and rag_result.response_txt is not None:
            rag_result_text = rag_result.response_txt
        else:
            rag_result_text = str(rag_result)
        print("-----------------")
        print(rag_result_text)
        print("-----------------")
        return RetriveNode(rag_result=rag_result_text,user_query = user_query)

    @step
    async def summarize(self, ev: RetriveNode) -> StopEvent:
        rag_result = ev.rag_result
        user_query = ev.user_query
        prompt = f"""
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

                    If `{user_query}` does not request code or a ladder diagram, return only the summarized `{rag_result}`.
                """
        prompt1 = f"using the {rag_result} give responce of {user_query}"
        greeting_response =f"Don't forgot to  add different different  emojis in every response to make the conversation more engaging and friendly.Related {user_query}"
        prompt = f"{prompt}/n if not related to generate code then use this {prompt1}/n {greeting_response}"
        summary_response = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=summary_response)
#-----------------------------Pareto Agent-----------------------------------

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
            analysis_result = getDowntimeCategorizationPareto(data)
            return analysis_result
    except Exception as e:
        return {"error": str(e)}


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
        # table_name = "dm_breakdown_by_reason_daily"
        # table_schema = "cnc"
        table_name ="extrusion_dt_reason_daily"
        table_schema = "jindal_temp"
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
        result = get_data_downtime_pareto(sql_query)
        prompt = (
            f"Please summarize the results for the user query: '{user_que}'. "
            f"Here are the results: {result}. "
            "Please provide a concise summary of the downtime pareto insights from the results."
        )
        summary = (await self.llm.acomplete(prompt)).text.strip()
       
        return StopEvent(result=summary)
#-----------------------------Color Classification Agent-----------------------------------
class ColorClassificationSQLEvent(Event):
    sql: str
    user_query: str
class ColorClassificationExtractor(Event):
    user_query: str
    sql: str
    feature_value:float
    max_value:float
    operational_direction:str

class ColorClassificationFlow(Workflow):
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
    async def generate_sql(self, ev: JwtDecode) -> ColorClassificationSQLEvent:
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
            Based on this schema, create a SQL SELECT aggregate Query from '{user_query}'.
            Guidelines for generating the query:
            1. Identify the feature name from the user query.
            2. Calculate the average (AVG) or sum (SUM) according to the feature and name it as 'feature_value'.For cycletime take Avg for feature value Accourding to day,week,month year .
            3. If the feature is 'cycletime', find the minimum (MIN) value and name it as 'max_value' Dont take 0 value; otherwise, find the maximum (MAX) value and name it as 'max_value'.
            4. The query should only select the relevant column with aggregation or functions.
            5. If the user request involves a specific timeframe or date range, include a WHERE clause to filter by the 'timestamp' or other relevant time column in the schema.
            6. The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers.
            7. Include the schema name '{table_schema}' when referring to the table, like this: '{table_schema}.{table_name}'.
            Example format:
                SELECT AVG(column_name) AS feature_value, MAX(column_name) AS max_value
                FROM schema_name.table_name
                WHERE condition (if applicable);
            """
        prompt = f"prompt {prompt} \n chat_history: {chat_history_prompt}"
        sql_query = (await self.llm.acomplete(prompt)).text
        print("-----------------")
        print(sql_query)
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
        return ColorClassificationSQLEvent(sql=sql_query, user_query=user_query)


    @step
    async def extract_FeatureValue_parameter(self, ev: ColorClassificationSQLEvent) -> ColorClassificationExtractor:
        sql_query = ev.sql
        user_query = ev.user_query
        print("-----------------")
        result = execute_sql_query(sql_query)
        print("result", result)
        print("-----------------")
        
        # Ensure result is a dictionary
        if isinstance(result, list):
            result = result[0]  # Assuming you need the first element of the list
        
        feature_value = result["feature_value"]
        print("feature_value", feature_value)
        max_value = result["max_value"]
        print("max_value", max_value)
        
        prompt = f"""
        You are given:
        - SQL Query: '{sql_query}'
        - User Query: '{user_query}'

        Instructions:
        1. Determine the 'operational_direction' based on the feature name extracted from the user query:
            - If the feature is related to 'cycletime', set the direction to 'minimize'.
            - For all other features, set the direction to 'maximize'.
        2. Return the result in the following JSON format (without any additional text or explanations):
        
        {{
            "operational_direction": "determined_direction"
        }}
        """

        response = (await self.llm.acomplete(prompt)).text.strip()
        response = re.sub(r"```(?:json)?", "", response).strip()
        response_data = json.loads(response)
        operational_direction = response_data.get("operational_direction", "")
        print("operational_direction", operational_direction)
        return ColorClassificationExtractor(sql=sql_query, feature_value=feature_value, max_value=max_value, operational_direction=operational_direction, user_query=user_query)
    @step
    async def execute_color_classification(self, ev: ColorClassificationExtractor) -> StopEvent:
        sql_query = ev.sql
        user_que = ev.user_query
        feature_value = ev.feature_value
        max_value = ev.max_value
        operational_direction = ev.operational_direction
        result = colorClassification(feature_value, max_value, operational_direction)
        prompt = (
            f"Please summarize the results for the user query: '{user_que}'. "
            f"Here are the results: {result}. "
            "Please provide a concise summary of the  insights from the results."
        )
        greeting_response =f"Don't forgot to  add different different  emojis in every response to make the conversation more engaging and friendly.Related {user_que}"
        prompt=f"{greeting_response}\n{prompt}"
        summary = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=summary)
#------------- Dectect Anomaly ----------------#
def get_data_detect_anomaly(query,feature_name):
    """
    Execute the SQL query and  detect anomalies in the specified feature.
    Args:
        query (str): The SQL query to execute.
        feature_name (str): The name of the feature for which anomalies need to be detected.
    Returns:
        dictionary containing the anomalous data points for the specified feature, where each anomaly is represented by a dictionary .
    """
    # Restrict access to sensitive information
    restricted_keywords = ["information_schema", "pg_catalog", "table_schema", "table_name"]
    if any(keyword in query.lower() for keyword in restricted_keywords):
        return []

    try:
        engine = get_database_connection()
        with engine.connect() as connection:
            result = connection.execute(text(query)).mappings().all()
            data = [dict(row) for row in result]
            
            # Directly call the analyze_seasonality function with the retrieved data
            analysis_result = detectAnomalies(data,feature_name)
            return analysis_result
    except Exception as e:
        return {"error": str(e)}


class AnomalySQLEvent(Event):
    sql: str
    user_query: str
    feature_name: str
class AnomalyDetectionFlow(Workflow):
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
    async def generate_sql(self, ev: JwtDecode) -> AnomalySQLEvent:
        user_query = ev.user_query
        v2tenant = ev.tenant_id
        user_id = ev.user_id
        role = ev.role
        table_name = "org_hierarchy"
        table_schema = "universal"
        schema = get_table_schema(table_name, table_schema)
        # Retrieve chat history for context
       
        sql_prompt = f"""
            You are given the following table schema: {schema} and table name {table_schema}.{table_name}.
            Always begin by decoding the JWT to extract {v2tenant} details.
            Use the extracted `v2tenant` to filter the data accordingly.
            Based on this schema, create a SQL SELECT query that fulfills the following user request: '{user_query}'.
            Guidelines for generating the query:
            1. Create a SQL query for one parameter that specifies '{user_query}' as the feature to be analyzed for anomalies.
            2. The query should only select the relevant column specified in the user request, without using any aggregation or functions.
            3. If the user request involves a specific timeframe or date range, include a WHERE clause to filter by the 'timestamp' or other relevant time column in the schema.
            4. The output should be formatted as a plain SQL SELECT statement, without any comments or code block markers.
            5. Include the schema name '{table_schema}' when referring to the table, like this: '{table_schema}.{table_name}'.
                Example format:
                    SELECT column_name
                    FROM schema_name.table_name
                    WHERE condition (if applicable);
            """
        sql_query = (await self.llm.acomplete(sql_prompt)).text
        feacture_name = f"""
            You are given:
        
            - User Query: '{user_query}'
            - SQL Query: '{sql_query}'

            Instructions:
            You are given the following table schema: {schema} and table name {table_schema}.{table_name}.
            1. Determine the 'feature_name' based on the feature name extracted from the user query and sql_query.
            Based on the user query, identify the feature name that needs to be analyzed for anomalies.:
        
            2. Return the result in the following JSON format (without any additional text or explanations):
            
            {{
                "feature_name": "<determined_feature_name>"
            }}
        
        """
         
        response = (await self.llm.acomplete(feacture_name)).text.strip()
        response = re.sub(r"```(?:json)?", "", response).strip()
        response_data = json.loads(response)
        feature_name = response_data.get("feature_name", "")

        print("-----------------")
        print("feature_name",feature_name)
        print("-----------------")
        print("sql_query",sql_query)
        print("-----------------")
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
        return AnomalySQLEvent(sql=sql_query, user_query=user_query, feature_name=feature_name)
    
    @step
    async def execute_anomaly_detection(self, ev:AnomalySQLEvent) -> StopEvent:
        sql_query = ev.sql
        user_que = ev.user_query
        feature_name = ev.feature_name
        result = get_data_detect_anomaly(sql_query,feature_name)
        
        prompt = (
            f"Please summarize the results for the user query: '{user_que}'. "
            f"Here are the results: {result}. "
            "Please provide a concise summary of the  insights from the results."
        )
        greeting_response =f"Don't forgot to  add different different  emojis in every response to make the conversation more engaging and friendly.Related {user_que}"
        prompt=f"{greeting_response}\n{prompt}"
        summary = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=summary)



#-----------------------------Info Agent-----------------------------------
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
        greeting_response =f"Always add smily emojis to make the conversation more engaging and friendly. {user_query}"
        prompt = f"chat History :{chat_history_prompt}\n {prompt} \n {greeting_response}"
        response = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=response)
#-----------------------------MainFlow -----------------------------------
from typing import Optional

class MainFlowIdentification(Event):
    user_query: str
    workflow_name: Optional[str]
    message: Optional[str] = None

class FlowIdentificationResult(Workflow):
    def __init__(self, llm, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.llm = llm
        self.workflows = {
            "SQLQueryFlow": SQLQueryFlow(llm=llm, timeout=60000, verbose=True),
            "analyze_seasonality": SeasonalityFlow(llm=llm, timeout=60000, verbose=True),
            "correlation": CorrelationFlow(llm=llm, timeout=60000, verbose=True),
            "pareto": ParetoFlow(llm=llm, timeout=60000, verbose=True),
            "RAGFlow": RagFlow(llm=llm, timeout=60000, verbose=True),
            "GreetingsFlow": InfoFlow(llm=llm, timeout=60000, verbose=True),
            "RecommendationFlow": RecommendationFlow(llm=llm, timeout=60000, verbose=True),
            "color_classification": ColorClassificationFlow(llm=llm, timeout=60000, verbose=True),
            "AnomalyDetectionFlow": AnomalyDetectionFlow(llm=llm, timeout=60000, verbose=True),
            "JindalReportFlow":JindalReportFlow(llm=llm, timeout=60000, verbose=True),
        }

    @step
    async def classify_workflow(self, ev: StartEvent) -> MainFlowIdentification:
        user_query = ev.query
        prompt = WORKFLOW_PROMPT_TEMPLATE2.format(user_query=user_query)
        workflow_name = (await self.llm.acomplete(prompt)).text.strip()
        print(workflow_name)
        if workflow_name in self.workflows:
            return MainFlowIdentification(workflow_name=workflow_name, user_query=user_query)
        else:
            return MainFlowIdentification(workflow_name=None, user_query=user_query, message="I'm not sure I understand your question. Could you provide more details?")

    @step
    async def execute_workflow(self, ev: MainFlowIdentification) -> StopEvent:
        workflow_name = ev.workflow_name
        user_query = ev.user_query
        message = ev.message

        if workflow_name is None:
            return StopEvent(result=message)

        selected_workflow = self.workflows.get(workflow_name)

        if selected_workflow:
            result_event = await selected_workflow.run(query=user_query)
            print(result_event)
            return StopEvent(result=result_event)
        else:
            return StopEvent(result="Sorry, something went wrong. Please try again.")
def build_workflow() -> FlowIdentificationResult:
    return FlowIdentificationResult(llm=llm, timeout=600000.0)

# while True:
#     async def main():
#         w = FlowIdentificationResult(llm, timeout=6000, verbose=False)
#         result = await w.run(query=input("Enter Your Questions :"))
#         print(str(result))

# # To run the main function, use asyncio.run()
#     asyncio.run(main())





