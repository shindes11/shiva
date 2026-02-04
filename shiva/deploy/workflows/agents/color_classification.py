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
from tools.functions import decodeJwt , colorClassification
import re
import json



class JwtDecode(Event):
    tenant_id: Optional[str]
    user_query: str 
    user_id: Optional[str]
    role: Optional[str]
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
         f"Don't take more time withhin a few seconds give the response beacouse if it take more time then it will give timeout error."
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
            "operational_direction": "<determined_direction>"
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