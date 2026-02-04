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
from tools.anomaly import anomaly_outlier_analysis_agent as detectAnomalies

import re
import json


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
class JwtDecode(Event):
    tenant_id: Optional[str]
    user_query: str 
    user_id: Optional[str]
    role: Optional[str]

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
            3. select only three columns one is timestamp column is in epoch miliseconds and machineid column and other is that user want to find anomalies.production means take total_parts_produced column
                Example format:
                    SELECT column1, column2, column3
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
        print("-----------------")
        print("result",result)
        print("-----------------")
        prompt = (
            f"Please summarize the results for the user query: '{user_que}'. "
            f"Here are the results: {result}. "
            "Please provide a concise summary of the  insights from the results."
        )
        greeting_response =f"Don't forgot to  add different different  emojis in every response to make the conversation more engaging and friendly.Related {user_que}"
        prompt=f"{greeting_response}\n{prompt}"
        summary = (await self.llm.acomplete(prompt)).text.strip()
        return StopEvent(result=summary)
